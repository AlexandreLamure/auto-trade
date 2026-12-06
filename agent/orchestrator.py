"""
AgentOrchestrator – committee trading cycle.

Each call to run_cycle():
  1. Deep programmatic research (MCP tools)
  2. Multi-persona deliberation → PortfolioDecision
  3. Risk validation and multi-order execution
  4. Logs to logs/trading.log
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone

from config.settings import Settings
from servers.manager import MCPManager
from servers.portfolio import parse_mcp_json, unwrap_alpaca_payload
from agent.decision import PortfolioDecision, TradeOrder, order_to_dict, proposal_to_dict
from agent.workflow import (
    ExecutionRecord,
    format_mcp_summary,
    format_order_qty,
    parse_fractionable,
    parse_nbbo,
    parse_open_orders,
    parse_order_status,
    stop_price_of,
)
from agent.deliberation import run_committee
from agent.research import (
    ResearchBrief,
    refresh_journal_marks,
    run_deep_research,
)
from agent.risk import LIMIT_BAND, build_validation_context, validate_orders
from store import MarketEvent
from store.journal import record_cycle, save_position_plan
from util.cycle_log import CycleLog, get_trading_log
from util.llm_client import OllamaClient
from util.session import is_market_open, market_closed_message

logger = logging.getLogger(__name__)


class AgentOrchestrator:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._llm = OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            enable_thinking=settings.enable_thinking,
            num_ctx=settings.ollama_num_ctx,
            temperature=settings.ollama_temperature,
        )
        _validate_settings(settings)

    async def run_cycle(self) -> None:
        """Execute one full analysis-and-trade cycle."""
        started_at = datetime.now(timezone.utc)
        cycle_id = started_at.strftime("%Y%m%dT%H%M%S") + f"-{uuid.uuid4().hex[:8]}"
        log = get_trading_log()
        log.start_cycle(
            f"CYCLE {cycle_id} | {started_at.strftime('%Y-%m-%dT%H:%M:%SZ')} | "
            f"model={self._settings.ollama_model}"
        )

        try:
            async with MCPManager(self._settings) as manager:
                if not await _market_open(manager):
                    log.line(market_closed_message())
                    return
                await self._run_committee_cycle(manager, log, cycle_id)

        except Exception as exc:  # noqa: BLE001
            logger.error("Cycle failed: %s", exc, exc_info=True)
        finally:
            elapsed = (datetime.now(timezone.utc) - started_at).total_seconds()
            log.line(f"Duration: {elapsed:.0f}s")

    async def _run_committee_cycle(
        self, manager: MCPManager, log: CycleLog, cycle_id: str
    ) -> None:
        # Marks first, so the brief's decision history shows fresh outcomes.
        try:
            marked = await refresh_journal_marks(manager, self._settings)
            if marked:
                log.line(f"Journal: updated {marked} outcome mark(s)")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Journal mark update failed: %s", exc)
        brief = await run_deep_research(manager, self._settings)
        _log_portfolio(brief, log)
        _log_mcp_calls(brief, log)
        _log_market_events(brief, self._settings, log)

        log.section("Deliberation")
        portfolio_decision, proposals = await run_committee(
            self._llm,
            brief,
            self._settings,
            cycle_log=log,
        )
        _log_decision(portfolio_decision, log)

        ctx = build_validation_context(
            self._settings,
            cash_available=brief.cash_available,
            positions_json=brief.raw_sections.get("positions", ""),
            latest_prices=brief.latest_prices,
            portfolio_equity=brief.portfolio_equity,
        )
        # Only symbols the brief researched (holdings + filtered candidates) can trade,
        # so names seen only in the movers or news lines bypass no candidate filter.
        gated_orders = portfolio_decision.orders
        researched = set(brief.all_symbols)
        approved, rejections = validate_orders(
            [o for o in gated_orders if o.symbol in researched], ctx
        )
        rejections = [
            f"{o.side.upper()} {o.symbol}: not in the research brief"
            for o in gated_orders
            if o.symbol not in researched
        ] + rejections
        if rejections:
            logger.warning("Order validation notes: %s", "; ".join(rejections))
            for note in rejections:
                log.line(f"Risk: {note}")

        fills: list[ExecutionRecord] = []
        log.section("Execution")
        if approved:
            fills = await self._execute_portfolio(manager, approved, log, brief)
        else:
            log.line("HOLD – no orders executed")
        await _move_stops(
            manager, portfolio_decision, {o.symbol for o in gated_orders}, brief, log
        )

        try:
            record_cycle(
                self._settings.event_store_path,
                cycle_id=cycle_id,
                equity=brief.portfolio_equity,
                cash=brief.cash_available,
                month_pnl_pct=brief.month_pnl_pct,
                consensus=portfolio_decision.consensus_summary,
                dissent=portfolio_decision.dissent,
                markdown=brief.summary_markdown,
                proposals=[proposal_to_dict(p) for p in proposals],
                proposed=[order_to_dict(o) for o in gated_orders],
                approved_keys={(o.symbol, o.side) for o in approved},
                rejections=rejections,
                fill_status={(rec.symbol, rec.side): rec.status for rec in fills},
                fill_records=[
                    {
                        "symbol": rec.symbol,
                        "side": rec.side,
                        "qty": rec.submitted_qty,
                        "status": rec.status,
                        "limit_price": rec.limit_price,
                        "reason": rec.reason,
                    }
                    for rec in fills
                ],
                prices=brief.latest_prices,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to persist decision journal: %s", exc)

        try:
            _save_position_plans(
                self._settings.event_store_path, portfolio_decision, approved, fills, brief
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to save position plans: %s", exc)

    async def _execute_portfolio(
        self,
        manager: MCPManager,
        orders: list[TradeOrder],
        log: CycleLog,
        brief: ResearchBrief,
    ) -> list[ExecutionRecord]:
        fills: list[ExecutionRecord] = []
        held = {pos.symbol: pos.qty for pos in brief.holdings}
        for order in orders:
            prior_stop = 0.0
            try:
                # Open stop legs reserve the shares (a sell would be rejected) and
                # stale gtc entries could double a buy: clear them first.
                prior_stop = await _clear_open_orders(
                    manager, order.symbol, all_sides=order.side == "sell", log=log
                )
                quote_text = ""
                try:
                    # IEX is the free real-time feed; SIP latest needs a paid plan.
                    quote_result = await manager.call_tool(
                        "get_stock_latest_quote",
                        {"symbols": order.symbol, "feed": "iex"},
                    )
                    quote_text = manager.result_to_text(quote_result)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Quote fetch failed for %s: %s", order.symbol, exc)
                bid, ask = parse_nbbo(quote_text, order.symbol)
                last = brief.latest_prices.get(order.symbol, 0.0)
                log.line(
                    f"  Quote {order.symbol}: bid={bid or '—'} ask={ask or '—'} last={last or '—'}"
                )

                limit_px = _limit_price(order.side, bid, ask, last)
                use_limit = limit_px > 0

                fractionable = False
                try:
                    asset_result = await manager.call_tool(
                        "get_asset", {"symbol_or_asset_id": order.symbol}
                    )
                    asset_text = manager.result_to_text(asset_result)
                    fractionable = parse_fractionable(asset_text)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Asset lookup failed for %s: %s", order.symbol, exc)
                log.line(f"  Asset {order.symbol}: fractionable={fractionable}")

                # The committee chooses the stop (or none); only check it is
                # below the entry reference, as Alpaca requires.
                stop_px = round(order.stop_price or 0.0, 2)
                ref = limit_px if use_limit else last
                if stop_px > 0 and not (ref > 0 and stop_px < ref):
                    log.line(
                        f"  Stop ${stop_px:.2f} on {order.symbol} ignored: "
                        f"not below entry ref ${ref:.2f}"
                    )
                    stop_px = 0.0

                # Alpaca rejects fractional qty on OTO orders (simple only), so a
                # stop-protected buy is floored to whole shares when it can be.
                order_qty = order.quantity
                if stop_px > 0 and order_qty >= 1:
                    order_qty = float(int(order_qty))
                qty_str = format_order_qty(order_qty, fractionable=fractionable)
                if qty_str is None:
                    reason = (
                        f"{order.side.upper()} {order.symbol}: skipped, "
                        f"qty {order.quantity:g} < 1 and not fractionable "
                        "(will not round up past the risk cap)"
                    )
                    log.line(reason)
                    if prior_stop > 0:
                        await _restore_stop(
                            manager,
                            order.symbol,
                            remaining=held.get(order.symbol, 0.0),
                            stop_price=prior_stop,
                            log=log,
                        )
                    fills.append(
                        ExecutionRecord(
                            symbol=order.symbol,
                            side=order.side,
                            submitted_qty=0.0,
                            status="skipped",
                            reason=reason,
                        )
                    )
                    continue

                submitted_qty = float(qty_str)
                payload: dict[str, str] = {
                    "symbol": order.symbol,
                    "side": order.side,
                    "qty": qty_str,
                    "type": "limit" if use_limit else "market",
                    "time_in_force": "day",
                }
                if use_limit:
                    payload["limit_price"] = str(limit_px)
                if stop_px > 0:
                    if submitted_qty.is_integer():
                        # Bracket needs a take-profit leg; OTO accepts a lone stop-loss.
                        # Legs inherit time_in_force: gtc keeps the stop alive past today.
                        payload["order_class"] = "oto"
                        payload["stop_loss_stop_price"] = str(stop_px)
                        payload["time_in_force"] = "gtc"
                    else:
                        log.line(
                            f"  No stop on {order.symbol}: fractional qty {qty_str} "
                            "must be a simple order"
                        )
                result = await manager.call_tool("place_stock_order", payload)
                result_text = manager.result_to_text(result)
                failed = bool(result.isError) or result_text.startswith("ERROR")
                summary = format_mcp_summary(
                    "place_stock_order",
                    payload,
                    result_text,
                )
                status = "failed" if failed else parse_order_status(result_text)
                failed = failed or status in {"failed", "rejected"}
                fills.append(
                    ExecutionRecord(
                        symbol=order.symbol,
                        side=order.side,
                        submitted_qty=submitted_qty,
                        status=status,
                        limit_price=limit_px if use_limit else None,
                    )
                )
                log.line(
                    f"{order.side.upper()} {order.symbol} x{qty_str} → {status}"
                )
                log.line(f"  {summary}")
                if failed:
                    log.line(f"  Order error: {result_text}")
                if order.side == "sell" and prior_stop > 0:
                    sold = 0.0 if failed else submitted_qty
                    await _restore_stop(
                        manager,
                        order.symbol,
                        remaining=held.get(order.symbol, 0.0) - sold,
                        stop_price=prior_stop,
                        log=log,
                    )
                    prior_stop = 0.0
                if use_limit:
                    ref = last if last > 0 else (ask or bid)
                    if ref > 0:
                        slip = (limit_px / ref - 1.0) * 100.0
                        log.line(
                            f"  Limit ${limit_px:.2f} vs last ${last:.2f} "
                            f"NBBO {bid:.2f}/{ask:.2f} ({slip:+.2f}%)"
                        )
                else:
                    log.line("  Market order (no quote and no last price)")
                if failed:
                    logger.warning(
                        "Order not filled for %s %s: %s",
                        order.side,
                        order.symbol,
                        result_text,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.error("Trade execution failed for %s: %s", order.symbol, exc)
                log.line(
                    f"{order.side.upper()} {order.symbol} x{order.quantity:g} → error"
                )
                if prior_stop > 0:
                    try:
                        await _restore_stop(
                            manager,
                            order.symbol,
                            remaining=held.get(order.symbol, 0.0),
                            stop_price=prior_stop,
                            log=log,
                        )
                    except Exception as restore_exc:  # noqa: BLE001
                        logger.error(
                            "Stop restore failed for %s: %s", order.symbol, restore_exc
                        )
                fills.append(
                    ExecutionRecord(
                        symbol=order.symbol,
                        side=order.side,
                        submitted_qty=0.0,
                        status="error",
                        reason=str(exc),
                    )
                )
        return fills


def _limit_price(side: str, bid: float, ask: float, last: float) -> float:
    """Marketable limit from the IEX quote, kept within LIMIT_BAND of the last trade.

    Falls back to the band edge without a quote; 0 (market order) without either.
    """
    if side == "buy":
        quote = ask * 1.001 if ask > 0 else 0.0
        band = last * (1 + LIMIT_BAND) if last > 0 else 0.0
        prices = [p for p in (quote, band) if p > 0]
        return round(min(prices), 2) if prices else 0.0
    quote = bid * 0.999 if bid > 0 else 0.0
    band = last * (1 - LIMIT_BAND) if last > 0 else 0.0
    return round(max(quote, band), 2)


async def _market_open(manager: MCPManager) -> bool:
    """Ask Alpaca's clock (knows holidays and early closes); weekday hours as fallback."""
    try:
        text = manager.result_to_text(await manager.call_tool("get_clock", {}))
        payload = unwrap_alpaca_payload(parse_mcp_json(text))
        if isinstance(payload, dict) and isinstance(payload.get("is_open"), bool):
            return payload["is_open"]
        logger.warning("Unexpected get_clock reply: %s", text[:200])
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_clock failed: %s", exc)
    return is_market_open()


_CANCEL_POLL_SECONDS = 0.5
_CANCEL_POLL_TRIES = 10


async def _list_open_orders(manager: MCPManager, symbol: str) -> list[dict]:
    result = await manager.call_tool(
        "get_orders", {"status": "open", "symbols": symbol, "nested": True}
    )
    return parse_open_orders(manager.result_to_text(result))


async def _clear_open_orders(
    manager: MCPManager, symbol: str, *, all_sides: bool, log: CycleLog
) -> float:
    """Cancel open orders on *symbol* (buys only unless *all_sides*).

    Waits for Alpaca's async cancel to settle so the shares are released.
    Returns the highest cancelled sell-stop price, or 0.
    """
    def _targets(open_orders: list[dict]) -> list[dict]:
        return [
            o for o in open_orders
            if all_sides or str(o.get("side", "")).lower() == "buy"
        ]

    try:
        targets = _targets(await _list_open_orders(manager, symbol))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Open-order lookup failed for %s: %s", symbol, exc)
        return 0.0
    if not targets:
        return 0.0

    prior_stop = max(stop_price_of(o) for o in targets)
    for o in targets:
        await manager.call_tool("cancel_order_by_id", {"order_id": str(o["id"])})
        log.line(
            f"  Cancelled open {o.get('side')} {o.get('type')} {symbol} "
            f"({o.get('status')}, id {str(o['id'])[:8]})"
        )
    for _ in range(_CANCEL_POLL_TRIES):
        if not _targets(await _list_open_orders(manager, symbol)):
            break
        await asyncio.sleep(_CANCEL_POLL_SECONDS)
    else:
        logger.warning("Open orders on %s still pending cancel", symbol)
    return prior_stop


async def _restore_stop(
    manager: MCPManager,
    symbol: str,
    *,
    remaining: float,
    stop_price: float,
    log: CycleLog,
) -> None:
    """Place a gtc sell stop on *remaining* shares (whole shares only)."""
    whole = int(remaining)
    if whole < 1:
        return
    payload = {
        "symbol": symbol,
        "side": "sell",
        "qty": str(whole),
        "type": "stop",
        "stop_price": f"{stop_price:.2f}",
        "time_in_force": "gtc",
    }
    result = await manager.call_tool("place_stock_order", payload)
    text = manager.result_to_text(result)
    status = "failed" if result.isError else parse_order_status(text)
    log.line(f"  Placed gtc stop {symbol} x{whole} @ ${stop_price:.2f} → {status}")
    if status in {"failed", "rejected"}:
        logger.warning("Stop restore failed for %s: %s", symbol, text)


async def _move_stops(
    manager: MCPManager,
    decision: PortfolioDecision,
    traded: set[str],
    brief: ResearchBrief,
    log: CycleLog,
) -> None:
    """Apply plan_updates stop prices to held names not traded this cycle.

    An existing stop is replaced in place (never leaving the position unprotected);
    a holding without one gets a new gtc stop on its whole shares.
    """
    held = {pos.symbol: pos for pos in brief.holdings}
    for update in decision.plan_updates:
        pos = held.get(update.symbol)
        if update.stop_price is None or pos is None or update.symbol in traded:
            continue
        symbol, stop = update.symbol, round(update.stop_price, 2)
        last = brief.latest_prices.get(symbol, 0.0)
        if not 0 < stop < last:
            log.line(f"Stop {symbol} → ${stop:.2f} ignored: not below last ${last:.2f}")
            continue
        if stop == round(pos.stop_price, 2):
            continue
        try:
            open_stops = [
                o for o in await _list_open_orders(manager, symbol)
                if str(o.get("side", "")).lower() == "sell"
                and "stop" in str(o.get("type", ""))
                and o.get("status") != "pending_replace"  # its replacement is listed too
            ]
            if not open_stops:
                await _restore_stop(manager, symbol, remaining=pos.qty, stop_price=stop, log=log)
                continue
            for order in open_stops:
                result = await manager.call_tool(
                    "replace_order_by_id",
                    {"order_id": str(order["id"]), "stop_price": f"{stop:.2f}"},
                )
                text = manager.result_to_text(result)
                status = "failed" if result.isError else parse_order_status(text)
                log.line(
                    f"Stop {symbol}: ${stop_price_of(order):.2f} → ${stop:.2f} → {status}"
                )
                if status in {"failed", "rejected"}:
                    logger.warning("Stop replace failed for %s: %s", symbol, text)
        except Exception as exc:  # noqa: BLE001
            logger.error("Stop move failed for %s: %s", symbol, exc)
            log.line(f"Stop {symbol} → ${stop:.2f} → error")


def _save_position_plans(
    db_path: str,
    decision: PortfolioDecision,
    approved: list[TradeOrder],
    fills: list[ExecutionRecord],
    brief: ResearchBrief,
) -> None:
    """Store the thesis/exit plan of placed buys and the chair's revisions for holdings.

    Plans of buys that never fill are pruned next cycle, once the symbol is not held.
    """
    placed = {
        rec.symbol for rec in fills if rec.side == "buy" and rec.status in {"filled", "submitted"}
    }
    for order in approved:
        if order.side == "buy" and order.symbol in placed:
            save_position_plan(
                db_path, order.symbol, thesis=order.rationale, exit_plan=order.exit_plan
            )
    held = set(brief.held_symbols)
    for update in decision.plan_updates:
        if (
            update.symbol in held
            and update.symbol not in placed
            and (update.thesis or update.exit_plan)
        ):
            save_position_plan(
                db_path, update.symbol, thesis=update.thesis, exit_plan=update.exit_plan
            )


def _log_portfolio(brief: ResearchBrief, log: CycleLog) -> None:
    log.section("Portfolio")
    pnl = f"{brief.month_pnl_pct:+.1f}%" if brief.month_pnl_pct is not None else "unavailable"
    log.line(
        f"Equity ${brief.portfolio_equity:,.2f} | Cash ${brief.cash_available:,.2f} | "
        f"30d PnL {pnl}"
    )
    if brief.holdings:
        held_detail = [
            f"{p.symbol} {p.qty:g} ({p.unrealized_plpc * 100:+.1f}%)"
            if abs(p.unrealized_plpc) <= 2
            else f"{p.symbol} {p.qty:g} ({p.unrealized_plpc:+.1f}%)"
            for p in brief.holdings
        ]
        log.line(f"Holdings: {', '.join(held_detail)}")
    else:
        log.line(
            f"Holdings: {', '.join(brief.held_symbols) if brief.held_symbols else '(none)'}"
        )
    if brief.candidate_symbols:
        log.line(f"Candidates: {', '.join(brief.candidate_symbols)}")
    else:
        log.line("Candidates: (none)")


def _log_mcp_calls(brief: ResearchBrief, log: CycleLog) -> None:
    log.section("Alpaca MCP")
    for entry in brief.tool_call_log:
        log.line(
            format_mcp_summary(entry["name"], entry.get("args") or {}, entry["result"])
        )


def _log_market_events(brief: ResearchBrief, settings: Settings, log: CycleLog) -> None:
    log.section("Event store")
    events = brief.market_events
    if not events:
        log.line("No recent events matched the portfolio")
        return
    log.line(
        f"{len(events)} events (≥{settings.events_min_importance} importance, "
        f"{settings.events_since_hours}h):"
    )
    for event in events[:15]:
        log.line(_event_one_liner(event))
    if len(events) > 15:
        log.line(f"… and {len(events) - 15} more")


def _event_one_liner(event: MarketEvent) -> str:
    tickers = ", ".join(event.tickers) if event.tickers else "macro"
    return f"[{tickers}] {event.summary} (importance {event.importance}/5)"


def _log_decision(decision: PortfolioDecision, log: CycleLog) -> None:
    log.section("Decision")
    if decision.is_trade():
        for order in decision.orders:
            stop = f" stop ${order.stop_price:.2f}" if order.stop_price else ""
            log.line(f"Decision: {order.side.upper()} {order.symbol} x{order.quantity:g}{stop}")
            if order.exit_plan:
                log.line(f"  Exit plan: {order.exit_plan}")
    else:
        log.line("Decision: HOLD")
    for update in decision.plan_updates:
        stop = f" | Stop → ${update.stop_price:.2f}" if update.stop_price else ""
        log.line(
            f"Plan update {update.symbol}: {update.thesis or '(kept)'} | "
            f"Exit: {update.exit_plan or '(kept)'}{stop}"
        )
    if decision.consensus_summary:
        log.line(f"Consensus: {decision.consensus_summary}")
    if decision.dissent:
        log.line(f"Dissent: {decision.dissent}")


def _validate_settings(settings: Settings) -> None:
    """Fail fast with a clear message if credentials look wrong."""
    errors: list[str] = []

    key = settings.alpaca_api_key or ""
    secret = settings.alpaca_secret_key or ""

    if not key or key.startswith("your_"):
        errors.append("ALPACA_API_KEY is not set (still has placeholder value).")
    elif settings.alpaca_paper_trade and not key.startswith("PK"):
        errors.append(
            f"ALPACA_API_KEY does not start with 'PK' (got '{key[:4]}...'). "
            "Paper trading keys start with PK. "
            "Get yours at https://app.alpaca.markets/paper/dashboard/overview"
        )
    elif not settings.alpaca_paper_trade and not key.startswith("AK"):
        errors.append(
            f"ALPACA_API_KEY does not start with 'AK' (got '{key[:4]}...'). "
            "Live trading keys start with AK. "
            "Set ALPACA_PAPER_TRADE=true to use paper keys (PK…), or use live keys from "
            "https://app.alpaca.markets/live/dashboard/overview"
        )

    if not secret or secret.startswith("your_"):
        errors.append("ALPACA_SECRET_KEY is not set (still has placeholder value).")

    if errors:
        msg = "\n".join(f"  • {e}" for e in errors)
        raise ValueError(f"Configuration errors — fix your .env file:\n{msg}")
