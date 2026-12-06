"""Alpaca MCP helpers shared by the news watchlist and trading research."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from servers.manager import MCPManager
from util.symbols import is_tradeable_equity_symbol
from util.time import parse_iso, utcnow

logger = logging.getLogger(__name__)


@dataclass
class Position:
    symbol: str
    qty: float
    avg_entry_price: float = 0.0
    current_price: float = 0.0
    market_value: float = 0.0
    unrealized_pl: float = 0.0
    unrealized_plpc: float = 0.0
    cost_basis: float = 0.0
    days_held: int | None = None
    name: str = ""
    stop_price: float = 0.0  # open protective sell stop, 0 = none


@dataclass
class PositionsAndMovers:
    positions_json: str
    movers_json: str
    held: list[str]
    mover_symbols: list[str]


def parse_mcp_json(text: str) -> Any:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def unwrap_alpaca_payload(raw: Any, *, _depth: int = 0) -> Any:
    """Unwrap Alpaca MCP responses (security wrapper, nested data, JSON strings)."""
    if _depth > 5:
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return raw
            return unwrap_alpaca_payload(parsed, _depth=_depth + 1)
        return raw
    if not isinstance(raw, dict):
        return raw
    for key in ("data", "result", "output"):
        inner = raw.get(key)
        if inner is None:
            continue
        if isinstance(inner, (dict, list, str)):
            return unwrap_alpaca_payload(inner, _depth=_depth + 1)
    if "_alpaca_mcp_security" in raw:
        rest = {k: v for k, v in raw.items() if k != "_alpaca_mcp_security"}
        if rest:
            return unwrap_alpaca_payload(rest, _depth=_depth + 1)
    return raw


def parse_float_field(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _position_dicts(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        positions = payload
    elif isinstance(payload, dict):
        positions = payload.get("result") or payload.get("positions") or []
    else:
        return []
    if not isinstance(positions, list):
        return []
    return [pos for pos in positions if isinstance(pos, dict)]


def parse_positions(positions_json: str) -> list[Position]:
    """Parse Alpaca positions into structured holdings with P&L fields."""
    raw = parse_mcp_json(positions_json)
    if raw is None:
        return []
    result: list[Position] = []
    for pos in _position_dicts(unwrap_alpaca_payload(raw)):
        symbol = str(pos.get("symbol", "")).upper().strip()
        if not symbol:
            continue
        qty = parse_float_field(pos.get("qty") or pos.get("quantity"))
        avg = parse_float_field(pos.get("avg_entry_price") or pos.get("avg_entry"))
        price = parse_float_field(pos.get("current_price") or pos.get("asset_current_price"))
        market_value = parse_float_field(pos.get("market_value"))
        if market_value == 0.0 and price > 0 and qty:
            market_value = price * qty
        cost = parse_float_field(pos.get("cost_basis") or pos.get("cost"))
        if cost == 0.0 and avg > 0 and qty:
            cost = avg * abs(qty)
        unrealized = parse_float_field(pos.get("unrealized_pl") or pos.get("unrealized_intraday_pl"))
        plpc = parse_float_field(pos.get("unrealized_plpc"))
        if plpc == 0.0 and cost:
            plpc = unrealized / abs(cost)
        result.append(
            Position(
                symbol=symbol,
                qty=qty,
                avg_entry_price=avg,
                current_price=price,
                market_value=market_value,
                unrealized_pl=unrealized,
                unrealized_plpc=plpc,
                cost_basis=cost,
            )
        )
    return result


def estimate_days_held(orders_json: str) -> dict[str, int]:
    """Approximate days held from the oldest filled buy in recent orders."""
    raw = parse_mcp_json(orders_json)
    if raw is None:
        return {}
    payload = unwrap_alpaca_payload(raw)
    orders = payload if isinstance(payload, list) else []
    if isinstance(payload, dict):
        orders = payload.get("orders") or payload.get("result") or []
    if not isinstance(orders, list):
        return {}

    oldest: dict[str, datetime] = {}
    now = utcnow()
    for item in orders:
        if not isinstance(item, dict):
            continue
        side = str(item.get("side", "")).lower()
        status = str(item.get("status", "")).lower()
        if side != "buy" or status not in ("filled", "partially_filled"):
            continue
        symbol = str(item.get("symbol", "")).upper().strip()
        filled_at = parse_iso(
            str(item.get("filled_at") or item.get("submitted_at") or "")
        )
        if not symbol or filled_at is None:
            continue
        if filled_at.tzinfo is None:
            filled_at = filled_at.replace(tzinfo=timezone.utc)
        previous = oldest.get(symbol)
        if previous is None or filled_at < previous:
            oldest[symbol] = filled_at

    days: dict[str, int] = {}
    for symbol, when in oldest.items():
        days[symbol] = max(0, (now - when).days)
    return days


def format_holdings_table(
    positions: list[Position], *, equity: float
) -> str:
    """Markdown table: qty, cost, last, unrealized, weight, days held."""
    if not positions:
        return "_No open positions._"
    lines = [
        "| Symbol | Name | Qty | Avg cost | Last | Unrealized | Weight | Days held | Stop |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pos in positions:
        weight = (pos.market_value / equity * 100.0) if equity > 0 else 0.0
        pl_pct = pos.unrealized_plpc * 100.0
        # Alpaca sometimes already stores percent (e.g. 1.5 meaning 150%).
        if abs(pos.unrealized_plpc) > 2:
            pl_pct = pos.unrealized_plpc
        days = "—" if pos.days_held is None else str(pos.days_held)
        name = pos.name or "—"
        stop = "none"
        if pos.stop_price > 0:
            stop = f"${pos.stop_price:.2f}"
            if pos.current_price > 0:
                stop += f" ({(pos.stop_price / pos.current_price - 1) * 100:+.1f}%)"
        lines.append(
            f"| {pos.symbol} | {name} | {pos.qty:g} | ${pos.avg_entry_price:.2f} | "
            f"${pos.current_price:.2f} | {pl_pct:+.1f}% (${pos.unrealized_pl:,.0f}) | "
            f"{weight:.1f}% | {days} | {stop} |"
        )
    return "\n".join(lines)


def iter_positions(payload: Any) -> list[tuple[str, float]]:
    """Return (symbol, quantity) pairs from an Alpaca positions payload."""
    held: list[tuple[str, float]] = []
    for pos in _position_dicts(payload):
        symbol = str(pos.get("symbol", "")).upper().strip()
        if not symbol:
            continue
        qty = parse_float_field(pos.get("qty") or pos.get("quantity"))
        held.append((symbol, qty))
    return held


def extract_position_symbols(positions_result: str) -> list[str]:
    """Return held ticker symbols from get_all_positions JSON."""
    raw = parse_mcp_json(positions_result)
    if raw is None:
        return []
    return [symbol for symbol, _ in iter_positions(unwrap_alpaca_payload(raw))]


def _rank_mover_side(items: Any, *, min_price: float, limit: int) -> list[str]:
    if not isinstance(items, list):
        return []
    ranked: list[tuple[float, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        symbol = str(item.get("symbol", "")).upper().strip()
        if not is_tradeable_equity_symbol(symbol):
            continue
        price = parse_float_field(item.get("price") or item.get("p"))
        if 0 < price < min_price:
            continue
        pct = abs(
            parse_float_field(
                item.get("percent_change")
                or item.get("change_percent")
                or item.get("percent")
            )
        )
        ranked.append((-pct, symbol))
    ranked.sort(key=lambda pair: pair[0])
    symbols: list[str] = []
    seen: set[str] = set()
    for _, symbol in ranked:
        if symbol in seen:
            continue
        seen.add(symbol)
        symbols.append(symbol)
        if len(symbols) >= limit:
            break
    return symbols


def format_movers(movers_json: str, *, min_price: float, limit: int = 8) -> str:
    """One line each for top gainers and losers, excluding warrants and sub-min-price names."""
    raw = parse_mcp_json(movers_json)
    payload = unwrap_alpaca_payload(raw) if raw is not None else None
    if not isinstance(payload, dict):
        return ""
    lines: list[str] = []
    for key, label in (("gainers", "Top gainers"), ("losers", "Top losers")):
        items: list[str] = []
        for item in payload.get(key) or []:
            if not isinstance(item, dict):
                continue
            symbol = str(item.get("symbol", "")).upper().strip()
            price = parse_float_field(item.get("price"))
            if not is_tradeable_equity_symbol(symbol) or price < min_price:
                continue
            pct = parse_float_field(item.get("percent_change"))
            items.append(f"{symbol} {pct:+.1f}% (${price:.2f})")
            if len(items) >= limit:
                break
        lines.append(f"- {label}: {', '.join(items) or 'none'}")
    return "\n".join(lines)


_DEAD_ORDER_STATUSES = frozenset({"canceled", "expired", "rejected", "replaced"})


def _order_items(orders_json: str) -> list[dict[str, Any]]:
    raw = parse_mcp_json(orders_json)
    payload = unwrap_alpaca_payload(raw) if raw is not None else None
    if isinstance(payload, dict):
        payload = payload.get("orders") or payload.get("result") or []
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def _is_open_sell_stop(item: dict[str, Any]) -> bool:
    status = str(item.get("status", ""))
    return (
        str(item.get("side", "")).lower() == "sell"
        and "stop" in str(item.get("type", ""))
        and status not in _DEAD_ORDER_STATUSES
        and status not in {"filled", "pending_replace"}  # pending_replace: superseded
    )


def open_stop_prices(orders_json: str) -> dict[str, float]:
    """Highest open protective sell-stop price per symbol."""
    stops: dict[str, float] = {}
    for item in _order_items(orders_json):
        if _is_open_sell_stop(item):
            symbol = str(item.get("symbol", "")).upper()
            stops[symbol] = max(stops.get(symbol, 0.0), parse_float_field(item.get("stop_price")))
    return stops


def format_recent_orders(orders_json: str, *, limit: int = 12) -> str:
    """Markdown table of recent filled and still-open orders (newest first)."""
    items = _order_items(orders_json)
    if not items:
        return ""
    rows: list[str] = []
    for item in items:
        if len(rows) >= limit:
            break
        if str(item.get("status", "")) in _DEAD_ORDER_STATUSES:
            continue
        when = str(item.get("filled_at") or item.get("submitted_at") or "")[:10]
        fill = parse_float_field(item.get("filled_avg_price"))
        qty = parse_float_field(item.get("filled_qty")) or parse_float_field(item.get("qty"))
        kind = str(item.get("type", ""))
        stop = parse_float_field(item.get("stop_price"))
        if stop > 0:
            kind = f"{kind} @ ${stop:.2f}"
        # An open stop is protection waiting to trigger, not a sale.
        status = "open stop, not triggered" if _is_open_sell_stop(item) else item.get("status", "")
        rows.append(
            f"| {when} | {item.get('symbol', '')} | {item.get('side', '')} | {qty:g} | "
            f"{kind} | {status} | {f'${fill:.2f}' if fill else '—'} |"
        )
    if not rows:
        return "_No recent orders._"
    return "\n".join(
        [
            "| Date | Symbol | Side | Qty | Type | Status | Fill price |",
            "| --- | --- | --- | ---: | --- | --- | ---: |",
            *rows,
        ]
    )


def extract_mover_symbols(
    movers_result: str,
    n: int = 3,
    *,
    n_gainers: int | None = None,
    n_losers: int | None = None,
    min_price: float = 5.0,
) -> list[str]:
    """Return gainer and loser tickers from get_market_movers JSON."""
    raw = parse_mcp_json(movers_result)
    if raw is None:
        return []

    payload = unwrap_alpaca_payload(raw)
    if not isinstance(payload, dict):
        return []

    gainer_n = n_gainers if n_gainers is not None else max(1, (n + 1) // 2)
    loser_n = n_losers if n_losers is not None else max(1, n // 2)
    gainers = _rank_mover_side(
        payload.get("gainers") or [], min_price=min_price, limit=gainer_n
    )
    losers = _rank_mover_side(
        payload.get("losers") or [], min_price=min_price, limit=loser_n
    )
    merged: list[str] = []
    seen: set[str] = set()
    # Interleave so a gainer-heavy tape cannot crowd out oversold names.
    for pair in zip(gainers, losers):
        for symbol in pair:
            if symbol in seen:
                continue
            seen.add(symbol)
            merged.append(symbol)
    for symbol in gainers[len(losers) :] + losers[len(gainers) :]:
        if symbol in seen:
            continue
        seen.add(symbol)
        merged.append(symbol)
    return merged


async def call_mcp_tool(
    manager: MCPManager,
    name: str,
    arguments: dict[str, Any] | None = None,
    tool_call_log: list[dict[str, Any]] | None = None,
) -> str:
    """Execute one MCP tool and optionally append to *tool_call_log*."""
    args = arguments or {}
    try:
        result = await manager.call_tool(name, args)
        result_text = manager.result_to_text(result)
    except Exception as exc:  # noqa: BLE001
        result_text = f"ERROR executing tool '{name}': {exc}"
        logger.warning(result_text)

    if tool_call_log is not None:
        tool_call_log.append({"name": name, "args": args, "result": result_text})
    return result_text


async def load_positions_and_movers(
    manager: MCPManager,
    *,
    n_movers: int,
    min_price: float = 5.0,
    tool_call_log: list[dict[str, Any]] | None = None,
) -> PositionsAndMovers:
    """Fetch open positions and market movers in one place."""
    positions_json = await call_mcp_tool(
        manager, "get_all_positions", tool_call_log=tool_call_log
    )
    movers_json = await call_mcp_tool(
        manager,
        "get_market_movers",
        # Top lists are mostly warrants and pennies; fetch more so real names remain.
        {"market_type": "stocks", "top": 50},
        tool_call_log=tool_call_log,
    )
    return PositionsAndMovers(
        positions_json=positions_json,
        movers_json=movers_json,
        held=extract_position_symbols(positions_json),
        mover_symbols=extract_mover_symbols(
            movers_json, n=n_movers, min_price=min_price
        ),
    )
