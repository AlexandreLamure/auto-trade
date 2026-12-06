"""
Pre-trade risk validation for committee portfolio decisions.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from agent.decision import TradeOrder
from config.settings import Settings
from servers.portfolio import parse_positions

logger = logging.getLogger(__name__)

# Limit orders stay within this fraction of the last trade: IEX quotes on small
# caps can sit far from the market (KYMR ask $201 with last $165).
LIMIT_BAND = 0.015


@dataclass
class ValidationContext:
    cash_available: float
    portfolio_equity: float
    held_quantities: dict[str, float]
    held_market_value: dict[str, float]
    latest_prices: dict[str, float]
    max_position_pct: float
    max_orders: int


def _order_rank(order: TradeOrder, prices: dict[str, float]) -> float:
    notional = order.quantity * (prices.get(order.symbol, 0.0) or 1.0)
    return order.confidence * notional if order.confidence else notional


def parse_held_quantities(positions_json: str) -> dict[str, float]:
    return {pos.symbol: pos.qty for pos in parse_positions(positions_json)}


def net_orders(orders: list[TradeOrder]) -> list[TradeOrder]:
    """Net buy/sell on the same symbol into a single order per side."""
    nets: dict[tuple[str, str], float] = {}
    rationales: dict[tuple[str, str], str] = {}
    confidences: dict[tuple[str, str], float] = {}
    stops: dict[tuple[str, str], float] = {}
    exit_plans: dict[tuple[str, str], str] = {}
    for order in orders:
        key = (order.symbol, order.side)
        nets[key] = nets.get(key, 0.0) + order.quantity
        if order.rationale:
            rationales[key] = order.rationale
        confidences[key] = max(confidences.get(key, 0.0), order.confidence)
        if order.stop_price:
            stops[key] = order.stop_price
        if order.exit_plan:
            exit_plans[key] = order.exit_plan
    result: list[TradeOrder] = []
    for (symbol, side), qty in nets.items():
        if qty <= 0:
            continue
        result.append(
            TradeOrder(
                symbol=symbol,
                side=side,  # type: ignore[arg-type]
                quantity=qty,
                rationale=rationales.get((symbol, side), ""),
                confidence=confidences.get((symbol, side), 0.0),
                stop_price=stops.get((symbol, side)),
                exit_plan=exit_plans.get((symbol, side), ""),
            )
        )
    return result


def _sells_first(orders: list[TradeOrder]) -> list[TradeOrder]:
    sells = [o for o in orders if o.side == "sell"]
    buys = [o for o in orders if o.side != "sell"]
    return sells + buys


def validate_orders(
    orders: list[TradeOrder],
    ctx: ValidationContext,
) -> tuple[list[TradeOrder], list[str]]:
    """Return (approved_orders, rejection_reasons). Sells run before buys."""
    rejections: list[str] = []
    netted = _sells_first(net_orders(orders))
    sells = [o for o in netted if o.side == "sell"]
    buys = [o for o in netted if o.side != "sell"]
    buys.sort(key=lambda o: _order_rank(o, ctx.latest_prices), reverse=True)

    netted = list(sells) + buys

    if len(netted) > ctx.max_orders:
        rejections.append(
            f"Too many orders ({len(netted)}); max is {ctx.max_orders}. "
            "Keeping sells first, then remaining buys."
        )
        netted = netted[: ctx.max_orders]

    approved: list[TradeOrder] = []
    cash_remaining = ctx.cash_available
    equity = ctx.portfolio_equity if ctx.portfolio_equity > 0 else ctx.cash_available
    max_name_notional = equity * ctx.max_position_pct
    if max_name_notional <= 0 and any(o.side == "buy" for o in netted):
        logger.warning(
            "Buy validation blocked: equity=%.2f max_position_pct=%.2f",
            equity,
            ctx.max_position_pct,
        )
    sell_reserved: dict[str, float] = {}
    sold_notional: dict[str, float] = {}

    for order in netted:
        if order.side == "sell":
            held_qty = ctx.held_quantities.get(order.symbol, 0.0)
            already = sell_reserved.get(order.symbol, 0.0)
            allowed = max(0.0, held_qty - already)
            if allowed <= 0:
                rejections.append(f"SELL {order.symbol}: no position to sell")
                continue
            qty = min(order.quantity, allowed)
            sell_reserved[order.symbol] = already + qty
            price = ctx.latest_prices.get(order.symbol) or 0.0
            proceeds = qty * price if price > 0 else 0.0
            sold_notional[order.symbol] = sold_notional.get(order.symbol, 0.0) + proceeds
            approved.append(
                TradeOrder(
                    symbol=order.symbol,
                    side="sell",
                    quantity=qty,
                    rationale=order.rationale,
                )
            )
            continue

        if max_name_notional <= 0:
            rejections.append(f"BUY {order.symbol}: max position size is zero")
            continue
        if cash_remaining <= 0:
            rejections.append(f"BUY {order.symbol}: insufficient cash")
            continue

        last = ctx.latest_prices.get(order.symbol)
        qty = order.quantity
        if not last or last <= 0:
            rejections.append(
                f"BUY {order.symbol}: no price data; cannot size order safely"
            )
            continue
        # Alpaca reserves cash at the limit price: check cash at the highest limit
        # execution may send. The per-name cap uses the last price.
        price = last * (1 + LIMIT_BAND)

        existing_mv = ctx.held_market_value.get(order.symbol, 0.0)
        existing_mv -= sold_notional.get(order.symbol, 0.0)
        room = max(0.0, max_name_notional - max(0.0, existing_mv))
        max_shares = math.floor(room / last * 10000) / 10000 if room > 0 else 0.0
        max_affordable = math.floor(cash_remaining / price * 10000) / 10000
        cap_shares = min(max_shares, max_affordable)
        if cap_shares <= 0:
            rejections.append(
                f"BUY {order.symbol}: qty below minimum after equity/cash cap "
                f"(price=${price:.2f}, max ${max_name_notional:.2f} per name)"
            )
            continue
        # Fractional qty is allowed here; execution skips sub-1 qty on
        # non-fractionable assets (format_order_qty never rounds up).
        capped = min(qty, cap_shares)
        if capped < qty:
            rejections.append(
                f"BUY {order.symbol}: reduced qty {qty:g} → {capped:g} (equity/cash cap)"
            )
        qty = capped

        if qty <= 0:
            rejections.append(
                f"BUY {order.symbol}: qty below minimum after equity/cash cap "
                f"(price=${price:.2f}, max ${max_name_notional:.2f} per name)"
            )
            continue

        cost = qty * price
        if cost > cash_remaining:
            rejections.append(f"BUY {order.symbol}: cost ${cost:.2f} exceeds cash")
            continue

        approved.append(
            TradeOrder(
                symbol=order.symbol,
                side="buy",
                quantity=qty,
                rationale=order.rationale,
                stop_price=order.stop_price,
                exit_plan=order.exit_plan,
            )
        )
        cash_remaining -= cost

    return approved, rejections


def build_validation_context(
    settings: Settings,
    *,
    cash_available: float,
    positions_json: str,
    latest_prices: dict[str, float] | None = None,
    portfolio_equity: float = 0.0,
) -> ValidationContext:
    prices = latest_prices or {}
    holdings = parse_positions(positions_json)
    held_qty = {pos.symbol: pos.qty for pos in holdings}
    held_mv: dict[str, float] = {}
    for pos in holdings:
        value = pos.market_value
        if value <= 0:
            px = pos.current_price or prices.get(pos.symbol, 0.0)
            value = abs(pos.qty) * px
        held_mv[pos.symbol] = value
    return ValidationContext(
        cash_available=cash_available,
        portfolio_equity=portfolio_equity,
        held_quantities=held_qty or parse_held_quantities(positions_json),
        held_market_value=held_mv,
        latest_prices=prices,
        max_position_pct=settings.max_position_pct,
        max_orders=settings.max_orders_per_cycle,
    )
