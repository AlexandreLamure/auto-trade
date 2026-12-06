"""Check LLM-assigned event tickers against Alpaca's listed US equities.

The enrichment LLM often maps a company to the wrong ticker (Dai Nippon Printing
→ DNP, a US income fund; Cadeler → CADL, Candel Therapeutics). A ticker is kept
only if it is a tradable, exchange-listed US asset whose company the event text
names, or which the text cites by symbol without another company claiming it.
"""

from __future__ import annotations

import logging
import re

import httpx

logger = logging.getLogger(__name__)

PAPER_URL = "https://paper-api.alpaca.markets/v2/assets"
LIVE_URL = "https://api.alpaca.markets/v2/assets"

# Words that do not identify a company (legal forms, share classes, fillers).
_GENERIC = frozenset(
    "inc incorporated corp corporation co company companies ltd limited plc sa nv ag se "
    "lp llc holdings holding group class a b c common stock shares share ordinary ads "
    "adr american depositary depository sponsored representing each one par value "
    "the and of new trust fund etf".split()
)


async def load_listed_assets(api_key: str, secret_key: str, *, paper: bool) -> dict[str, str]:
    """Return {symbol: company name} for tradable, exchange-listed US equities."""
    headers = {"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret_key}
    async with httpx.AsyncClient(timeout=60, headers=headers) as client:
        resp = await client.get(
            PAPER_URL if paper else LIVE_URL,
            params={"status": "active", "asset_class": "us_equity"},
        )
        resp.raise_for_status()
    return {
        str(a["symbol"]).upper(): str(a.get("name") or "")
        for a in resp.json()
        if a.get("tradable") and a.get("exchange") != "OTC"
    }


def _words(name: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", name.lower()) if w not in _GENERIC]


def _acronym(words: list[str]) -> str:
    return "".join(w[0] for w in words)


def ticker_matches_event(
    ticker: str, asset_name: str, companies: list[str], text: str
) -> bool:
    """True if *text* (summary, companies, article titles/snippets) is about *asset_name*."""
    sym = ticker.lower()
    name_words = _words(asset_name)
    if name_words:
        # "Flex Ltd" names FLEX, but an all-caps "(DNP)" is a symbol citation (below).
        for word in {name_words[0], "".join(name_words[:2])}:
            hits = re.finditer(rf"\b{re.escape(word)}\b", text, re.IGNORECASE)
            if any(word != sym or m.group(0) != ticker for m in hits):
                return True
    if not re.search(rf"\b{re.escape(ticker)}\b", text):
        return False
    # Cited by symbol: reject when a different company abbreviates to it
    # (Dai Nippon Printing → DNP, Royal Bank of Canada → RBC).
    for company in companies:
        words = _words(company)
        if not words or words == [sym]:
            continue
        claims = words[0] == sym or _acronym(words) == sym
        same = name_words and (words[0] == name_words[0] or words[0] == _acronym(name_words))
        if claims and not same:
            return False
    return True


def check_event_tickers(
    tickers: list[str],
    companies: list[str],
    text: str,
    assets: dict[str, str],
) -> tuple[list[str], list[str]]:
    """Split *tickers* into (kept, dropped)."""
    full_text = " ".join([text, *companies])
    kept: list[str] = []
    dropped: list[str] = []
    for ticker in tickers:
        name = assets.get(ticker)
        if name is not None and ticker_matches_event(ticker, name, companies, full_text):
            kept.append(ticker)
        else:
            dropped.append(ticker)
    return kept, dropped
