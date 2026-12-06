"""Deduplicate signals, LLM-cluster into events, and LLM-enrich."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from config.settings import Settings
from news.models import Signal
from news.sources.base import extract_tickers, url_hash
from news.ticker_check import check_event_tickers
from store import (
    MarketEvent,
    StoredArticle,
    create_event,
    find_article_event_id,
    find_candidate_events,
    find_unenriched_events,
    get_event_articles,
    insert_article,
    update_event,
)
from util.cycle_log import CycleLog
from util.json_parse import extract_json_block
from util.llm_client import OllamaClient
from util.symbols import is_tradeable_equity_symbol
from util.time import utcnow

logger = logging.getLogger(__name__)

MAX_ENRICHMENTS_PER_CYCLE = 200

_JUNK_TITLE = re.compile(
    r"cd rates|high-yield savings|heloc|home equity loan|"
    r"credit card|obituar|soft retirement|visa review|"
    r"refinance rates today|best cd |mortgage and refinance|"
    r"cash back on every purchase",
    re.I,
)
_MACRO_SOURCES = (
    "rss:fed_press",
    "rss:treasury",
    "rss:investing_macro",
    "rss:fda_press",
)

PAIR_SYSTEM_PROMPT = """\
You decide whether a news article belongs to an existing market event or is a new story.

Articles about the same corporate action, earnings report, regulatory filing, or macro
headline should share one event. Different stories for the same ticker stay separate.

Respond with ONLY a fenced JSON block:
```json
{
  "attach_to": "event_id or null",
  "confidence": 0.85,
  "reason": "one short sentence"
}
```

Use null when this article is a distinct event. Only use an id from the candidate list."""

ENRICH_SYSTEM_PROMPT = """\
You are a financial market analyst. Given multiple signals about the same market event,
produce a concise structured summary for traders. Signals come from sources with varying
reliability (SEC filings and IR press releases are most authoritative; social media
is least).

Assign tickers only if the company or ticker is explicitly in the signals.
Never copy a ticker from a feed name. Never use FOREX:, CRYPTO:, futures, indexes,
or made-up labels (AI-RELATED, SPACEX). Leave tickers empty for pure macro items.

Respond with ONLY a fenced JSON block:
```json
{
  "summary": "2-4 sentence summary of the event and market impact",
  "event_type": "earnings|macro|regulatory|m_and_a|product|guidance|analyst|other",
  "sentiment": "bullish|bearish|neutral",
  "importance": 1,
  "confidence": 0.8,
  "tickers": ["AAPL"],
  "companies": ["Apple Inc"]
}
```

importance: 1=minor, 5=major market-moving. confidence: 0.0-1.0 how certain the analysis is."""


@dataclass
class EnrichedEvent:
    summary: str
    event_type: str
    sentiment: str
    importance: int
    confidence: float
    tickers: list[str]
    companies: list[str]


@dataclass
class PairDecision:
    event_id: str | None
    confidence: float
    reason: str


def _parse_enrichment(text: str) -> EnrichedEvent | None:
    raw = extract_json_block(text) or text.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    importance = data.get("importance", 1)
    confidence = data.get("confidence", 0.5)
    try:
        importance = max(1, min(5, int(importance)))
    except (TypeError, ValueError):
        importance = 1
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        confidence = 0.5

    tickers = data.get("tickers") or []
    companies = data.get("companies") or []
    if not isinstance(tickers, list):
        tickers = []
    if not isinstance(companies, list):
        companies = []

    return EnrichedEvent(
        summary=str(data.get("summary") or "").strip(),
        event_type=str(data.get("event_type") or "other").strip(),
        sentiment=str(data.get("sentiment") or "neutral").strip(),
        importance=importance,
        confidence=confidence,
        tickers=[str(t).upper() for t in tickers if t and is_tradeable_equity_symbol(str(t))],
        companies=[str(c) for c in companies if c],
    )


def _parse_pairing(text: str, valid_ids: set[str]) -> PairDecision | None:
    raw = extract_json_block(text) or text.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    attach = data.get("attach_to")
    event_id: str | None = None
    if attach is not None and str(attach).strip().lower() not in ("", "null", "none"):
        candidate_id = str(attach).strip()
        if candidate_id in valid_ids:
            event_id = candidate_id

    confidence = data.get("confidence", 0.5)
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        confidence = 0.5

    reason = str(data.get("reason") or "").strip()
    return PairDecision(event_id=event_id, confidence=confidence, reason=reason)


def _format_candidates(candidates: list[MarketEvent]) -> str:
    if not candidates:
        return "(no candidates)"
    lines: list[str] = []
    for i, event in enumerate(candidates, 1):
        tickers = ", ".join(event.tickers) if event.tickers else "—"
        lines.append(
            f"Candidate {i}:\n"
            f"  id: {event.id}\n"
            f"  tickers: {tickers}\n"
            f"  articles: {event.article_count}\n"
            f"  summary: {event.summary}"
        )
    return "\n\n".join(lines)


def _signal_tickers(signal: Signal, watchlist: list[str]) -> list[str]:
    hints = list(signal.tickers_hint)
    extracted = extract_tickers(f"{signal.title} {signal.snippet}", known=watchlist)
    return [
        t
        for t in dict.fromkeys(hints + extracted)
        if is_tradeable_equity_symbol(t)
    ]


def _should_ingest_signal(signal: Signal, watchlist: list[str]) -> bool:
    """Drop noisy low-signal sources that lack watchlist ticker relevance."""
    if _JUNK_TITLE.search(signal.title or ""):
        return False

    watchset = {s.upper() for s in watchlist}
    tickers = _signal_tickers(signal, watchlist)

    if signal.source.startswith("sec_edgar"):
        if not tickers or not any(t in watchset for t in tickers):
            return False
        if any(t.endswith("W") for t in tickers):
            return False

    if not tickers:
        return signal.source.startswith(_MACRO_SOURCES)

    return True


def _enrichment_priority(event_signals: list[Signal], watchlist: list[str]) -> float:
    watchset = {s.upper() for s in watchlist}
    tickers = set()
    for sig in event_signals:
        tickers.update(_signal_tickers(sig, watchlist))
    watchlist_hit = bool(tickers & watchset)
    max_weight = max((s.weight for s in event_signals), default=0.5)
    low_source = any(
        s.source.startswith("stocktwits")
        for s in event_signals
    )
    score = max_weight * 10.0
    if watchlist_hit:
        score += 100.0
    if any(s.weight >= 0.9 for s in event_signals):
        score += 25.0
    if low_source:
        score -= 30.0
    return score


def _log_event_enrichment(
    log: CycleLog,
    event_id: str,
    event_signals: list[Signal],
    enriched: EnrichedEvent,
    *,
    parsed_ok: bool,
) -> None:
    log.line(f"Event {event_id[:8]} ({len(event_signals)} article(s)):")
    for sig in event_signals:
        log.line(f"  • [{sig.source}] {sig.title}")
    if parsed_ok:
        log.line(
            f"  LLM → type={enriched.event_type} sentiment={enriched.sentiment} "
            f"importance={enriched.importance} confidence={enriched.confidence:.2f} "
            f"tickers={', '.join(enriched.tickers) or '—'}"
        )
        log.line(f"  Summary: {enriched.summary}")
    else:
        logger.warning(
            "LLM unparseable JSON for event %s; headline fallback → "
            "type=%s sentiment=%s importance=%d confidence=%.2f",
            event_id[:8],
            enriched.event_type,
            enriched.sentiment,
            enriched.importance,
            enriched.confidence,
        )


async def _llm_pair_signal(
    llm: OllamaClient,
    signal: Signal,
    tickers: list[str],
    candidates: list[MarketEvent],
) -> PairDecision:
    if not candidates:
        return PairDecision(event_id=None, confidence=1.0, reason="no candidates")

    valid_ids = {e.id for e in candidates}
    user_prompt = (
        "New article:\n"
        f"  Title: {signal.title}\n"
        f"  Source: {signal.source}\n"
        f"  Tickers: {', '.join(tickers) or '—'}\n"
        f"  Snippet: {signal.snippet}\n\n"
        "Existing events:\n\n"
        f"{_format_candidates(candidates)}"
    )

    response = await llm.chat(
        [
            {"role": "system", "content": PAIR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    )

    parsed = _parse_pairing(response.content or "", valid_ids)
    if parsed is not None:
        return parsed

    logger.warning("LLM unparseable pairing JSON for: %s", signal.title[:80])
    return PairDecision(event_id=None, confidence=0.0, reason="parse error")


async def _enrich_event(
    llm: OllamaClient,
    signals: list[Signal],
) -> tuple[EnrichedEvent, bool]:
    lines = []
    for i, sig in enumerate(signals, 1):
        lines.append(f"Signal {i}:")
        lines.append(f"  Title: {sig.title}")
        lines.append(f"  Source: {sig.source} (weight: {sig.weight:.2f})")
        lines.append(f"  Snippet: {sig.snippet}")
        lines.append("")

    user_prompt = "Analyze these related signals:\n\n" + "\n".join(lines)

    response = await llm.chat(
        [
            {"role": "system", "content": ENRICH_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    )

    content = response.content or ""
    enriched = _parse_enrichment(content)
    if enriched and enriched.summary:
        return enriched, True

    title = signals[0].title if signals else "Unknown event"
    tickers = _signal_tickers(signals[0], []) if signals else []
    return (
        EnrichedEvent(
            summary=title,
            event_type="other",
            sentiment="neutral",
            importance=2,
            confidence=0.3,
            tickers=tickers,
            companies=[],
        ),
        False,
    )


def _signals_from_articles(articles: list[StoredArticle]) -> list[Signal]:
    return [
        Signal(
            url=a.url,
            title=a.title,
            source=a.source,
            published_at=a.published_at,
            snippet=a.snippet,
            weight=a.weight,
        )
        for a in articles
    ]


async def _persist_enrichment(
    llm: OllamaClient,
    db_path: str,
    event_id: str,
    event_signals: list[Signal],
    log: CycleLog,
    stats: dict[str, int],
    assets: dict[str, str] | None,
) -> None:
    enriched, parsed_ok = await _enrich_event(llm, event_signals)
    _log_event_enrichment(
        log,
        event_id,
        event_signals,
        enriched,
        parsed_ok=parsed_ok,
    )
    if assets is not None and enriched.tickers:
        text = " ".join([enriched.summary] + [f"{s.title} {s.snippet}" for s in event_signals])
        enriched.tickers, dropped = check_event_tickers(
            enriched.tickers, enriched.companies, text, assets
        )
        if dropped:
            log.line(f"  Dropped tickers (not listed or not named in the text): {', '.join(dropped)}")
    update_event(
        db_path,
        event_id,
        summary=enriched.summary,
        event_type=enriched.event_type,
        sentiment=enriched.sentiment,
        importance=enriched.importance,
        confidence=enriched.confidence,
        tickers=enriched.tickers,
        companies=enriched.companies,
        article_count=len(event_signals),
        last_seen_at=utcnow(),
    )
    stats["updated_events"] += 1


async def process_signals(
    settings: Settings,
    signals: list[Signal],
    llm: OllamaClient,
    watchlist: list[str],
    log: CycleLog,
    assets: dict[str, str] | None = None,
) -> dict[str, int]:
    """Ingest new signals: dedupe, LLM-cluster, enrich, persist.

    *assets* ({symbol: name} of listed US equities) filters enriched tickers; None skips the check.
    """
    db_path = settings.event_store_path
    stats = {"fetched": len(signals), "new": 0, "skipped": 0, "updated_events": 0}
    events_to_enrich: dict[str, list[Signal]] = {}

    if signals:
        log.section("Clustering")

    for signal in signals:
        if not _should_ingest_signal(signal, watchlist):
            stats["skipped"] += 1
            continue

        h = url_hash(signal.url)
        if find_article_event_id(db_path, h) is not None:
            stats["skipped"] += 1
            continue

        tickers = _signal_tickers(signal, watchlist)
        candidates = find_candidate_events(
            db_path,
            tickers,
            since_hours=settings.events_since_hours,
        )
        decision = await _llm_pair_signal(llm, signal, tickers, candidates)

        if decision.event_id is None:
            event_id = create_event(
                db_path,
                summary=signal.title,
                tickers=tickers,
                first_seen_at=signal.published_at or utcnow(),
                last_seen_at=utcnow(),
            )
            log.line(
                f"Pair → NEW ({decision.confidence:.2f}) "
                f"[{signal.source}] {signal.title}"
            )
            if decision.reason:
                log.line(f"  {decision.reason}")
        else:
            event_id = decision.event_id
            log.line(
                f"Pair → {event_id[:8]} ({decision.confidence:.2f}) "
                f"[{signal.source}] {signal.title}"
            )
            if decision.reason:
                log.line(f"  {decision.reason}")

        insert_article(
            db_path,
            url=signal.url,
            url_hash=h,
            title=signal.title,
            source=signal.source,
            snippet=signal.snippet,
            event_id=event_id,
            published_at=signal.published_at,
            weight=signal.weight,
        )
        stats["new"] += 1
        stored = get_event_articles(db_path, event_id)
        events_to_enrich[event_id] = _signals_from_articles(stored)

    if events_to_enrich:
        log.section("Enrichment")

    enriched_count = 0
    enrich_queue = sorted(
        events_to_enrich.items(),
        key=lambda item: _enrichment_priority(item[1], watchlist),
        reverse=True,
    )
    for event_id, event_signals in enrich_queue:
        if enriched_count >= MAX_ENRICHMENTS_PER_CYCLE:
            log.line(
                f"Enrichment cap reached ({MAX_ENRICHMENTS_PER_CYCLE}); "
                "remaining events skipped"
            )
            break
        await _persist_enrichment(llm, db_path, event_id, event_signals, log, stats, assets)
        enriched_count += 1

    backfill_ids = [
        eid for eid in find_unenriched_events(db_path, limit=50)
        if eid not in events_to_enrich
    ]
    for event_id in backfill_ids:
        if enriched_count >= MAX_ENRICHMENTS_PER_CYCLE:
            break
        stored = get_event_articles(db_path, event_id)
        if not stored:
            continue
        await _persist_enrichment(
            llm, db_path, event_id, _signals_from_articles(stored), log, stats, assets
        )
        enriched_count += 1

    return stats
