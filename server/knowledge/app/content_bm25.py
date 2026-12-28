"""BM25 statistics and the lexical leg's plan on content shards
(docs/architecture/content-shards.md#the-lexical-leg).

A search scope's term statistics come from the cell's rollup
(docs/architecture/content-shards.md#term-statistics) in one statement before the shard
statements: the corpus rows of the scope's slices and the rows of the query's terms. A
process keeps each scope's merged statistics at the stamp it read, the write times of the
slices' corpus rows, and serves them for `knowledge_bm25_corpus_ttl_s` after that read. A
read that finds the same stamp adds its terms to the entry; one that finds another replaces
it. The cache only spares reads: a miss reads the rollup. ClickHouse-only and Loom Lite
never call this module: only content shards feed the rollup."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from server.core import bm25
from server.core.content_directory import Entry
from server.core.ttl_cache import TtlCache
from server.knowledge.domain import content_postings as postings
from server.knowledge.domain.content_postings import (
    CORPUS_TERM,
    LexicalPlan,
    ScopeStats,
    TermStats,
)
from server.knowledge.store import content_postings as store
from server.knowledge.store import content_term_stats as rollup
from server.settings import settings

# A namespace's rows on one shard: (ns_id, shard).
Slice = tuple[int, int]


@dataclass(frozen=True)
class _Scope:
    # When (monotonic) the read that found `stamp` was sent.
    checked: float
    # (ns_id, shard, write time in ms) of each slice's corpus row the rollup holds.
    stamp: frozenset[tuple[int, int, int]]
    chunks: int
    length: int
    # Each term read, merged over the slices; None for one no slice holds.
    terms: Mapping[int, TermStats | None]


def _weight(entry: _Scope) -> int:
    return 1 + sum(1 + len(t.crossings) for t in entry.terms.values() if t is not None)


# The merged levels one process keeps, at most 65 a term and about 160 bytes each, so about
# 40 MB.
# not a setting: a guard on process memory; a scope dropped from it is only read again
_LEVELS_KEPT = 250_000
# (org_id, the scope's slices in order) -> its statistics. The setting is live, so a reader
# checks the age too, as the cell's caches do.
_SCOPES: TtlCache[tuple[int, tuple[Slice, ...]], _Scope] = TtlCache(
    lambda: settings.knowledge_bm25_corpus_ttl_s,
    name="knowledge.content_scope_stats",
    maxsize=10_000,
    weigh=_weight,
    maxweight=_LEVELS_KEPT,
)


def query_terms(text: str) -> list[int]:
    """The ids of the query's terms, in query order, as the cell's leg tokenizes a query."""
    return [postings.term_id(t) for t in bm25.query_tokens(text, min_len=bm25.MIN_TERM_LEN)]


def slices(entries: Iterable[Entry]) -> list[Slice]:
    """The slices of the namespaces of `entries`: each on every shard that holds its writer
    buckets."""
    return sorted({(e.ns_id, shard) for e in entries for shard in e.shard_ids()})


def _read(rows: Sequence[Mapping[str, Any]], terms: Sequence[int], checked: float) -> _Scope:
    """A scope's statistics from its rollup rows."""
    stamp: set[tuple[int, int, int]] = set()
    chunks = length = 0
    by_term: dict[int, list[TermStats]] = {t: [] for t in terms}
    for r in rows:
        term = int(r["term"])
        if term == CORPUS_TERM:
            stamp.add((int(r["ns_id"]), int(r["shard"]), int(r["refreshed_ms"])))
            chunks += max(int(r["chunks"]), 0)
            length += max(int(r["postings"]), 0)
        elif term in by_term:
            by_term[term].append(postings.term_stats(r["chunks"], r["crossings"]))
    merged = {t: postings.merged(found) for t, found in by_term.items()}
    return _Scope(checked, frozenset(stamp), chunks, length, merged)


async def scope_stats(org_id: int, scope: Sequence[Slice], terms: Sequence[int]) -> ScopeStats:
    """The statistics of the slices `scope` of org `org_id` for `terms`: the process's
    entry while it is younger than `knowledge_bm25_corpus_ttl_s` and holds every term, and
    otherwise one read of the rollup."""
    key = (org_id, tuple(sorted(set(scope))))
    terms = list(dict.fromkeys(t for t in terms if t != CORPUS_TERM))
    kept = _SCOPES.get(key)
    fresh = (
        kept is not None and time.monotonic() - kept.checked < settings.knowledge_bm25_corpus_ttl_s
    )
    if kept is None or not fresh or any(t not in kept.terms for t in terms):
        started, generation = time.monotonic(), _SCOPES.generation
        rows = await rollup.scope_rows(org_id, key[1], [CORPUS_TERM, *terms])
        read = _read(rows, terms, started)
        if kept is not None and kept.stamp == read.stamp:
            read = _Scope(
                read.checked, read.stamp, read.chunks, read.length, {**kept.terms, **read.terms}
            )
        _SCOPES.put(key, read, started=started, generation=generation)
        kept = read
    found = {t: s for t in terms if (s := kept.terms.get(t)) is not None}
    return ScopeStats(kept.chunks, kept.length, found)


def lexical_plan(scope: ScopeStats, terms: Sequence[int], share: float | None) -> LexicalPlan:
    """The leg's plan for a reader of `share` of the scope (None: not estimated)."""
    return postings.plan(
        scope,
        terms,
        share,
        budget=settings.knowledge_content_lexical_postings_per_term,
        margin=settings.knowledge_content_lexical_read_margin,
        cap=settings.knowledge_content_lexical_df_share_cap,
        widen_max=settings.knowledge_content_lexical_widen_max,
    )


def leg_statement(
    org_id: int,
    ns_ids: Sequence[int],
    plan: LexicalPlan,
    readable: tuple[str, Mapping[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """The leg's statement for one shard, the same plan on each: the scope's namespaces
    `ns_ids` there, scored with the scope's statistics, the shard's best
    `knowledge_content_lexical_candidates` kept."""
    return store.leg_sql(
        org_id,
        ns_ids,
        plan.reads,
        plan.summed.idfs,
        plan.summed.avgdl,
        readable,
        settings.knowledge_content_lexical_candidates,
    )


def reset_cache() -> None:
    _SCOPES.clear()


__all__ = [
    "Slice",
    "leg_statement",
    "lexical_plan",
    "query_terms",
    "reset_cache",
    "scope_stats",
    "slices",
]
