"""The term statistics refresh (docs/architecture/content-shards.md#term-statistics).

Each content shard's `term_changes` holds, by hour, the terms of each namespace that a
`term_df` insert touched. A pass reads each shard's settled hours, oldest first, and for
each namespace changed in one rewrites the cell's `loom.content_term_stats` rows of its
changed terms from `term_df`, then its corpus row, whose write time is the namespace's
stamp. An hour is dropped once every namespace in it is written. A rewrite reads the
current counts, so a pass cut short, or a term read again in a later hour, writes the same
row again."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

from server.core import ch, content_directory, content_placement, org_registry
from server.core.content_placement import Placed
from server.knowledge.domain.content_postings import CORPUS_TERM
from server.knowledge.store import content_postings as postings
from server.knowledge.store import content_term_stats as store
from server.settings import settings
from server.workers import pass_context

# not a setting: the changed terms one read of `term_changes` and one of `term_df` take
PAGE = 10_000


@dataclass
class Result:
    # Hours read and dropped.
    hours: int = 0
    # Namespaces whose rows were rewritten.
    namespaces: int = 0
    # Rollup rows written, corpus rows among them.
    rows: int = 0
    # Namespaces left in their hour because their org takes no work now.
    held: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "hours": self.hours,
            "namespaces": self.namespaces,
            "rows": self.rows,
            "held": self.held,
        }


def _row(placed: Placed, shard: int, term: int, read: dict[str, Any] | None) -> dict[str, Any]:
    """The rollup row of `term` in a namespace from its `term_df` read, as summed there: a
    mirror's terms count postings and no chunk. A term `term_df` does not hold counts
    zero."""
    row: dict[str, Any] = {
        "org": placed.org,
        "namespace": placed.namespace,
        "org_id": placed.org_id,
        "term": term,
        "ns_id": placed.ns_id,
        "shard": shard,
        "chunks": 0,
        "postings": 0,
        "crossings": [],
    }
    if read is not None:
        row["chunks"] = int(read["chunks"])
        row["postings"] = int(read["postings"])
        row["crossings"] = [(int(lv), int(b), int(n)) for lv, b, n in read["crossings"]]
    return row


async def _placed(c: ch.ContentShardClient, org_id: int, ns_id: int) -> Placed | None:
    """The namespace's `placement` row while it is `active` and still has its org."""
    row = (await content_placement.rows(c, org_id, [ns_id])).get(ns_id)
    return row if row is not None and row.state == "active" and row.org else None


async def _write(c: ch.ContentShardClient, shard: int, placed: Placed, terms: Sequence[int]) -> int:
    """Rewrite the rollup rows of `terms` of the namespace; the rows written."""
    read = await postings.term_rows(c, placed.org_id, [placed.ns_id], terms)
    by_term = {int(r["term"]): r for r in read}
    await store.write([_row(placed, shard, t, by_term.get(t)) for t in terms])
    return len(terms)


async def _namespace(
    c: ch.ContentShardClient,
    shard: int,
    hour: store.Hour,
    org_id: int,
    ns_id: int,
    refused: Collection[str],
    result: Result,
) -> bool:
    """Rewrite the namespace's rows of the terms changed in `hour`, its corpus row last;
    False when the hour must keep it for a later pass."""
    placed = await _placed(c, org_id, ns_id)
    if placed is None:
        return True
    if not org_registry.takes_work(placed.org, refused):
        result.held += 1
        return False
    after = CORPUS_TERM
    while True:
        pass_context.check_stop()
        terms = await store.changed_terms(c, hour, org_id, ns_id, after, PAGE)
        if not terms:
            break
        if await _placed(c, org_id, ns_id) is None:
            return True
        result.rows += await _write(c, shard, placed, terms)
        after = terms[-1]
        if len(terms) < PAGE:
            break
    if await _placed(c, org_id, ns_id) is None:
        return True
    result.rows += await _write(c, shard, placed, [CORPUS_TERM])
    result.namespaces += 1
    return True


async def _shard(shard: int, refused: Collection[str], result: Result) -> None:
    c = await content_directory.client(shard)
    for hour in await store.settled_hours(c, settings.knowledge_content_term_stats_settle_s):
        done = True
        for org_id, ns_id in await store.changed_namespaces(c, hour):
            done = await _namespace(c, shard, hour, org_id, ns_id, refused, result) and done
        if done:
            await store.drop_hour(c, hour)
            result.hours += 1


async def refresh(shards: Sequence[int] | None = None) -> Result:
    """One pass over `shards`, every registered content shard by default."""
    result = Result()
    refused = await org_registry.work_refused()
    if refused is None:
        return result
    if shards is None:
        shards = sorted((await content_directory.registry()).shards)
    failed = False
    for shard in shards:
        pass_context.check_stop()
        try:
            await _shard(shard, refused, result)
        except Exception as e:  # noqa: BLE001 — one unreachable shard must not stop the others
            failed = True
            pass_context.note_failure(e, f"content shard {shard}")
    if not (result.hours or result.held or failed):
        pass_context.mark_idle()
    return result
