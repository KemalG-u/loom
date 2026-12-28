"""The statements of the term statistics rollup
(docs/architecture/content-shards.md#term-statistics): on each content shard, the terms
`term_changes` holds by hour and the drop of an hour read; on the cell's ClickHouse, the
rows of `loom.content_term_stats`, which the refresh writes and the lexical leg's planner
reads.

A shard's statements go through its `ch.ContentShardClient`; the cell's through the cell's
client."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from clickhouse_connect.driver.external import ExternalData

from server.core import ch, governance_journal

TABLE = "loom.content_term_stats"

# -- the shard's changes ------------------------------------------------------------------

# Each hour of `term_changes` that ended at least `settle` seconds ago by the shard's clock,
# the one a row's hour is set by, with its partition, oldest first.
_HOURS = """
SELECT _partition_id AS partition, min(hour) AS start
FROM term_changes
WHERE hour < toStartOfHour(now() - toIntervalSecond({settle:UInt32}))
GROUP BY partition
ORDER BY start
"""
_NAMESPACES = """
SELECT DISTINCT org_id, ns_id FROM term_changes
WHERE _partition_id = {partition:String}
ORDER BY org_id, ns_id
"""
_TERMS = """
SELECT DISTINCT term FROM term_changes
WHERE _partition_id = {partition:String} AND org_id = {org_id:UInt64} AND ns_id = {ns_id:UInt64}
  AND term > {after:UInt64}
ORDER BY term
LIMIT {page:UInt32}
"""
_DROP = "ALTER TABLE term_changes DROP PARTITION ID {partition:String}"


@dataclass(frozen=True)
class Hour:
    """An hour of `term_changes`: its partition and its start."""

    partition: str
    hour: datetime


async def settled_hours(c: ch.ContentShardClient, settle_s: float) -> list[Hour]:
    """The hours of the shard's changes that ended at least `settle_s` seconds ago,
    oldest first."""
    rows = await c.query_all(_HOURS, {"settle": round(settle_s)})
    return [Hour(str(r["partition"]), r["start"]) for r in rows]


async def changed_namespaces(c: ch.ContentShardClient, hour: Hour) -> list[tuple[int, int]]:
    """The (org_id, ns_id) of each namespace with a change in `hour`."""
    rows = await c.query_all(_NAMESPACES, {"partition": hour.partition})
    return [(int(r["org_id"]), int(r["ns_id"])) for r in rows]


async def changed_terms(
    c: ch.ContentShardClient, hour: Hour, org_id: int, ns_id: int, after: int, page: int
) -> list[int]:
    """The namespace's terms changed in `hour` after term `after`, at most `page` of them,
    in order."""
    rows = await c.query_all(
        _TERMS,
        {
            "partition": hour.partition,
            "org_id": org_id,
            "ns_id": ns_id,
            "after": after,
            "page": page,
        },
    )
    return [int(r["term"]) for r in rows]


async def drop_hour(c: ch.ContentShardClient, hour: Hour) -> None:
    """Drop `hour`'s changes once the cell holds their counts: a queue's done rows."""
    with governance_journal.not_journalled("store.settled"):
        await c.execute(_DROP, {"partition": hour.partition})


# -- the cell's rollup --------------------------------------------------------------------


async def write(rows: Sequence[Mapping[str, Any]], *, client: ch.CHClient | None = None) -> None:
    """Rows of `loom.content_term_stats`, which replace the rows of their keys."""
    await (client or ch.get_client()).insert(TABLE, [dict(r) for r in rows])


# A scope's rows of its query terms: the scope's slices travel as an external table, since a
# whole org can hold more than a parameter carries.
_SCOPE = f"""
SELECT ns_id, shard, term, chunks, postings, crossings,
    toUnixTimestamp64Milli(refreshed) AS refreshed_ms
FROM {TABLE} FINAL
WHERE org_id = {{org_id:UInt64}} AND term IN {{terms:Array(UInt64)}}
  AND (ns_id, shard) IN (SELECT ns_id, shard FROM slices)
LIMIT {{limit:UInt64}}
"""


async def scope_rows(
    org_id: int,
    slices: Sequence[tuple[int, int]],
    terms: Sequence[int],
    *,
    client: ch.CHClient | None = None,
) -> list[dict[str, Any]]:
    """The rows of `terms` in each (ns_id, shard) slice of `slices` of org `org_id`: one
    statement, read in key order."""
    data = "".join(f"{ns}\t{shard}\n" for ns, shard in slices).encode()
    return await (client or ch.get_client()).query_all(
        _SCOPE,
        {"org_id": org_id, "terms": list(terms), "limit": len(slices) * len(terms)},
        external_data=ExternalData(
            file_name="slices",
            data=data,
            fmt="TabSeparated",
            structure=["ns_id UInt64", "shard UInt64"],
        ),
    )
