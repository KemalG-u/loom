"""The live memory rows of some shadows stored under some of their label sets, counted for
the rows kept in a person's own scope (`server.memory.app.kept_count`): the heads of
`loom.memory`, or of `loom.memory_current` under the Postgres memory authority. One
statement reads every shadow on the sort key's prefix and stops at its cap, cut in more
only where the label sets pass what one parameter carries.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Final

from server.core import ch, pg
from server.core.ch_params import chunks

_COUNT_SQL: Final = """
SELECT namespace, count() AS n
FROM (
    SELECT namespace
    FROM loom.memory FINAL
    WHERE org = {org:String} AND namespace IN {shadows:Array(String)}
      AND (namespace, label_set_id) IN {sets:Array(Tuple(String, UInt64))}
      AND tombstoned_at IS NULL
    LIMIT {cap:UInt32}
)
GROUP BY namespace
"""
# A head's label set id is the unsigned ClickHouse id, kept as a number in its jsonb.
_COUNT_PG: Final = """
SELECT namespace, count(*) AS n
FROM (
    SELECT namespace
    FROM loom.memory_current
    WHERE org = $1 AND namespace = ANY($2::text[])
      AND (namespace, (row->>'label_set_id')::numeric)
          IN (SELECT * FROM unnest($2::text[], $3::numeric[]))
      AND row->>'tombstoned_at' IS NULL
    LIMIT $4
) AS live
GROUP BY namespace
"""


async def count_live(org: str, sets: Mapping[str, Collection[int]], *, cap: int) -> dict[str, int]:
    """How many live rows each shadow of `sets` holds under one of its label sets, at most
    `cap` in all; a shadow with none is left out. Raises what the read raises."""
    pairs = sorted((shadow, i) for shadow, ids in sets.items() for i in ids)
    if not pairs or cap <= 0:
        return {}
    if pg.enabled():
        names, ids = zip(*pairs, strict=True)
        rows = await pg.fetch_rows(_COUNT_PG, org, list(names), list(ids), cap)
        return {str(r["namespace"]): int(r["n"]) for r in rows}
    counted: dict[str, int] = {}
    left = cap
    # One statement unless the pairs pass what one parameter carries.
    for part in chunks(pairs):
        params = {"org": org, "shadows": sorted({s for s, _ in part}), "sets": part, "cap": left}
        with ch.query_tag("memory.kept_count"):
            rows = await ch.get_client().query_all(_COUNT_SQL, params)
        for r in rows:
            shadow, n = str(r["namespace"]), int(r["n"])
            counted[shadow] = counted.get(shadow, 0) + n
            left -= n
        if left <= 0:
            break
    return counted
