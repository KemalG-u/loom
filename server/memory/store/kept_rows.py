"""The live memory rows of a shadow stored under some label sets, counted for the rows kept
in a person's own scope (`server.memory.app.kept_count`): the heads of `loom.memory`, or of
`loom.memory_current` under the Postgres memory authority. Each count reads one shadow on
the sort key's prefix and stops at its cap.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Final

from server.core import ch, pg

_COUNT_SQL: Final = """
SELECT count() AS n
FROM (
    SELECT 1
    FROM loom.memory FINAL
    WHERE org = {org:String} AND namespace = {shadow:String}
      AND label_set_id IN {sets:Array(UInt64)} AND tombstoned_at IS NULL
    LIMIT {cap:UInt32}
)
"""
# A head's label set id is the unsigned ClickHouse id, kept as a number in its jsonb.
_COUNT_PG: Final = """
SELECT count(*) AS n
FROM (
    SELECT 1
    FROM loom.memory_current
    WHERE org = $1 AND namespace = $2
      AND (row->>'label_set_id')::numeric = ANY($3::numeric[])
      AND row->>'tombstoned_at' IS NULL
    LIMIT $4
) AS live
"""


async def count_live(org: str, shadow: str, sets: Collection[int], *, cap: int) -> int:
    """How many live rows of `shadow` are stored under one of `sets`, at most `cap`. Raises
    what the read raises."""
    if not sets or cap <= 0:
        return 0
    ids = sorted(sets)
    if pg.enabled():
        row = await pg.fetchrow(_COUNT_PG, org, shadow, ids, cap)
        return int(row["n"]) if row else 0
    with ch.query_tag("memory.kept_count"):
        rows = await ch.get_client().query_all(
            _COUNT_SQL, {"org": org, "shadow": shadow, "sets": ids, "cap": cap}
        )
    return int(rows[0]["n"]) if rows else 0
