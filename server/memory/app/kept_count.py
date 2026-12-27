"""How many rows are kept in the caller's person's own scope: `context.pack`'s `kept`, which
a coding-agent plugin's session start asks for (`kept_count`).

A write drawn from items only some readers of its target may open is kept for its person:
stored in a shadow under a label set that holds the person's kept entry
(`label_scope.kept_entry`), whoever wrote it, a bot acting for the person included. The
count finds those label sets (`namespace_labels.kept_sets`), keeps the ones the request's
scope over their targets still admits, each item's list checked as a read checks it, in the
targets the caller reads, and counts each shadow's live rows under them, stopping at
`KEPT_COUNT_MAX`. A person no list admits any more counts none of its rows; a kept row its
person deleted is no longer live.

The count serves no row: none of what its scope lets in is noted as served, so the run's
record of the request's reads takes none of it, and the count names no item and no row. A
request read for an audience counts none, since a kept row is read by its person alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final
from urllib.parse import urlencode

from server.auth import authz, namespace_labels, reach
from server.core import label_scope, naming, per_item_scope, request_work
from server.knowledge.app.drafts import dashboard_origin
from server.memory.api.models_context import KeptCount
from server.memory.app import labels
from server.memory.store import kept_rows

# not a setting: the session-start line names at most this many, as "10,000+"
KEPT_COUNT_MAX: Final = 10_000


async def kept_count(org: str) -> KeptCount:
    """The caller's person's kept rows in `org` that the caller still reads, at most
    `KEPT_COUNT_MAX` (`capped` once it stopped there), with the dashboard page that lists
    them. 0 for a request that reads as no person or for an audience. Raises what a read
    raises."""
    person = labels.request_person()
    if not person or reach.narrowed():
        return KeptCount(link=_link(()))
    sets = await namespace_labels.kept_sets(org, person)
    if not sets:
        return KeptCount(link=_link(()))
    admitted: dict[str, frozenset[int]] = {}
    checked = frozenset((shadow, i) for shadow, ids in sets.items() for i in ids)
    with request_work.uncollected(), per_item_scope.checking_rows(checked):
        targets = {naming.target_of(shadow) for shadow in sets}
        readable = await authz.readable_among(org, targets, unverified="kept_count_unverified")
        if readable:
            scope = await label_scope.scope(org, readable)
            admitted = {s: ids.intersection(scope.shadows.get(s, ())) for s, ids in sets.items()}
    count, homes = 0, []
    for shadow, ids in sorted(admitted.items()):
        if not ids:
            continue
        n = await kept_rows.count_live(org, shadow, ids, cap=KEPT_COUNT_MAX - count)
        if n:
            homes.append(naming.target_of(shadow))
            count += n
        if count >= KEPT_COUNT_MAX:
            break
    return KeptCount(count=count, capped=count >= KEPT_COUNT_MAX, link=_link(homes))


def _link(homes: Sequence[str]) -> str:
    """The dashboard's Memories page, in the one namespace that holds every counted row
    when one does."""
    query = f"?{urlencode({'namespace': homes[0]})}" if len(homes) == 1 else ""
    return f"{dashboard_origin()}/memories{query}"
