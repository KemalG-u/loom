"""How many rows are kept in the caller's person's own scope: `context.pack`'s `kept`, which
a coding-agent plugin's session start asks for (`kept_count`).

A write drawn from items only some readers of its target may open is kept for its person:
stored in a shadow under a label set that holds the person's kept entry
(`label_scope.kept_entry`), whoever wrote it, a bot acting for the person included. The
count finds those label sets (`namespace_labels.kept_sets`), keeps the ones in the targets
the caller reads that the request's scope over those targets still admits, each item's list
checked as a read checks it, and counts the shadows' served rows under them in one
statement, less those the scope's removal entries leave out, stopping at `KEPT_COUNT_MAX`. A
person no list admits any more counts none of its rows; a kept row its person deleted, or
one a later version superseded, is not served. The scope loads and checks the sets' items in
a memo of its own (`namespace_labels.items_memo_apart`), so the count neither spends the
item rows the request's other reads load nor depends on how many they loaded first.

A count short of what the person reads is never answered. Where a target's grant, or a check
the scope needed, could not be verified, the scope could not read its shadows' label sets
whole (`shadows_unread`, `capped`), or a kept set's items were not all checked
(`items_unchecked`: past the item rows one request loads, or unread), the count raises
`LabelStateUnavailable` and the pack answers no `kept`. Past a bound on the person's sets it
raises `LabelSetsPastBound`, as it will again until fewer sets hold the person's entry: more
of them than one read loads (`namespace_labels.SETS_READ_MAX`), or more in the shadow of a
target the caller reads than one item check takes (`label_scope.SHADOW_IDS_BOUND_MAX`).

The count serves no row: none of what its scope lets in is noted as served, so the run's
record of the request's reads takes none of it, its item checks mark no mirrored read and
leave the request's own per-item count as it was (`per_item_scope.checking_rows`), a check
it could not verify is heard by the count alone (`fail_closed.noting_unverified`), so the
request's answer stays verified, and the count names no item and no row. A request read for
an audience counts none, since a kept row is read by its person alone.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Final
from urllib.parse import urlencode

from server.auth import authz, fail_closed, namespace_labels, reach
from server.core import label_scope, naming, per_item_scope, request_work
from server.core.background import bounded_gather
from server.knowledge.app import item_check
from server.knowledge.app.drafts import dashboard_origin
from server.memory.api.models_context import KeptCount
from server.memory.app import labels
from server.memory.store import reads

# not a setting: the session-start line names at most this many, as "10,000+"
KEPT_COUNT_MAX: Final = 10_000

_SHORT = "The rows kept in the person's own scope could not all be counted."
_PAST = "A namespace holds more label sets of the person's kept rows than one count checks."


async def kept_count(org: str) -> KeptCount:
    """The caller's person's kept rows in `org` that the caller still reads, at most
    `KEPT_COUNT_MAX` (`capped` once it stopped there), with the dashboard page that lists
    them. 0 for a request that reads as no person or for an audience. Raises
    `LabelStateUnavailable` where the count would be short (`LabelSetsPastBound` past a
    bound on the person's sets), and what a read raises."""
    person = labels.request_person()
    if not person or reach.narrowed():
        return KeptCount(link=_link(()))
    found = await namespace_labels.kept_sets(org, person)
    targets = sorted({naming.target_of(shadow) for shadow in found})
    reached = await bounded_gather(
        item_check.REACH_CHECKS_AT_ONCE, (authz.row_reach(org, t) for t in targets)
    )
    if None in reached:
        raise namespace_labels.LabelStateUnavailable(_SHORT)
    readable = {t for t, ok in zip(targets, reached, strict=True) if ok}
    sets = {s: ids for s, ids in found.items() if naming.target_of(s) in readable}
    if not sets:
        return KeptCount(link=_link(()))
    if any(len(ids) > label_scope.SHADOW_IDS_BOUND_MAX for ids in sets.values()):
        raise namespace_labels.LabelSetsPastBound(_PAST)
    checked = frozenset((shadow, i) for shadow, ids in sets.items() for i in ids)
    with (
        request_work.uncollected(),
        per_item_scope.checking_rows(checked, serves=False),
        namespace_labels.items_memo_apart(),
    ):
        scope, unverified = await fail_closed.noting_unverified(
            label_scope.scope(org, sorted(readable)), apart=True
        )
    if (
        unverified
        or scope.shadows_unread
        or scope.items_unchecked
        or not scope.capped.isdisjoint(sets)
    ):
        raise namespace_labels.LabelStateUnavailable(_SHORT)
    admitted = {s: ids.intersection(scope.shadows.get(s, ())) for s, ids in sets.items()}
    counted = await reads.set_row_counts(org, admitted, label=scope, cap=KEPT_COUNT_MAX)
    count = sum(counted.values())
    capped = count >= KEPT_COUNT_MAX
    if capped:  # the count may have stopped before a shadow that holds an admitted set
        homes = {naming.target_of(s) for s, ids in admitted.items() if ids}
    else:
        homes = {naming.target_of(s) for s in counted}
    return KeptCount(count=count, capped=capped, link=_link(homes))


def _link(homes: Collection[str]) -> str:
    """The dashboard's Memories page, in the namespace when `homes`, the namespaces that may
    hold a counted row, name one. The page has no filter for kept rows, so the link narrows
    the list no further than that namespace."""
    query = f"?{urlencode({'namespace': next(iter(homes))})}" if len(homes) == 1 else ""
    return f"{dashboard_origin()}/memories{query}"
