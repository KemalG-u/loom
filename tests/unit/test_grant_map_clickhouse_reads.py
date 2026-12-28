"""A grant-map miss under ClickHouse-only: a subject of one spelling, or the public
principal, sends its grants read alone, under its own name; a person's spellings are read
first and passed to the grants read. The SQL itself runs in
tests/integration/test_grant_cache_spellings.py."""

from __future__ import annotations

import pytest

from server.core import ch_params, grant_cache, pg
from server.core.errors import BackendUnavailableError
from server.core.principals import EVERYONE, PUBLIC
from tests.unit._registry_seams import Seams, install

# The grant map's own read, not the suite's empty one.
pytestmark = pytest.mark.claim_cap

ORG = "acme"
# The grants read (`grant_cache._GRANTS`), which `_read` sends with its spellings bound in.
_GRANTS_READ = "groupArray((namespace, rank, classes))"


@pytest.fixture
def seams(monkeypatch: pytest.MonkeyPatch) -> Seams:
    monkeypatch.setattr(pg, "enabled", lambda: False)
    return install(monkeypatch)


@pytest.mark.parametrize(
    "subject", ["sa:ci@corp.example-0a1b2c", "agent:triage", "group:ops", EVERYONE, PUBLIC]
)
async def test_a_subject_of_one_spelling_reads_its_grants_alone(seams: Seams, subject: str) -> None:
    seams.answers = {_GRANTS_READ: [{"grants": [("team", 2, ["pii"])], "expires_at": None}]}
    found = await grant_cache._read(ORG, subject)
    assert found == grant_cache.GrantMap(
        ranks={"team": 2},
        spellings=frozenset({subject}),
        held=(subject,),
        classes={"team": frozenset({"pii"})},
    )
    (sql,) = seams.ch
    assert _GRANTS_READ in sql and "loom.namespaces" not in sql
    assert seams.params == [
        {"org": ORG, "sub": subject, "public": PUBLIC, "held": [subject], "capping": []}
    ]
    assert seams.sequential == [True]


async def test_a_persons_spellings_are_read_before_their_grants(seams: Seams) -> None:
    held = ["alice", "alice", "alice@example.com"]
    seams.answers = {
        grant_cache._SPELLINGS: [{"held": held, "capping": ["old@example.com"]}],
        _GRANTS_READ: [{"grants": [("team", 2, []), ("gone", 0, [])], "expires_at": None}],
    }
    found = await grant_cache._read(ORG, "alice")
    assert found == grant_cache.GrantMap(
        ranks={"team": 2, "gone": 0},
        spellings=frozenset({"alice", "alice@example.com", "old@example.com"}),
        held=tuple(held),
    )
    spellings, grants = seams.ch
    assert spellings == grant_cache._SPELLINGS and _GRANTS_READ in grants
    # The aliases one read takes: 8 persons, 50 aliases each.
    assert seams.params == [
        {"org": ORG, "sub": "alice", "aliases": 8 * 50},
        {
            "org": ORG,
            "sub": "alice",
            "public": PUBLIC,
            "held": held,
            "capping": ["old@example.com"],
        },
    ]
    assert seams.sequential == [True, True]


async def test_a_spellings_read_that_answers_no_row_refuses(seams: Seams) -> None:
    """The spellings statement always answers one row: none refuses, as a failed read
    does, and reads no grants under the subject alone."""
    with pytest.raises(BackendUnavailableError):
        await grant_cache._read(ORG, "alice")
    assert seams.ch == [grant_cache._SPELLINGS]


@pytest.mark.parametrize("subject", ["sa:ci@corp.example-0a1b2c", "alice"])
async def test_a_grants_read_that_answers_no_row_refuses(seams: Seams, subject: str) -> None:
    """The grants statement always answers one row too: none refuses rather than read as
    a subject with no grant, which would leave its claims uncapped."""
    seams.answers = {grant_cache._SPELLINGS: [{"held": [subject], "capping": []}]}
    with pytest.raises(BackendUnavailableError):
        await grant_cache._read(ORG, subject)
    assert _GRANTS_READ in seams.ch[-1]


@pytest.mark.parametrize(("ties", "terms"), [("held", 2), ("capping", 1)])
async def test_spellings_past_one_parameter_are_bound_in_several(
    seams: Seams, ties: str, terms: int
) -> None:
    """The ties are read uncut: a person tied to more spellings than one form field
    carries, held or capping, has every one of them bound in the grants read. A held
    spelling is bound where the read picks its rows and where it sets the rank, a capping
    one only where it picks them."""
    tied = {"held": ["lee"], "capping": []}
    tied[ties] += [f"lee+{i}@example.com" for i in range(4000)]
    seams.answers = {
        grant_cache._SPELLINGS: [tied],
        _GRANTS_READ: [{"grants": [("team", 2, [])], "expires_at": None}],
    }
    found = await grant_cache._read(ORG, "lee")
    assert found.ranks == {"team": 2} and found.held == tuple(tied["held"])
    assert found.spellings == frozenset(tied["held"] + tied["capping"])
    _, grants = seams.ch
    _, params = seams.params
    first, second = params[ties], params[f"{ties}_1"]
    assert first + second == tied[ties] and ch_params.fits(first) and ch_params.fits(second)
    names = (ties, f"{ties}_1")
    in_either = " OR ".join(f"lower(subject) IN {{{n}:Array(String)}}" for n in names)
    assert grants.count(f"({in_either})") == terms
