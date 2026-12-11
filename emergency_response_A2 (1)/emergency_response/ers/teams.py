"""Assignment 2: constraint-based allocation of TEAMS of responders to pending incidents.

Change from Assignment 1 (ers/allocation.py):
  * A1: one variable per pending incident, value = ONE responder that has THE capability.
  * A2: one variable per pending incident, value = a TEAM (set of responders) whose capabilities
        together cover ALL required skills. Constraint: teams of different incidents are disjoint
        (one responder cannot be at two incidents). Leaving an incident unassigned (None) is still
        allowed, at a large penalty.

Team generation (domain construction, unary constraints):
  * only responders that can depart while ON DUTY are candidates (see ers/shifts.py);
  * only MINIMAL teams: no member can be removed while still covering the skills
    (sending a redundant extra unit only wastes capacity);
  * for each required skill only the `per_skill` earliest-arriving holders are combined, and the
    domain is cut to the `max_options` cheapest teams. This is a pruning heuristic, not exact: the
    optimal solution could need a 'slow' responder because the fast ones are needed elsewhere.

Team arrival = arrival of the LAST member, because work starts only when all skills are on scene.
The deadline counts as met if that last member arrives in time (deadline = latest arrival).

Objective (same idea as A1, priority weighted):
  w_p * (team_arrival - timestamp + LATE_PENALTY if late)  +  TRAVEL_WEIGHT * sum(member travel)
The small travel term breaks ties in favour of teams that tie up fewer driving minutes.

Search: the same depth-first branch & bound as A1 (MRV, cheapest-value-first, forward checking on
used responders, admissible bound = cost so far + cheapest live value of every open variable),
seeded with a greedy solution and stopped at `node_limit` nodes (then the best solution found is
returned; `optimal` is False).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

from .allocation import PRIORITY_WEIGHT, LATE_PENALTY, UNASSIGNED_PENALTY

TRAVEL_WEIGHT = 0.01


@dataclass(frozen=True)
class Member:
    responder_id: str
    origin: str
    start: float       # departure time
    arrival: float     # own expected arrival


@dataclass(frozen=True)
class Team:
    members: tuple     # tuple of Member, sorted by responder id

    @property
    def ids(self) -> frozenset:
        return frozenset(m.responder_id for m in self.members)

    @property
    def arrival(self) -> float:
        return max(m.arrival for m in self.members)

    @property
    def travel(self) -> float:
        return sum(m.arrival - m.start for m in self.members)


def team_cost(incident, team) -> float:
    w = PRIORITY_WEIGHT.get(incident.priority, 1)
    if team is None:
        return w * UNASSIGNED_PENALTY
    late = team.arrival > incident.deadline + 1e-9
    return w * (team.arrival - incident.timestamp + (LATE_PENALTY if late else 0.0)) \
        + TRAVEL_WEIGHT * team.travel


def minimal_covers(skills, holders):
    """All minimal sets of responders covering `skills`.
    holders: dict responder_id -> frozenset of the required skills it has."""
    skills = frozenset(skills)
    ids = sorted(holders)
    out = []
    for size in range(1, len(skills) + 1):
        for combo in itertools.combinations(ids, size):
            covered = frozenset().union(*(holders[c] for c in combo))
            if not skills <= covered:
                continue
            # minimal: dropping any member breaks coverage
            if all(not skills <= frozenset().union(*(holders[c] for c in combo if c != d))
                   for d in combo):
                out.append(combo)
    return out


def build_domain(incident, candidates, travel_time, per_skill=4, max_options=10):
    """candidates: list of (responder, origin node, departure time).
    Returns the sorted list of Team options (cheapest first)."""
    skills = incident.skills
    reach = {}
    for r, origin, start in candidates:
        have = skills & r.capabilities
        if not have:
            continue
        tt = travel_time(origin, incident.location)
        if tt == float("inf"):
            continue
        reach[r.id] = (have, Member(r.id, origin, start, start + tt))
    # keep the earliest `per_skill` holders of every skill
    keep = set()
    for s in skills:
        holders = sorted((m.arrival, rid) for rid, (have, m) in reach.items() if s in have)
        keep.update(rid for _, rid in holders[:per_skill])
    holders = {rid: reach[rid][0] for rid in keep}
    teams = [Team(tuple(sorted((reach[c][1] for c in combo), key=lambda m: m.responder_id)))
             for combo in minimal_covers(skills, holders)]
    teams.sort(key=lambda t: team_cost(incident, t))
    return teams[:max_options]


def _greedy(incidents, doms):
    used, sol = frozenset(), {}
    for inc in sorted(incidents, key=lambda i: (-PRIORITY_WEIGHT.get(i.priority, 1), i.deadline)):
        best = next(((c, ids, t) for c, ids, t in doms[inc.id] if not (ids & used)), None)
        sol[inc.id] = best[2] if best else None
        if best:
            used |= best[1]
    return sol


def solve(incidents, domains, node_limit: int = 2000):
    """Returns (solution incident_id -> Team|None, info)."""
    by_id = {i.id: i for i in incidents}
    # precompute (cost, member ids, team) once per value: the search touches them millions of times
    doms = {iid: sorted(((team_cost(by_id[iid], t), t.ids, t) for t in opts), key=lambda x: x[0])
            for iid, opts in domains.items()}
    none_cost = {iid: team_cost(by_id[iid], None) for iid in doms}
    greedy = _greedy(incidents, doms)
    best = {"cost": sum(team_cost(by_id[i], t) for i, t in greedy.items()), "sol": greedy}
    info = {"nodes": 0, "optimal": True, "greedy_cost": best["cost"]}

    def cheapest_live(iid, used):
        for c, ids, _ in doms[iid]:              # sorted: the first live value is the cheapest
            if not (ids & used):
                return min(c, none_cost[iid])
        return none_cost[iid]

    def backtrack(assigned, used, cost, remaining):
        info["nodes"] += 1
        if info["nodes"] > node_limit:
            info["optimal"] = False
            return
        if not remaining:
            if cost < best["cost"] - 1e-9:
                best["cost"], best["sol"] = cost, dict(assigned)
            return
        if cost + sum(cheapest_live(i, used) for i in remaining) >= best["cost"] - 1e-9:
            return
        live = {i: [v for v in doms[i] if not (v[1] & used)] for i in remaining}
        var = min(remaining, key=lambda i: (len(live[i]), -PRIORITY_WEIGHT.get(by_id[i].priority, 1)))
        rest = [i for i in remaining if i != var]
        for c, ids, t in live[var] + [(none_cost[var], frozenset(), None)]:
            assigned[var] = t
            backtrack(assigned, used | ids, cost + c, rest)
            del assigned[var]
            if info["nodes"] > node_limit:
                break

    backtrack({}, frozenset(), 0.0, [i.id for i in incidents])
    info["cost"] = best["cost"]
    return best["sol"], info
