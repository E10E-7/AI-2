"""Constraint-based allocation of responders to the incidents that are currently pending.

Formulated as a (weighted) constraint optimisation problem:

  Variables   : one per pending incident
  Domain      : {Option(responder, start, arrival, path)} for every responder that
                - has the required capability                  (unary constraint, enforced when building domains)
                - can reach the incident via a usable route    (unary constraint)
                plus the value None (= leave unassigned for now)
  Constraint  : a responder is given to at most one incident in this round  (all-different on responders)
  Objective   : minimise Σ cost(incident, option), with
                  cost = w_p * (arrival - timestamp)                   if deadline met
                  cost = w_p * (arrival - timestamp + LATE_PENALTY)     if arrival > deadline
                  cost = w_p * UNASSIGNED_PENALTY                      if None
                w_p = priority weight. The penalties are so large that the solver effectively
                (1) maximises the priority-weighted number of incidents served,
                (2) then the priority-weighted number of deadlines met,
                (3) then minimises priority-weighted response time.
                So deadlines behave as a 'soft-hard' constraint: we never drop an incident just
                because it will be late (a late ambulance beats no ambulance).

Search: depth-first branch & bound
  * variable ordering: MRV (fewest remaining live values), ties -> highest priority first
  * value ordering   : cheapest first
  * forward checking : a used responder is removed from the other variables' live domains
  * bound            : cost so far + Σ over unassigned variables of their cheapest live value
                       (a relaxation that ignores all-different, hence a valid lower bound)
  A greedy solution seeds the incumbent, so a node limit can never leave us without an answer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

PRIORITY_WEIGHT = {"Critical": 8, "High": 4, "Medium": 2, "Low": 1}
LATE_PENALTY = 1e4
UNASSIGNED_PENALTY = 1e6


@dataclass(frozen=True)
class Option:
    responder_id: str
    start: float      # departure time (s)
    arrival: float    # expected arrival time (s)
    path: tuple


def option_cost(incident, option) -> float:
    w = PRIORITY_WEIGHT.get(incident.priority, 1)
    if option is None:
        return w * UNASSIGNED_PENALTY
    response = option.arrival - incident.timestamp
    late = option.arrival > incident.deadline + 1e-9
    return w * (response + (LATE_PENALTY if late else 0.0))


def _greedy(incidents, domains):
    used, sol = set(), {}
    for inc in sorted(incidents, key=lambda i: (-PRIORITY_WEIGHT.get(i.priority, 1), i.deadline)):
        live = [o for o in domains[inc.id] if o.responder_id not in used]
        best = min(live, key=lambda o: option_cost(inc, o), default=None)
        sol[inc.id] = best
        if best:
            used.add(best.responder_id)
    return sol


def solve(incidents, domains, node_limit: int = 200_000):
    """Returns (solution dict incident_id -> Option|None, info dict)."""
    by_id = {i.id: i for i in incidents}
    # pre-sort every domain by cost once (value ordering)
    doms = {iid: sorted(opts, key=lambda o: option_cost(by_id[iid], o)) for iid, opts in domains.items()}

    greedy = _greedy(incidents, doms)
    best = {"cost": sum(option_cost(by_id[i], o) for i, o in greedy.items()), "sol": greedy}
    info = {"nodes": 0, "optimal": True, "greedy_cost": best["cost"]}

    def cheapest_live(iid, used):
        for o in doms[iid]:                          # sorted, so the first live one is cheapest
            if o.responder_id not in used:
                return option_cost(by_id[iid], o)
        return option_cost(by_id[iid], None)

    def backtrack(assigned, used, cost, remaining):
        info["nodes"] += 1
        if info["nodes"] > node_limit:
            info["optimal"] = False
            return
        if not remaining:
            if cost < best["cost"] - 1e-9:
                best["cost"], best["sol"] = cost, dict(assigned)
            return
        bound = cost + sum(cheapest_live(i, used) for i in remaining)
        if bound >= best["cost"] - 1e-9:
            return                                    # prune: cannot beat incumbent
        # MRV: variable with the fewest live values; tie-break on priority
        var = min(remaining, key=lambda i: (sum(o.responder_id not in used for o in doms[i]),
                                            -PRIORITY_WEIGHT.get(by_id[i].priority, 1)))
        rest = [i for i in remaining if i != var]
        for o in [o for o in doms[var] if o.responder_id not in used] + [None]:
            assigned[var] = o
            new_used = used | {o.responder_id} if o else used
            backtrack(assigned, new_used, cost + option_cost(by_id[var], o), rest)
            del assigned[var]

    backtrack({}, frozenset(), 0.0, [i.id for i in incidents])
    info["cost"] = best["cost"]
    return best["sol"], info
