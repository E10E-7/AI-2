"""Turns probabilistic beliefs about every directed road into a travel-time cost for search.

For each road (u, v):
    p_status  = P(Open/Congested/Blocked | evidence)        (Bayesian network, bayes.py)
    p_traffic = P(Low/Medium/High at time 0 | history)     (HMM, hmm.py)

Edge cost used by A* (seconds):
    if P(Blocked) > block_threshold:  road is not used (cost = inf)
    else: base_time * E[status multiplier | passable] * E[traffic multiplier] * (1 + risk_weight * P(Blocked))

Design choices (all configurable, all to be defended):
  * STATUS_MULT follows the assignment (Open 1.0, Congested 1.5, Blocked impassable).
  * TRAFFIC_MULT is OUR assumption (the README says none is prescribed): Low 1.0, Medium 1.2, High 1.5.
    Status and traffic are treated as independent factors and multiplied -> possible double counting
    (a 'Congested' storm road with 'High' traffic costs 2.25x). Discussed as a limitation.
  * The risk term penalises roads that might be blocked even if we keep them. Without it the planner
    would happily route over a road with P(Blocked)=0.49 at almost no extra cost.
  * All multipliers are >= 1, so cost >= distance / max_speed. A* relies on this for admissibility.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from .bayes import RoadStatusModel, road_weather
from .hmm import TrafficHMM

STATUS_MULT = {"Open": 1.0, "Congested": 1.5}           # Blocked = impassable
DEFAULT_TRAFFIC_MULT = {"Low": 1.0, "Medium": 1.2, "High": 1.5}


@dataclass
class EdgeBelief:
    road: object
    p_status: dict
    p_traffic: dict
    weather: str | None
    n_reports: int
    n_traffic_obs: int

    @property
    def p_blocked(self) -> float:
        return self.p_status["Blocked"]

    @property
    def status_mult(self) -> float:
        """E[status multiplier | road is passable]."""
        po, pc = self.p_status["Open"], self.p_status["Congested"]
        return (po * STATUS_MULT["Open"] + pc * STATUS_MULT["Congested"]) / (po + pc)


class RoadConditionModel:
    def __init__(self, scenario, block_threshold: float = 0.5, risk_weight: float = 1.0,
                 traffic_mult: dict | None = None, predict_steps: int = 1):
        self.graph = scenario.graph
        self.block_threshold = block_threshold
        self.risk_weight = risk_weight
        self.traffic_mult = traffic_mult or DEFAULT_TRAFFIC_MULT
        if min(self.traffic_mult.values()) < 1 or risk_weight < 0:
            raise ValueError("multipliers must be >= 1 and risk_weight >= 0 (A* admissibility)")

        self.bayes = RoadStatusModel(scenario.road_cpts)
        self.hmm = TrafficHMM(scenario.traffic_cpts)
        stationary = self.hmm.stationary()

        reports_by_edge = defaultdict(list)
        for r in scenario.reports:
            reports_by_edge[(r.frm, r.to)].append(r)
        unknown = set(reports_by_edge) - set(self.graph.roads)
        unknown |= set(scenario.traffic_obs) - set(self.graph.roads)
        self.warnings = [f"evidence for non-existent road {u}->{v} ignored" for u, v in sorted(unknown)]

        self.beliefs = {}
        for edge, road in self.graph.roads.items():
            reps = reports_by_edge.get(edge, [])
            weather = road_weather(reps)
            p_status = self.bayes.posterior([(r.source, r.status) for r in reps], weather)
            obs = scenario.traffic_obs.get(edge, [])
            p_traffic = self.hmm.predict(self.hmm.filter(obs), predict_steps) if obs else stationary
            self.beliefs[edge] = EdgeBelief(road, p_status, p_traffic, weather, len(reps), len(obs))

    def traffic_multiplier(self, edge) -> float:
        b = self.beliefs[edge]
        return sum(b.p_traffic[s] * self.traffic_mult[s] for s in b.p_traffic)

    def usable(self, u: str, v: str) -> bool:
        return self.beliefs[(u, v)].p_blocked <= self.block_threshold

    def cost(self, u: str, v: str) -> float:
        """Expected travel time (s) of directed road u->v, inf if considered blocked."""
        b = self.beliefs[(u, v)]
        if b.p_blocked > self.block_threshold:
            return math.inf
        return (b.road.base_time * b.status_mult * self.traffic_multiplier((u, v))
                * (1 + self.risk_weight * b.p_blocked))

    def expected_time(self, u: str, v: str) -> float:
        """Expected time WITHOUT the risk penalty (used for reported arrival times)."""
        b = self.beliefs[(u, v)]
        return b.road.base_time * b.status_mult * self.traffic_multiplier((u, v))

    def sample_time(self, u: str, v: str, rng) -> float:
        """Draw a 'true' travel time from the beliefs (Monte Carlo evaluation)."""
        b = self.beliefs[(u, v)]
        status = rng.choices(list(b.p_status), weights=list(b.p_status.values()))[0]
        if status == "Blocked":
            return math.inf
        traffic = rng.choices(list(b.p_traffic), weights=list(b.p_traffic.values()))[0]
        return b.road.base_time * STATUS_MULT[status] * self.traffic_mult[traffic]

    def describe(self) -> str:
        lines = ["Road beliefs (directed). Only roads with evidence are listed in detail.",
                 f"block_threshold={self.block_threshold}, risk_weight={self.risk_weight}, "
                 f"traffic_mult={self.traffic_mult}", ""]
        fmt = lambda d: " ".join(f"{k[0]}={v:.3f}" for k, v in d.items())
        for edge, b in sorted(self.beliefs.items()):
            if not (b.n_reports or b.n_traffic_obs):
                continue
            state = "EXCLUDED" if not self.usable(*edge) else f"cost={self.cost(*edge):7.1f}s"
            lines.append(f"{edge[0]:>3}->{edge[1]:<3} base={b.road.base_time:7.1f}s  "
                         f"status[{fmt(b.p_status)}] (weather={b.weather}, {b.n_reports} reports)  "
                         f"traffic[{fmt(b.p_traffic)}] ({b.n_traffic_obs} obs)  {state}")
        any_edge = next((e for e, b in self.beliefs.items() if not (b.n_reports or b.n_traffic_obs)), None)
        if any_edge:
            b = self.beliefs[any_edge]
            lines += ["", f"Roads without evidence use prior status [{fmt(b.p_status)}] "
                          f"and stationary traffic [{fmt(b.p_traffic)}]."]
        lines += [""] + self.warnings
        return "\n".join(lines)
