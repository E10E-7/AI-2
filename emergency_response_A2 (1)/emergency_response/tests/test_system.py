"""Tests for every component. Run with:  python -m pytest -v"""
import copy
import itertools
import json
import math
import random
from pathlib import Path

import pytest

from ers.allocation import Option, option_cost, solve, _greedy
from ers.bayes import RoadStatusModel
from ers.data import Incident, load_scenario
from ers.dispatcher import Dispatcher
from ers.hmm import TrafficHMM
from ers.roads import RoadConditionModel
from ers.search import Router, astar, dijkstra
from ers.validate import validate_plan

SCENARIO = Path(__file__).resolve().parent.parent / "scenarios" / "scenario3"


@pytest.fixture(scope="module")
def sc():
    return load_scenario(SCENARIO)


@pytest.fixture(scope="module")
def model(sc):
    return RoadConditionModel(sc)


# ---------------------------------------------------------------- data
def test_loading(sc):
    assert len(sc.incidents) == 20 and len(sc.responders) == 10
    assert all(len(seq) == 10 for seq in sc.traffic_obs.values())       # blank lines skipped
    assert all(i.deadline >= i.timestamp for i in sc.incidents)


# ---------------------------------------------------------------- Bayes
def test_bayes_hand_calculation(sc):
    """N5->N16, weather Rain, reports Citizen=Blocked, Police=Blocked, Sensor=Congested.
    Open:      0.60 * 0.10 * 0.02 * 0.10 = 0.00012
    Congested: 0.30 * 0.20 * 0.08 * 0.80 = 0.00384
    Blocked:   0.10 * 0.70 * 0.90 * 0.07 = 0.00441"""
    m = RoadStatusModel(sc.road_cpts)
    post = m.posterior([("Citizen", "Blocked"), ("Police", "Blocked"), ("Sensor", "Congested")], "Rain")
    z = 0.00012 + 0.00384 + 0.00441
    assert post["Open"] == pytest.approx(0.00012 / z)
    assert post["Blocked"] == pytest.approx(0.00441 / z)     # ~0.532


def test_bayes_prior_marginalises_weather(sc):
    m = RoadStatusModel(sc.road_cpts)
    p = m.posterior([], None)
    assert p["Blocked"] == pytest.approx(0.5 * 0.01 + 0.3 * 0.10 + 0.2 * 0.50)
    assert sum(p.values()) == pytest.approx(1.0)


def test_bayes_police_more_reliable_than_citizen(sc):
    m = RoadStatusModel(sc.road_cpts)
    by_police = m.posterior([("Police", "Blocked")], "Clear")["Blocked"]
    by_citizen = m.posterior([("Citizen", "Blocked")], "Clear")["Blocked"]
    assert by_police > by_citizen


def test_bayes_report_order_irrelevant(sc):
    m = RoadStatusModel(sc.road_cpts)
    reps = [("Citizen", "Open"), ("Police", "Congested"), ("Sensor", "Blocked")]
    assert m.posterior(reps, "Storm") == pytest.approx(m.posterior(reps[::-1], "Storm"))


# ---------------------------------------------------------------- HMM
def _brute_force_likelihood(hmm, obs):
    total = 0.0
    for states in itertools.product(hmm.states, repeat=len(obs)):
        p = hmm.pi[states[0]] * hmm.B[states[0]][obs[0]]
        for t in range(1, len(obs)):
            p *= hmm.A[states[t - 1]][states[t]] * hmm.B[states[t]][obs[t]]
        total += p
    return total


def test_hmm_forward_matches_enumeration(sc):
    hmm = TrafficHMM(sc.traffic_cpts)
    obs = ["Low", "Medium", "High", "High", "Medium"]
    _, loglik = hmm.forward(obs)
    assert math.exp(loglik) == pytest.approx(_brute_force_likelihood(hmm, obs))


def test_hmm_filter_matches_enumeration(sc):
    hmm = TrafficHMM(sc.traffic_cpts)
    obs = ["Low", "High", "High", "Medium"]
    joint = {s: 0.0 for s in hmm.states}
    for states in itertools.product(hmm.states, repeat=len(obs)):
        p = hmm.pi[states[0]] * hmm.B[states[0]][obs[0]]
        for t in range(1, len(obs)):
            p *= hmm.A[states[t - 1]][states[t]] * hmm.B[states[t]][obs[t]]
        joint[states[-1]] += p
    z = sum(joint.values())
    filt = hmm.filter(obs)
    for s in hmm.states:
        assert filt[s] == pytest.approx(joint[s] / z)


def test_hmm_viterbi_matches_enumeration(sc):
    hmm = TrafficHMM(sc.traffic_cpts)
    obs = ["Low", "Medium", "High", "Medium", "Low"]
    def score(states):
        p = hmm.pi[states[0]] * hmm.B[states[0]][obs[0]]
        for t in range(1, len(obs)):
            p *= hmm.A[states[t - 1]][states[t]] * hmm.B[states[t]][obs[t]]
        return p
    best = max(itertools.product(hmm.states, repeat=len(obs)), key=score)
    assert hmm.viterbi(obs) == list(best)


def test_hmm_recent_high_observations_dominate(sc, model):
    # N16->N17 ends with High, High -> High should be the most likely current level
    p = model.beliefs[("N16", "N17")].p_traffic
    assert max(p, key=p.get) == "High"


def test_hmm_stationary_is_fixed_point(sc):
    hmm = TrafficHMM(sc.traffic_cpts)
    s = hmm.stationary()
    assert hmm.predict(s) == pytest.approx(s)


# ---------------------------------------------------------------- search
def test_astar_equals_dijkstra_all_pairs(sc, model):
    router = Router(sc.graph, model.cost)
    for a in sc.graph.nodes:
        for b in sc.graph.nodes:
            p1, c1 = router.route(a, b)
            p2, c2, _ = dijkstra(sc.graph, a, b, model.cost)
            assert (c1 == c2 == math.inf) or c1 == pytest.approx(c2)


def test_heuristic_admissible(sc, model):
    router = Router(sc.graph, model.cost)
    for goal in sc.graph.nodes:
        h = router.heuristic(goal)
        for n in sc.graph.nodes:
            _, true_cost, _ = dijkstra(sc.graph, n, goal, model.cost)
            assert h(n) <= true_cost + 1e-9


def test_heuristic_scales_down_for_inconsistent_coordinates(sc, model):
    g = copy.deepcopy(sc.graph)
    g.nodes["N5"]["x"] += 50_000                       # coordinates now 'lie'
    router = Router(g, model.cost)
    assert router.scale < 1
    for n in g.nodes:
        _, true_cost, _ = dijkstra(g, n, "N5", model.cost)
        assert router.heuristic("N5")(n) <= true_cost + 1e-9


def test_blocked_road_is_avoided(sc, model):
    assert not model.usable("N5", "N16")              # P(Blocked) ~ 0.53 > 0.5
    path, cost = Router(sc.graph, model.cost).route("N5", "N16")
    assert path is not None and ("N5", "N16") not in set(zip(path, path[1:]))


def test_unreachable_returns_none(sc):
    path, cost, _ = astar(sc.graph, "N1", "N12", lambda u, v: math.inf)
    assert path is None and math.isinf(cost)


# ---------------------------------------------------------------- CSP allocation
def _inc(i, prio="High", ts=0, dl=1000):
    return Incident(f"I{i}", "X", prio, dl, "cap", ts, 10)


def _brute_force(incidents, domains):
    best = math.inf
    choices = [domains[i.id] + [None] for i in incidents]
    for combo in itertools.product(*choices):
        used = [o.responder_id for o in combo if o]
        if len(used) != len(set(used)):
            continue
        best = min(best, sum(option_cost(i, o) for i, o in zip(incidents, combo)))
    return best


@pytest.mark.parametrize("seed", range(40))
def test_csp_optimal_vs_brute_force(seed):
    rng = random.Random(seed)
    incidents = [_inc(k, rng.choice(["Critical", "High", "Medium", "Low"]), dl=rng.randint(100, 600))
                 for k in range(rng.randint(1, 5))]
    responders = [f"R{k}" for k in range(rng.randint(1, 4))]
    domains = {i.id: [Option(r, 0, rng.uniform(50, 700), ("X",)) for r in responders if rng.random() < 0.8]
               for i in incidents}
    sol, info = solve(incidents, domains)
    used = [o.responder_id for o in sol.values() if o]
    assert len(used) == len(set(used))                # all-different respected
    assert info["cost"] == pytest.approx(_brute_force(incidents, domains))


def test_csp_beats_greedy_on_constructed_case():
    """Greedy gives R1 to the Critical incident first; then I2 (only R1 can reach it in time) is late.
    The optimum sends R2 to I1 (still on time) and R1 to I2."""
    i1, i2 = _inc(1, "Critical", dl=300), _inc(2, "High", dl=300)
    domains = {"I1": [Option("R1", 0, 100, ("X",)), Option("R2", 0, 250, ("X",))],
               "I2": [Option("R1", 0, 200, ("X",)), Option("R2", 0, 900, ("X",))]}
    greedy = _greedy([i1, i2], domains)
    sol, _ = solve([i1, i2], domains)
    cost = lambda s: option_cost(i1, s["I1"]) + option_cost(i2, s["I2"])
    assert cost(sol) < cost(greedy)
    assert sol["I1"].responder_id == "R2" and sol["I2"].responder_id == "R1"


# ---------------------------------------------------------------- full plan + validator
@pytest.fixture(scope="module")
def plan(sc, model):
    d = Dispatcher(sc, Router(sc.graph, model.cost), model.expected_time)
    assignments, _ = d.run()
    return [a.to_plan_entry() for a in assignments]


def test_generated_plan_is_valid(sc, model, plan):
    rep = validate_plan(json.loads(json.dumps(plan)), sc, model)   # round-trip through JSON
    assert rep.valid, rep.text()


def test_no_dispatch_before_incident_known(sc, plan):
    ts = {i.id: i.timestamp for i in sc.incidents}
    assert all(a["time"] >= ts[a["incident_id"]] for a in plan)


def _mutate(plan, k, **changes):
    p = copy.deepcopy(plan)
    p[k].update(changes)
    return p


@pytest.mark.parametrize("mutation,code", [
    (lambda p, sc: _mutate(p, 0, path=p[0]["path"][:1] + ["N12"] + p[0]["path"][1:]), "E5"),
    (lambda p, sc: _mutate(p, 0, path=["N12"] + p[0]["path"]), "E"),         # wrong start / bad road
    (lambda p, sc: _mutate(p, 0, path=p[0]["path"][:-1]) if len(p[0]["path"]) > 1 else None, "E7"),
    (lambda p, sc: p + [copy.deepcopy(p[0])], "E3"),
    (lambda p, sc: _mutate(p, 0, responder_id=next(r.id for r in sc.responders
        if sc.incident(p[0]["incident_id"]).capability not in r.capabilities)), "E4"),
    (lambda p, sc: _mutate(p, len(p) - 1, time=-1), "E8"),
    (lambda p, sc: _mutate(p, 0, time=float("nan")), "E1"),
    (lambda p, sc: _mutate(p, 0, incident_id="I999"), "E2"),
])
def test_validator_detects_injected_errors(sc, model, plan, mutation, code):
    bad = mutation(plan, sc)
    if bad is None:
        pytest.skip("mutation not applicable")
    rep = validate_plan(bad, sc, model)
    assert not rep.valid and any(e.startswith(code) for e in rep.errors), rep.text()


def test_validator_detects_busy_responder(sc, model, plan):
    """Move a responder's second assignment to start at the same time as its first."""
    by_r = {}
    for k, a in enumerate(plan):
        by_r.setdefault(a["responder_id"], []).append(k)
    k1, k2 = next(v for v in by_r.values() if len(v) >= 2)[:2]
    bad = _mutate(plan, k2, time=plan[k1]["time"])
    rep = validate_plan(bad, sc, model)
    assert any(e.startswith("E9") or e.startswith("E6") for e in rep.errors)


# ---------------------------------------------------------------- every scenario folder
ALL_SCENARIOS = sorted(p for p in (SCENARIO.parent).iterdir() if (p / "city_graph.json").exists())


@pytest.mark.parametrize("folder", ALL_SCENARIOS, ids=lambda p: p.name)
def test_every_scenario_produces_valid_plan(folder):
    s = load_scenario(folder)
    m = RoadConditionModel(s)
    d = Dispatcher(s, Router(s.graph, m.cost), m.expected_time)
    assignments, unhandled = d.run()
    plan = [a.to_plan_entry() for a in assignments]
    rep = validate_plan(json.loads(json.dumps(plan)), s, m)
    assert rep.valid, rep.text()
    assert len(assignments) + len(unhandled) == len(s.incidents)


def test_busy_responder_not_dispatched_early():
    """scenario1: R4 is Busy for 10 s at the start."""
    s = load_scenario(SCENARIO.parent / "scenario1")
    m = RoadConditionModel(s)
    assignments, _ = Dispatcher(s, Router(s.graph, m.cost), m.expected_time).run()
    assert all(a.start >= 10 for a in assignments if a.responder_id == "R4")


def test_disconnected_city_scenario2():
    """scenario2: N1<->N2 (only link between the two halves) is believed blocked (P~0.83).
    No route may use it, and responders on the wrong side must simply not be options."""
    s = load_scenario(SCENARIO.parent / "scenario2")
    m = RoadConditionModel(s)
    assert not m.usable("N1", "N2") and not m.usable("N2", "N1")
    router = Router(s.graph, m.cost)
    assert router.route("H1", "H2")[0] is None
    assignments, _ = Dispatcher(s, router, m.expected_time).run()
    for a in assignments:
        assert ("N1", "N2") not in set(zip(a.path, a.path[1:])) and ("N2", "N1") not in set(zip(a.path, a.path[1:]))
