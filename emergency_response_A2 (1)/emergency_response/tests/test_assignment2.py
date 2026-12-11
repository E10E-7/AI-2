"""Tests for the Assignment 2 adaptations (multi-skill teams, shifts, releases) and the Q-learner.

Run:  python -m pytest -v tests/test_assignment2.py
They are independent of the learning component except for the last group.
"""
import itertools
import json
import math
import random
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ers.data import Incident, Responder, load_scenario
from ers.experiment import CITY, IncidentGenerator, run_day
from ers.policies import HOT, STATION, STAY, FixedPolicy, DemandTracker
from ers.qlearning import QLearner
from ers.search import Router
from ers.shifts import next_on_duty, on_duty, shift_end
from ers.simulator import DaySimulator, ReplaySource, World
from ers.teams import Member, Team, build_domain, minimal_covers, solve, team_cost
from ers.validate2 import validate_day


# ---------------------------------------------------------------------------- data + shifts
def R(rid, caps, shifts=(), home="A"):
    return Responder(rid, "Ambulance", home, frozenset(caps), 0.0, home, tuple(shifts))


def test_multi_skill_parsing():
    i = Incident("I1", "A", "High", 10, "Medical emergency; Rescue", 0, 5)
    assert i.skills == {"Medical emergency", "Rescue"}
    assert Incident("I2", "A", "High", 10, "First aid", 0, 5).skills == {"First aid"}


def test_shift_interval_is_half_open():
    r = R("R1", ["x"], [(0, 100), (200, 300)])
    assert on_duty(r, 0) and on_duty(r, 99.9)
    assert not on_duty(r, 100) and not on_duty(r, 150)        # [start, end): end is excluded
    assert on_duty(r, 200) and not on_duty(r, 300)
    assert next_on_duty(r, 150) == 200 and next_on_duty(r, 50) == 50
    assert math.isinf(next_on_duty(r, 300))
    assert shift_end(r, 250) == 300


def test_roster_loaded_for_every_responder():
    sc = load_scenario(CITY)
    assert len(sc.responders) == 30 and all(r.shifts for r in sc.responders)
    assert all(r.home == r.location for r in sc.responders)
    r5 = next(r for r in sc.responders if r.id == "R5")
    assert r5.shifts == ((0.0, 14400.0), (21600.0, 36000.0))   # R5 is listed at the END of shifts.csv


def test_no_shifts_means_always_on_duty():                     # Assignment 1 scenarios still work
    r = R("R1", ["x"])
    assert on_duty(r, 1e9) and math.isinf(shift_end(r, 5))


# ---------------------------------------------------------------------------- teams
def _brute_minimal(skills, holders):
    out = []
    for k in range(1, len(holders) + 1):
        for combo in itertools.combinations(sorted(holders), k):
            cov = frozenset().union(*(holders[c] for c in combo))
            if skills <= cov and all(not skills <= frozenset().union(*(holders[c] for c in combo if c != d))
                                     for d in combo):
                out.append(combo)
    return sorted(out)


@pytest.mark.parametrize("seed", range(20))
def test_minimal_covers_match_brute_force(seed):
    rng = random.Random(seed)
    skills = frozenset(rng.sample("abc", rng.randint(1, 3)))
    holders = {f"R{i}": frozenset(rng.sample(sorted(skills), rng.randint(1, len(skills)))) for i in range(5)}
    assert sorted(minimal_covers(skills, holders)) == _brute_minimal(skills, holders)


def test_domain_teams_cover_skills_and_arrival_is_last_member():
    inc = Incident("I1", "C", "High", 500, "a;b", 0, 10)
    cands = [(R("R1", ["a"]), "X", 0), (R("R2", ["b"]), "Y", 0), (R("R3", ["a", "b"]), "Z", 0)]
    times = {("X", "C"): 50, ("Y", "C"): 120, ("Z", "C"): 400}
    teams = build_domain(inc, cands, lambda u, v: times[(u, v)])
    assert {t.ids for t in teams} == {frozenset({"R1", "R2"}), frozenset({"R3"})}
    pair = next(t for t in teams if len(t.ids) == 2)
    assert pair.arrival == 120                                   # work starts when the LAST member arrives
    assert teams[0] is pair                                      # earlier arrival -> cheaper


def _random_instance(seed):
    rng = random.Random(seed)
    incs = [Incident(f"I{k}", "N", rng.choice(["Critical", "High", "Medium", "Low"]),
                     rng.randint(100, 900), "x", 0, 10) for k in range(4)]
    doms = {}
    for i in incs:
        opts = []
        for size in (1, 2):
            for ids in itertools.combinations([f"R{j}" for j in range(5)], size):
                if rng.random() < 0.3:
                    opts.append(Team(tuple(Member(r, "N", 0, rng.randint(50, 1200)) for r in ids)))
        doms[i.id] = sorted(opts, key=lambda t: team_cost(i, t))
    return incs, doms


def _brute_force(incs, doms):
    best = math.inf
    for combo in itertools.product(*[doms[i.id] + [None] for i in incs]):
        used = [r for t in combo if t for r in t.ids]
        if len(used) != len(set(used)):
            continue
        best = min(best, sum(team_cost(i, t) for i, t in zip(incs, combo)))
    return best


@pytest.mark.parametrize("seed", range(15))
def test_team_csp_is_optimal_vs_brute_force(seed):
    incs, doms = _random_instance(seed)
    sol, info = solve(incs, doms, node_limit=10 ** 7)
    assert info["optimal"]
    assert info["cost"] == pytest.approx(_brute_force(incs, doms))
    used = [r for t in sol.values() if t for r in t.ids]
    assert len(used) == len(set(used))                           # teams are disjoint


def test_csp_beats_greedy_with_teams():
    """Greedy serves the Critical incident first with the fastest team {R1,R2}; then the High incident
    (which only R1 can do) is left without a responder. The CSP sends {R2,R3} to the Critical one."""
    crit = Incident("C", "N", "Critical", 1000, "x;y", 0, 10)
    high = Incident("H", "N", "High", 1000, "x", 0, 10)
    m = lambda r, a: Member(r, "N", 0, a)
    doms = {"C": [Team((m("R1", 100), m("R2", 100))), Team((m("R2", 150), m("R3", 150)))],
            "H": [Team((m("R1", 100),))]}
    sol, info = solve([crit, high], doms, node_limit=10 ** 6)
    assert sol["C"].ids == {"R2", "R3"} and sol["H"].ids == {"R1"}
    assert info["cost"] < info["greedy_cost"]


# ---------------------------------------------------------------------------- travel table
@pytest.fixture(scope="module")
def world():
    return World(CITY)


def test_travel_table_equals_astar(world):
    router = Router(world.scenario.graph, world.model.cost)
    rng = random.Random(1)
    nodes = sorted(world.scenario.graph.nodes)
    for _ in range(200):
        u, v = rng.choice(nodes), rng.choice(nodes)
        path, cost = router.route(u, v)
        assert world.travel.cost(u, v) == pytest.approx(cost)
        p2 = world.travel.path(u, v)
        assert sum(world.model.cost(a, b) for a, b in zip(p2, p2[1:])) == pytest.approx(cost)


def test_every_node_reachable(world):
    assert world.travel.reachable_share() == 1.0


# ---------------------------------------------------------------------------- small constructed city
def tiny_city(tmp_path, responders, shifts):
    """Line city A - B - C - D, 1500 m roads at 15 m/s (100 s per road), no reports."""
    d = tmp_path / "city"
    d.mkdir()
    nodes = [{"id": n, "name": n, "x": 1500 * k, "y": 0, "type": "normal"} for k, n in enumerate("ABCD")]
    roads = []
    for u, v in zip("ABC", "BCD"):
        roads += [{"from": u, "to": v, "distance": 1500, "road_type": "x", "speed": 15},
                  {"from": v, "to": u, "distance": 1500, "road_type": "x", "speed": 15}]
    (d / "city_graph.json").write_text(json.dumps({"nodes": nodes, "roads": roads}))
    (d / "responders.csv").write_text("responder_id,type,start_location,capabilities,availability,"
                                      "time_until_available\n" + "".join(
        f"{rid},Ambulance,{home},{caps},Available,0\n" for rid, home, caps in responders))
    (d / "shifts.csv").write_text("responder_id,shift_start,shift_end\n" + "".join(
        f"{rid},{s},{e}\n" for rid, s, e in shifts))
    (d / "road_reports.csv").write_text("from,to,weather,source,reported_status\n")
    (d / "observed_traffic.csv").write_text("observation_nr,from,to,traffic_observation\n")
    for f in ("road_probabilities.json", "traffic_probabilities.json"):
        shutil.copy(CITY / f, d / f)
    return World(d)


def inc_row(iid, loc, skills, ts, deadline, dur=100, prio="High"):
    return {"incident_id": iid, "location": loc, "priority": prio, "deadline": deadline,
            "required_capability": skills, "timestamp": ts, "time_required": dur}


def simulate(w, rows, policy=None, horizon=5000):
    sim = DaySimulator(w, policy or FixedPolicy(STAY), ReplaySource(rows), horizon=horizon)
    stats = sim.run()
    errors, _ = validate_day(sim.plan, sim.moves, list(sim.incidents.values()), w.responders,
                             w.scenario.graph, w.model.expected_time)
    assert errors == []
    return sim, stats


def test_multi_skill_incident_gets_a_team(tmp_path):
    w = tiny_city(tmp_path, [("R1", "A", "Medical emergency"), ("R2", "D", "Rescue")],
                  [("R1", 0, 5000), ("R2", 0, 5000)])
    sim, stats = simulate(w, [inc_row("I1", "B", "Medical emergency;Rescue", 10, 5000)])
    res = sim.result["I1"]
    assert sorted(res["team"]) == ["R1", "R2"]
    t = w.model.expected_time("A", "B")
    assert res["own_arrivals"]["R1"] == pytest.approx(10 + t)
    assert res["arrival"] == pytest.approx(res["own_arrivals"]["R2"])       # last member
    assert res["finish"] == pytest.approx(res["arrival"] + 100)            # both busy until finished


def test_off_duty_responder_waits_for_shift_start(tmp_path):
    """R1 is close but off duty until t=1000; R2 is far but on duty. Deadline lets either work.
    The planner must not dispatch R1 before 1000; with a tight deadline it sends R2 now."""
    w = tiny_city(tmp_path, [("R1", "A", "First aid"), ("R2", "D", "First aid")],
                  [("R1", 1000, 5000), ("R2", 0, 5000)])
    sim, _ = simulate(w, [inc_row("I1", "A", "First aid", 10, 400)])
    assert sim.result["I1"]["team"] == ["R2"]
    assert all(e["time"] >= 10 for e in sim.plan)


def test_tentative_assignment_to_responder_coming_on_duty(tmp_path):
    """The incident is near R1's station; R1 comes on duty in 200 s, R2 is 300 s away. Waiting for R1
    gives an earlier arrival, so the dispatch happens at exactly t=200 (tentative -> committed)."""
    w = tiny_city(tmp_path, [("R1", "A", "First aid"), ("R2", "D", "First aid")],
                  [("R1", 200, 5000), ("R2", 0, 5000)])
    sim, _ = simulate(w, [inc_row("I1", "A", "First aid", 0, 5000)])
    assert sim.result["I1"]["team"] == ["R1"]
    assert sim.plan[0]["time"] == pytest.approx(200)


def test_shift_end_sends_idle_responder_off_and_job_overtime_is_finished(tmp_path):
    w = tiny_city(tmp_path, [("R1", "A", "First aid")], [("R1", 0, 300), ("R1", 1000, 5000)])
    sim, stats = simulate(w, [inc_row("I1", "B", "First aid", 150, 5000, dur=400),
                              inc_row("I2", "A", "First aid", 400, 5000)])
    # I1 starts at 150 (on duty) and runs past 300: it is finished (overtime) ...
    assert sim.result["I1"]["finish"] > 300 and stats["overtime_s"] > 0
    # ... I2 released at 400 while R1 is off duty: dispatched at the next shift start, from home
    e2 = next(e for e in sim.plan if e["incident_id"] == "I2")
    assert e2["time"] == pytest.approx(1000) and e2["path"][0] == "A"


def test_planner_only_sees_released_incidents(tmp_path):
    w = tiny_city(tmp_path, [("R1", "A", "First aid")], [("R1", 0, 5000)])
    rows = [inc_row("I1", "D", "First aid", 1000, 5000), inc_row("I2", "B", "First aid", 10, 5000)]
    sim = DaySimulator(w, FixedPolicy(STAY), ReplaySource(rows), horizon=5000)
    seen = []
    orig = sim._plan
    sim._plan = lambda t: (seen.append((t, sorted(sim.incidents))), orig(t))
    sim.run()
    for t, ids in seen:
        assert all(next(float(r["timestamp"]) for r in rows if r["incident_id"] == i) <= t for i in ids)


def test_repositioned_responder_can_be_dispatched_while_moving(tmp_path):
    w = tiny_city(tmp_path, [("R1", "A", "First aid")], [("R1", 0, 5000)])
    # HOT: after I1 at D (district of D) the responder drives towards the hot district centre;
    # a new incident while it is driving must be served from the next node on its route.
    sim, stats = simulate(w, [inc_row("I1", "D", "First aid", 0, 5000, dur=10),
                              inc_row("I2", "A", "First aid", 450, 5000)], policy=FixedPolicy(STATION))
    assert stats["handled"] == 2
    assert sim.moves and sim.moves[0]["action"] == "station"


def test_validator_detects_injected_errors(world):
    sim = DaySimulator(world, FixedPolicy(STAY), IncidentGenerator(seed=5, split="validation", day=0,
                                                                   demand_scale=0.5), horizon=6000)
    sim.run()
    incs, args = list(sim.incidents.values()), (world.responders, world.scenario.graph, world.model.expected_time)
    assert validate_day(sim.plan, sim.moves, incs, *args)[0] == []
    plan = json.loads(json.dumps(sim.plan))
    bad = dict(plan[0], time=-5.0)
    assert any(e.startswith("F3") for e in validate_day([bad] + plan[1:], sim.moves, incs, *args)[0])
    r4 = next(r for r in world.responders if r.id == "R4")       # R4 is off duty between 3600 and 10800
    later = next(e for e in plan if e["time"] > 3600 and e["responder_id"] != "R4")
    swapped = dict(later, responder_id="R4")
    errs = validate_day([e for e in plan if e is not later] + [swapped], sim.moves, incs, *args)[0]
    assert any(e.startswith("F4") for e in errs) and not on_duty(r4, later["time"])
    multi = next(i for i in incs if len(i.skills) > 1 and i.id in sim.result)
    missing = [e for e in plan if not (e["incident_id"] == multi.id and e is next(
        x for x in plan if x["incident_id"] == multi.id))]
    errs = validate_day(missing, sim.moves, incs, *args)[0]
    assert any(e.startswith("F5") for e in errs) or len(sim.result[multi.id]["team"]) == 1


# ---------------------------------------------------------------------------- full generated day
@pytest.fixture(scope="module")
def generated_day(world):
    return run_day(world, FixedPolicy(HOT), 42, "validation", 1, demand_scale=0.6)


def test_generated_day_is_valid(world, generated_day):
    stats, sim = generated_day
    errors, _ = validate_day(sim.plan, sim.moves, list(sim.incidents.values()), world.responders,
                             world.scenario.graph, world.model.expected_time)
    assert errors == []
    assert stats["handled"] + stats["unhandled"] == stats["incidents"] > 0


def test_same_seed_same_day(world, generated_day):
    stats2, _ = run_day(world, FixedPolicy(HOT), 42, "validation", 1, demand_scale=0.6)
    assert stats2 == generated_day[0]


def test_demand_tracker_forgets_old_incidents(world):
    tr = DemandTracker(world.districts, window=100)
    node = world.districts.members[2][0]
    tr.add(Incident("I1", node, "High", 0, "First aid", 0, 1))
    assert tr.hot(50, frozenset({"First aid"})) == (2, 1)
    assert tr.hot(50, frozenset({"Security"})) == (None, 0)   # not a skill of this responder
    assert tr.hot(101, frozenset({"First aid"})) == (None, 0)


# ---------------------------------------------------------------------------- Q-learning
def test_q_update_by_hand():
    q = QLearner(gamma=0.5, alpha_min=0.0, alpha_power=1.0)   # alpha = 1/N(s,a)
    s, s2 = ("s",), ("t",)
    q.q[s2] = {0: 2.0, 1: 4.0, 2: 0.0}
    q.update(s, 1, 1.0, s2)            # N=1, alpha=1: Q = 1 + 0.5 * 4 = 3
    assert q.q[s][1] == pytest.approx(3.0)
    q.update(s, 1, 0.0, None)          # N=2, alpha=1/2, terminal sample 0: Q = 0.5*3 + 0.5*0
    assert q.q[s][1] == pytest.approx(1.5)
    assert q.q[s][0] == 0.0 and q.n[s][1] == 2


def test_q_greedy_ties_fall_back_to_stay():
    q = QLearner()
    assert q.greedy(("unseen",)) == STAY


def test_q_epsilon_greedy_explores():
    q = QLearner(epsilon=1.0, seed=3)
    q.q[("s",)] = {0: 0.0, 1: 0.0, 2: 10.0}
    assert len({q.choose(("s",)) for _ in range(200)}) == 3
    q.epsilon = 0.0
    assert {q.choose(("s",)) for _ in range(20)} == {HOT}


def test_q_save_load_is_frozen(tmp_path):
    q = QLearner(gamma=0.7)
    q.update(("a",), STATION, 1.0, None)
    q.save(tmp_path / "q.json")
    f = QLearner.load(tmp_path / "q.json")
    assert f.q[("a",)][STATION] == pytest.approx(q.q[("a",)][STATION]) and f.gamma == 0.7
    before = dict(f.q[("a",)])
    f.update(("a",), STATION, 100.0, None)                    # frozen: no learning at evaluation
    assert f.q[("a",)] == before and f.choose(("a",)) == STATION


def test_learning_day_updates_table(world):
    q = QLearner(epsilon=0.5, seed=1)
    stats, sim = run_day(world, q, 42, "training", 0, demand_scale=0.5)
    assert q.updates == sim.transitions > 0
    assert sum(stats["decisions"].values()) >= q.updates
