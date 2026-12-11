# Assignment 2: design notes (multi-skill, shifts, releases, Q-learning)

Working notes for the report and the defence. Same rule as for Assignment 1: every choice below is a
choice. Know why, and what the alternative would have been. Results are in section 6 and in
`results/`; they are produced by the commands in section 7.

## 1. What stayed the same, what changed

```
road_reports + CPTs ─► Bayes ─┐                                   (unchanged, computed once at t=0)
observed_traffic ─► HMM ──────┴─► edge cost ─► all-pairs routes   (NEW: table instead of A* per query)
                                                    │
IncidentGenerator.release_until(t) ─► released incidents ─► team CSP (NEW: teams, shifts) ─► plan.json
                                         │                       ▲
                                         └─► demand tracker ─► repositioning policy (NEW: Q-learning)
                                                                 │
                                                           moves.json
```

| component | Assignment 1 | Assignment 2 | file |
|---|---|---|---|
| Bayesian network | P(status \| weather, reports) | **unchanged** (new city, 1675 reports, 31 of 558 roads excluded) | `bayes.py` |
| HMM | filter + 1-step prediction | **unchanged** | `hmm.py` |
| edge cost | length/speed × status × traffic × (1+P(Blocked)) | **unchanged** | `roads.py` |
| routing | A* per (start, goal), cached | **one-to-all uniform-cost search from every node, once** (150 searches, 0.1 s); tested equal to A* | `network.py` |
| data | one capability per incident and responder set | **`skills` = set of ';'-separated skills; shifts.csv loaded per responder** | `data.py`, `shifts.py` |
| allocation (CSP) | variable = incident, value = one responder | **value = a minimal TEAM covering all skills; constraint = teams disjoint**; same B&B | `teams.py` |
| availability | free when previous job done | **free AND on duty**: may only depart on duty; jobs past shift end are finished (overtime) | `simulator.py` |
| incidents | read from CSV, revealed at their timestamp | **released online by the generator** (`release_until`, polled every 1 s) | `simulator.py` |
| idle responders | stay at the last incident | **policy decides**: stay / back to station / hot district (Q-learning chooses) | `policies.py`, `qlearning.py` |
| validator | E1–E9 | **F1–F8**: skills covered, on duty, no overlap, path starts where the responder can be | `validate2.py` |

The Assignment 1 entry points (`run.py`, `experiments.py`, tests) still run unchanged on the three
Assignment 1 scenarios: a responder without shift rows is always on duty, an incident with one skill
is a team of one.

## 2. Assumptions (all to be defended)

1. **Deadline with teams**: met when the LAST team member arrives before the deadline (work can only
   start when all skills are on scene; "deadline = latest arrival").
2. **Response time** = arrival of the last member − incident timestamp.
3. **Busy time with teams**: every member is busy from its departure until the work is finished
   (last arrival + time_required). An early member waits on scene.
4. **Minimal teams only**: no redundant members.
5. **Shifts**: may only depart while on duty; a job running past shift end is finished (overtime is
   reported); off duty a responder is at its home station and the next shift starts there.
6. **Releases**: the planner sees an incident only from its timestamp on. We poll every second;
   timestamps are integers, so there is no release delay. Only released incidents, the roster and the
   map are used (no seeds, no generator internals, no future rows).
7. **Travel times are expected times** (deterministic). Real travel times vary; Assignment 1's Monte
   Carlo analysed that. Not repeated here (limitation).
8. **Rolling horizon** as in Assignment 1: plan for all pending incidents, commit only teams that can all
   leave now; tentative teams (a member still busy or not yet on duty) are re-decided at the next event.
   Responders that become free within `LOOKAHEAD` = 900 s are considered (chosen on 3 validation days
   with the baseline: 0 s → 52.3 %, 300 s → 54.8 %, 900 s → 55.5 %, 3600 s → 54.2 % deadlines met).
9. **CSP node limit** 2000 per planning call (then best-so-far). On 3 validation days:
   greedy only 42.6 %, 200 nodes 49.5 %, 2000 nodes 55.5 %, 20 000 nodes 55.0 % (8× slower).
   **Unlike Assignment 1, the CSP clearly beats greedy here**: with long queues, greedy gives the most
   urgent incident its fastest team even if that team uses a responder that a later incident needs.
10. **Districts**: a 3 × 2 grid of 5 km cells over the public map coordinates (`districts.py`).

## 3. The data in numbers (checked, not assumed)

* 150 nodes, 558 directed roads, 30 responders, 6 districts of 25 nodes. All node pairs reachable.
* Median expected travel time between two nodes: about 546 s; maximum about 1513 s.
* About 380–440 incidents per 12-hour day; ~43 % need two skills.
* **The system is overloaded at peak times**: work alone (time_required × team size) is 0.6–1.06 of the
  on-duty capacity per 2-hour block, before adding ~9 minutes of driving per member. Queues build up,
  the average time from release to dispatch is 15–30 minutes, and only about half of the deadlines can
  be met by ANY policy we tried. Critical incidents (4–10 min slack) are mostly missed: a responder
  more than one or two roads away cannot make it.

## 4. Learning component: Q-learning for repositioning

**Decision.** Where does an idle responder wait? Only taken when a responder is idle AND the planner did
not give it a job straight away (otherwise the waiting place does not matter), and again every 30
minutes of idleness. About 230 decisions per day.

**Why RL for this decision?** There is no label for "the right place to wait": whether waiting at X was
good only shows up later, when an incident does (or does not) appear nearby. That is a delayed reward
for a sequence of decisions, which is what RL is for. A DL model could predict demand, but a
hand-written rule would still have to turn the prediction into a waiting place.

**Why model-free Q-learning and not value iteration?** Value iteration needs T(s,a,s') and R(s,a,s'),
which depend on the hidden incident process. We may not use the generator's rules, so we can only
sample transitions by simulating days. That is exactly the Q-learning setting (slides 11).

**MDP.**
* State (324 states): 2-hour block (6) × responder type (3) × where it is relative to the hot district
  (no relevant demand / in it / elsewhere) (3) × another idle same-type responder already covers the hot
  district (2) × recent relevant demand level (<6, <12, ≥12 incidents in 30 min) (3).
  "Relevant" = needs at least one skill this responder has. The hot district changes every day
  because the generator rotates its storm footprint; the state captures it from released incidents.
* Actions: STAY, STATION, HOT (drive to the travel-time centre of the hot district).
  A responder that is driving can still be dispatched (it departs from the next node on its route).
* Reward: +1 for every job between this decision and the next one where the responder's OWN arrival
  met the deadline, else 0. Not −1 for late: then hiding at the station (never dispatched, reward 0)
  would look better than helping late.
* Transition: from one decision of a responder to its next decision (semi-MDP); terminal at shift end.
* One Q-table shared by all 30 responders (type is a state feature).

**Update** (slides 11, "Q-learning summary"):
`Q(s,a) ← (1−α)·Q(s,a) + α·[r + γ·max_a' Q(s',a')]`, with α = max(0.02, 1/N(s,a)^0.7) (decreasing, as
the convergence conditions require) and ε-greedy exploration with ε from 0.30 linearly down to 0.02.
Unseen states fall back to STAY (the baseline) because ties are broken towards action 0.

**Training protocol.** 96 training days (seed 42, split training), 2 epochs in shuffled order
(192 simulated days); the incident stream does not react to the policy, so replaying a day with other
exploration is fine. γ chosen on the 24 validation days (frozen table). Final comparison on 16 held-out
evaluation days (seed 73, split evaluation) that were never used for training or tuning. All policies
use the same days, planner and settings: a paired comparison per day.

## 5. Limitations to discuss honestly

* Independent learners: each responder treats the others as part of the environment, which changes as
  they learn → the environment is not stationary/Markov from one agent's point of view.
* The reward is local (own arrival), the goal is global (all deadlines). A responder can 'steal' a job
  another one would have done in time.
* The state is coarse: it ignores where the other responders are (except the 'covered' bit) and the
  queue. Approximate Q-learning with features (slides 11) is the natural next step.
* Overload: when the queue is long, responders are almost never idle, so the repositioning decision has
  little room to make a difference. The effect is concentrated in quiet periods.
* Deterministic expected travel times; no re-planning when a road turns out to be blocked.
* District grid coincides with the generator's zones (see `districts.py`).

## 6. Results (all produced by the commands in section 7; raw per-day numbers in `results/`)

Deadlines met = % of ALL released incidents whose last team member arrived in time. "vs stay" is the
mean of the per-day differences with the baseline on the same days ± its standard error.

**Validation days** (seed 42, 24 days; γ was chosen here, γ = 0.5 seed 0 looked best):
```
seed=42 split=validation days=0..23
policy                   deadlines %    critical %    avg resp (s)  unhandled  overtime (h)  reposition (h)  vs stay (paired, deadlines %)
stay                     55.77 ± 5.1   30.42 ± 6.1      1669 ± 261        8.4          10.4             0.0
station                  55.73 ± 5.4   30.09 ± 5.6      1683 ± 275        8.2          10.4            10.8  -0.03 ± 0.45 (better 12/24 days); critical -0.32 ± 1.18
hot                      56.55 ± 5.8   30.44 ± 5.5      1629 ± 271        8.2          10.2            17.5  +0.79 ± 0.49 (better 14/24 days); critical +0.02 ± 1.25
random                   56.83 ± 6.6   31.39 ± 6.9      1644 ± 271        7.8          10.5            12.2  +1.06 ± 0.53 (better 14/24 days); critical +0.97 ± 1.33
q:q_g05                  57.18 ± 4.9   32.10 ± 7.1      1630 ± 268        8.1          10.1            16.4  +1.42 ± 0.43 (better 19/24 days); critical +1.69 ± 1.31
q:q_g05_seed1            55.71 ± 6.0   29.88 ± 6.3      1671 ± 283        8.7          10.2            12.5  -0.06 ± 0.59 (better 14/24 days); critical -0.53 ± 1.26
q:q_g05_seed2            56.71 ± 4.5   30.38 ± 6.4      1637 ± 274        7.7          10.3            15.8  +0.94 ± 0.43 (better 14/24 days); critical -0.04 ± 1.28
q:q_g09                  56.50 ± 5.8   31.93 ± 5.8      1648 ± 278        8.6           9.8            12.6  +0.74 ± 0.47 (better 15/24 days); critical +1.51 ± 1.36
(mean ± sd over days; paired: mean per-day difference ± standard error)
```

**Held-out evaluation days** (seed 73, 16 days, frozen tables, never used before):
```
seed=73 split=evaluation days=0..15
policy                   deadlines %    critical %    avg resp (s)  unhandled  overtime (h)  reposition (h)  vs stay (paired, deadlines %)
stay                     56.15 ± 6.8   29.46 ± 6.1      1668 ± 307        5.4           9.4             0.0
station                  55.78 ± 6.2   30.07 ± 8.0      1677 ± 308        5.6          10.0            11.0  -0.37 ± 0.57 (better 6/16 days); critical +0.61 ± 1.78
hot                      56.71 ± 6.2   29.05 ± 7.3      1649 ± 306        5.3          10.1            18.0  +0.56 ± 0.69 (better 10/16 days); critical -0.41 ± 1.82
random                   55.90 ± 6.9   27.72 ± 7.5      1686 ± 342        5.7          10.4            12.3  -0.25 ± 0.37 (better 7/16 days); critical -1.74 ± 1.47
q:q_g05                  56.69 ± 6.0   30.53 ± 6.6      1658 ± 299        5.1          10.1            16.5  +0.54 ± 0.61 (better 10/16 days); critical +1.07 ± 1.07
q:q_g05_seed1            55.91 ± 6.7   30.80 ± 6.1      1674 ± 322        5.6          10.2            13.3  -0.24 ± 0.70 (better 8/16 days); critical +1.34 ± 1.45
q:q_g05_seed2            56.45 ± 6.3   30.71 ± 4.5      1667 ± 316        5.2          10.5            15.6  +0.30 ± 0.72 (better 8/16 days); critical +1.24 ± 1.11
q:q_g09                  57.08 ± 6.5   29.25 ± 5.6      1651 ± 326        5.6          10.1            13.0  +0.93 ± 0.69 (better 10/16 days); critical -0.21 ± 1.23
(mean ± sd over days; paired: mean per-day difference ± standard error)
```

**Extra experiment: lower demand** (generator `--demand-scale 0.6`, 12 validation days; the Q-table was
trained at demand 1.0 and NOT retrained):
```
seed=42 split=validation days=0..11 demand_scale=0.6
policy                   deadlines %    critical %    avg resp (s)  unhandled  overtime (h)  reposition (h)  vs stay (paired, deadlines %)
stay                     78.85 ± 3.0   44.41 ± 5.9       715 ± 107        0.1           5.0             0.0
station                  79.79 ± 3.6   44.39 ± 9.5       700 ±  99        0.0           5.0            13.4  +0.94 ± 0.63 (better 8/12 days); critical -0.03 ± 2.81
hot                      81.68 ± 3.2   48.42 ± 7.1       660 ± 124        0.0           5.3            27.4  +2.83 ± 0.74 (better 11/12 days); critical +4.00 ± 2.31
random                   80.52 ± 2.9   48.50 ± 7.2       681 ± 109        0.2           4.7            19.0  +1.67 ± 0.80 (better 8/12 days); critical +4.08 ± 2.36
q:q_g05                  81.04 ± 3.0   47.86 ± 8.0       661 ± 109        0.0           4.7            25.5  +2.19 ± 0.70 (better 10/12 days); critical +3.45 ± 1.86
(mean ± sd over days; paired: mean per-day difference ± standard error)
```

**Frozen learning curve** (two extra training seeds, snapshots every 48 training days, each evaluated
on the same 8 validation days): `results/figures/learning_curve.png`, data in
`models/q_g05_seed*.learning_curve.json`. Seed 1: 58.3 → 59.8 → 58.8 → 58.2 → 57.7 %; seed 2:
58.3 → 59.0 → 59.5 → 59.7 → 59.3 % (step 0 = untrained table = STAY).

**What the learned table does** (`models/q_g05.json`, greedy action weighted by visits): mostly HOT for
police units and for responders outside the hot district; STAY (ambulances) or STATION (police) when
there is no relevant recent demand (for fire trucks HOT then means the same as STAY). Differences between actions are small: in the 28 states where every action was tried at
least 50 times, the median gap between the best and worst Q-value is 0.21 (rewards are 0/1 per job).
Of all training decisions 77 % fall in the lowest 'load' bucket, so that feature hardly separates states.

### Observations to interpret yourself (facts, checked)

* Overall level: about 56 % of deadlines met at the normal workload, about 30 % of Critical ones.
* At normal workload none of the repositioning policies differs from STAY by more than about 2
  standard errors on the evaluation days. The learned table (+0.54) is indistinguishable from the fixed
  HOT rule (+0.56). Random repositioning scored +1.06 on validation but −0.25 on evaluation: differences
  between policies are of the same size as the day-to-day noise.
* The validation advantage of the selected table (+1.42) shrank to +0.54 on the evaluation days, and the
  same configuration with other training seeds gave −0.06 and +0.94 on validation.
* Snapshots after 48 training days are as good as after 192: no steady learning trend.
* At demand 0.6, moving towards recent demand clearly beats STAY: HOT +2.8 ± 0.7 (11/12 days), learned
  table +2.2 ± 0.7 (10/12), random +1.7 ± 0.8 (8/12), back-to-station +0.9 ± 0.6 (8/12).
* Repositioning costs 11–18 driving hours per day (all 30 responders together).

Figures: `results/figures/paired_differences.png`, `results/figures/learning_curve.png`
(`python a2_figures.py`).

Note: the random policy draws its own random stream per day (`RandomPolicy.start_day`), so it gives
the same result whether days run in sequence or in parallel (`--workers`).

## 7. Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q                                        # Assignment 1 + Assignment 2 tests
# training (about 17 min each on one core; about 5 s per simulated day)
python a2_train.py --seed 42 --train-days 96 --val-days 24 --epochs 2 --gamma 0.5 --out models/q_g05.json
python a2_train.py --seed 42 --train-days 96 --val-days 24 --epochs 2 --gamma 0.9 --out models/q_g09.json
# two more training seeds with snapshots + frozen learning curve
python a2_train.py --gamma 0.5 --agent-seed 1 --snapshot-every 48 --out models/q_g05_seed1.json
python a2_train.py --gamma 0.5 --agent-seed 2 --snapshot-every 48 --out models/q_g05_seed2.json
python a2_learning_curve.py models/q_g05_seed1.json --days 8
python a2_learning_curve.py models/q_g05_seed2.json --days 8
# fixed policies on the same validation days (the Q validation results are copied from models/*.validation.json)
python a2_evaluate.py --seed 42 --split validation --days 24 --policies stay station hot random --out results/validation
python a2_summarise.py results/validation
# frozen evaluation on held-out days
python a2_evaluate.py --seed 73 --split evaluation --days 16 --policies stay station hot random \
    q:models/q_g05.json q:models/q_g09.json q:models/q_g05_seed1.json q:models/q_g05_seed2.json --out results/evaluation
python a2_summarise.py results/evaluation
# lower-demand experiment
python a2_evaluate.py --seed 42 --split validation --days 12 --demand-scale 0.6 \
    --policies stay station hot random q:models/q_g05.json --out results/load_0.6
python a2_figures.py
# one day with all outputs (plan.json, moves.json, statistics.txt, validation.txt)
python a2_run_day.py --seed 73 --split evaluation --day 0 --policy q:models/q_g05.json
```
The same days can also be written as scenario folders with the supplied generator
(`cd pack && python incident_generator.py --seed 42 --training 96 --validation 24 --output Scenarios`)
and replayed with `a2_run_day.py --scenario pack/Scenarios/Scenario1`.
