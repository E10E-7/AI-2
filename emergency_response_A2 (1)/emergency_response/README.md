# Emergency Response Decision Support System

> **Assignment 2** (multi-skill incidents, shifts, generated incidents, Q-learning for repositioning):
> see the section *Assignment 2* below and `docs/ASSIGNMENT2.md`. Everything for Assignment 1 still works
> as described in the rest of this file.

AI Practicum assignment: assign responders to storm incidents and route them through a city graph
under uncertain road conditions. Combines **Bayesian reasoning** (road status), a **Hidden Markov
Model** (traffic), **A\* search** (routing) and **constraint-based allocation** (branch & bound CSP)
inside an **online, event-driven dispatcher** that never looks at future incidents.

## Requirements

Python 3.10+. The system itself uses only the standard library; tests need pytest.

```bash
pip install -r requirements.txt
```

## Running

```bash
python run.py                                    # default: scenarios/scenario3
python run.py path/to/scenario_folder            # any scenario folder
python run.py scenarios/scenario1 --out results --block-threshold 0.5 --risk-weight 1.0 --mc-runs 2000
```

A scenario folder must contain `city_graph.json`, `responders.csv`, `incidents.csv`,
`road_reports.csv`, `road_probabilities.json`, `observed_traffic.csv`, `traffic_probabilities.json`.

Outputs (default folder `output/<scenario name>/`):

| file | content |
|---|---|
| `plan.json` | **required**: list of `{responder_id, incident_id, path, time}` |
| `statistics.txt` | **required**: incidents handled, responders used, avg response time, % deadlines met, plus details and Monte Carlo robustness |
| `plan_details.json` | plan with expected arrival/finish time and decision time |
| `road_beliefs.txt` | posterior road status and predicted traffic for every road with evidence |
| `decision_log.txt` | what the dispatcher decided at each event (committed vs tentative) |
| `validation.txt` | output of the independent plan validator |

`run.py` exits with code 1 if the validator finds an error.

## Tests and experiments

```bash
python -m pytest -v          # 72 unit/integration tests
python experiments.py scenarios/scenario2   # ablation + traffic-multiplier sensitivity
```

## Code structure

```
run.py              entry point
experiments.py      ablation study
ers/data.py         scenario loading
ers/bayes.py        Bayesian network: P(status | weather, reports)
ers/hmm.py          HMM: forward filtering, prediction, Viterbi, stationary distribution
ers/roads.py        combines Bayes + HMM into an expected travel-time cost per directed road
ers/search.py       A* with an automatically scaled, admissible heuristic
ers/allocation.py   CSP / branch & bound responder allocation
ers/dispatcher.py   online event-driven simulation (rolling horizon)
ers/validate.py     independent plan validator (errors E1-E9, warnings W1-W3)
ers/evaluation.py   statistics + Monte Carlo robustness evaluation
tests/              pytest suite
docs/DESIGN.md      design choices, assumptions, results, limitations
```

Units: metres, metres/second, seconds (as in the scenario README).

## Assignment 2

The supplied pack (city, roster, generator) is in `pack/` (unchanged copies of the provided files;
the pack's own README is `pack/PACK_README.md`). Python 3.10+, standard library only (pytest for tests).

```bash
python -m pytest -q                                   # all tests (Assignment 1 + 2)

# one generated day with all outputs (plan.json, moves.json, statistics.txt, decisions.txt, validation.txt)
python a2_run_day.py --seed 73 --split evaluation --day 0 --policy stay
python a2_run_day.py --seed 73 --split evaluation --day 0 --policy q:models/q_g05.json

# training (seed 42, 96 training days x 2 epochs), then frozen validation on 24 days
python a2_train.py --seed 42 --train-days 96 --val-days 24 --epochs 2 --gamma 0.5 --out models/q_g05.json

# compare policies on the same days (frozen), then merge into one table
python a2_evaluate.py --seed 73 --split evaluation --days 16 --policies stay station hot random q:models/q_g05.json --out results/evaluation
python a2_summarise.py results/evaluation
```

**Using more CPU cores.** Evaluating a frozen policy: every day is independent, so add `--workers N`
to `a2_evaluate.py`, `a2_learning_curve.py` (and to `a2_train.py` for its validation step). The results
are identical to a sequential run. Training itself is sequential (each day uses the Q-table updated by
the previous day); to use more cores there, run several configurations or seeds at the same time in
separate terminals.

| file | content |
|---|---|
| `ers/shifts.py` | on duty / next shift / shift end (half-open intervals) |
| `ers/network.py` | all-pairs routes and expected travel times on the Bayes + HMM edge costs |
| `ers/teams.py` | team CSP: minimal teams covering all skills, branch & bound |
| `ers/simulator.py` | online day simulation: releases, shifts, teams, rolling horizon, repositioning |
| `ers/districts.py` | 3 x 2 district grid and district centres |
| `ers/policies.py` | repositioning actions, state features, fixed policies (stay = baseline) |
| `ers/qlearning.py` | tabular Q-learning (epsilon-greedy, decreasing alpha), save/load |
| `ers/validate2.py` | independent validator for a day's plan (F1-F8) |
| `ers/experiment.py` | run policies over generated days, paired comparison |
| `models/` | saved Q-tables (`*.json`), their config, training curve and validation results |
| `results/` | validation and evaluation tables (`summary.txt`) and per-day results |
| `tests/test_assignment2.py` | tests of the adaptations and the learner |
