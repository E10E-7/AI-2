# Design, assumptions and findings

This file is the working basis for the report and the defence. Every choice below is a choice,
not a fact: be ready to say why, and what the alternative would have been.

## 1. Pipeline

```
road_reports + CPTs ──► Bayes (per directed road) ──┐
observed_traffic + HMM ──► filter + 1-step predict ─┴─► edge cost ──► A* ──► routes
incidents (revealed over time) + responders ──────────────────────────► CSP at every event ──► plan.json
                                                                             │
                                          validator (E1–E9) + statistics + Monte Carlo replay
```

## 2. Components

**Bayesian network** (`bayes.py`). Weather → Status → Reports. For a road with reports, its weather
is observed, so we condition on it and multiply in one likelihood per report:
P(S | w, r₁..rₖ) ∝ P(S | w) · Π P(rᵢ | S). For roads without reports, weather is unknown, so we
marginalise over `weather_prior`. Assumption: reports are conditionally independent given the true
status. Example (N5→N16, Rain, Citizen=Blocked, Police=Blocked, Sensor=Congested):
P(Blocked) ≈ 0.53, P(Congested) ≈ 0.46. The sensor's "Congested" almost cancels two "Blocked" reports
because P(sensor says Congested | Blocked) is only 0.07.

**HMM** (`hmm.py`). Forward algorithm (filtering) over the 10 historic observations of a directed road,
then one prediction step to reach "now" (t = 0). We use filtering, not Viterbi: we need the
distribution of the *current* state, not the most likely past sequence. Viterbi is implemented and
tested for comparison. Roads without observations use the stationary distribution of the transition
matrix (the long-run average). `observation_nr` is not a time, so we cannot predict traffic at later
simulation times; traffic is assumed constant during the run.

**Edge cost** (`roads.py`). Roads with P(Blocked) > 0.5 are excluded. Otherwise
cost = base_time · E[status multiplier | passable] · E[traffic multiplier] · (1 + 1.0 · P(Blocked)).
Traffic multipliers (Low 1.0, Medium 1.2, High 1.5) are our assumption. The risk term makes the route
choice risk-averse; arrival times are estimated without it.

**A\*** (`search.py`). h(n) = scale · euclid(n, goal) / v_max, with scale = min over roads of
distance / euclid. That makes h admissible and consistent even if coordinates are not true positions
(scenario1: scale = 1.116, so coordinates are consistent). Tested against Dijkstra on all node pairs.

**CSP allocation** (`allocation.py`). Variables are pending incidents. Domains contain capable responders
with a usable route, plus None. Constraint: each responder serves at most one incident per round.
Objective: priority-weighted response time, plus large penalties for lateness and for leaving an
incident unassigned. Solved by branch & bound with MRV, forward checking and a relaxation lower bound,
seeded with a greedy solution. Proven optimal against brute force on 40 random instances.

**Online dispatcher** (`dispatcher.py`). Events are incident arrivals and moments a responder becomes
free. At each event the CSP is solved over *all* responders, with busy ones starting when they are
free. Only assignments that can start *now* are committed; the rest are tentative and re-decided at
the next event. This lets the system "wait for a closer responder" without ever committing to
information it does not have yet.

## 3. Assumptions (document in report)

1. Responders stay at the incident location after finishing (no return to base or hospital).
2. A dispatch is never cancelled or re-routed (no pre-emption).
3. Road beliefs are computed once at t = 0 and stay fixed.
4. Status and traffic multiply independently, which can double count on Congested roads.
5. Reports are conditionally independent given status; u→v and v→u are independent roads.
6. One responder per incident; late service is better than no service.
7. Response time = expected arrival − incident timestamp (includes waiting), in seconds. Averaged over
   handled incidents. Deadline % uses ALL incidents as denominator (unhandled = missed).

## 4. Results (default settings, `python run.py scenarios/scenarioN`)

| scenario | city | incidents / responders | handled | responders used | avg response | deadlines met | MC deadlines met | valid |
|---|---|---|---|---|---|---|---|---|
| 1 | 5 nodes | 7 / 4 (R4 busy 10 s) | 7 | 4 | 111.1 s | 42.9 % | ~40 % | yes |
| 2 | 12 nodes, splits in two | 12 / 10 | 12 | 8 | 41.1 s | 33.3 % | ~44 % | yes |
| 3 | 26 nodes | 20 / 10 | 20 | 8 | 1548.9 s | 45.0 % | ~35 % | yes |

MC = plan replayed in 1000–2000 worlds sampled from the beliefs (fixed plan, no re-routing).

**Reference value.** `experiments.py` also prints how many incidents a responder could reach in time
if it left its *start* location for that incident only (scenario 1: 85.7 %, 2: 33.3 %, 3: 60.0 %).
This is a true bound only for incidents at t = 0. For later incidents the real plan can do better,
because responders reposition: with multipliers 1.0 in scenario 2 the plan meets 91.7 % against a
reference of 83.3 %. Still, for t = 0 incidents it proves some misses are forced: in scenario 3, I3–I5
(all at t = 0) cannot be reached in time by anyone under expected travel times.

**Ablation** (planned / Monte Carlo deadline %, all plans evaluated with the same model and worlds):

| variant | scenario 1 | scenario 2 | scenario 3 |
|---|---|---|---|
| full system | 42.9 / 39.4 | 33.3 / 44.0 | 45.0 / 35.4 |
| greedy allocation | identical | identical | identical |
| naive routing (ignore Bayes/HMM) | 85.7 / 23.7, **invalid** | 41.7 / 38.8, **invalid** | 45.0 / 32.5, **invalid** |
| risk weight 0 or 3 | identical | identical | ≈ identical |
| block threshold 0.8 | identical | identical | 50.0 / 36.8 |

**Sensitivity to our traffic multipliers** (Low/Medium/High; plan and evaluation use the same values):

| multipliers | scenario 1 plan / MC | scenario 2 plan / MC | scenario 3 plan / MC |
|---|---|---|---|
| 1.0 / 1.0 / 1.0 | 85.7 / 50.8 | 91.7 / 82.5 | 65.0 / 45.6 |
| 1.0 / 1.1 / 1.25 | 85.7 / 45.1 | 83.3 / 57.2 | 50.0 / 39.5 |
| **1.0 / 1.2 / 1.5 (default)** | 42.9 / 39.4 | 33.3 / 44.0 | 45.0 / 35.4 |
| 1.0 / 1.5 / 2.0 | 28.6 / 19.5 | 16.7 / 27.3 | 30.0 / 26.4 |

## 5. Findings to discuss honestly

* **The headline number depends mostly on an assumption we made.** The traffic multipliers are not
  prescribed, and changing them moves scenario 2 from 16.7 % to 91.7 % deadlines met. Many misses are
  by 1–7 s. Report deadline % *together with* the multipliers used, never alone.
* **Expected arrival ≤ deadline is the wrong criterion near the boundary.** In scenario 2 the Monte Carlo
  rate (44 %) is *higher* than planned (33 %): the expected time includes a chance of congestion, but in
  many sampled worlds the road is simply Open and the responder makes it. A better objective is
  P(arrival ≤ deadline), which the Monte Carlo machinery could estimate per option.
* **Naive routing looks great on paper and fails in reality.** In scenario 1 it *plans* 85.7 % because it
  drives over H1→N3 (P(Blocked) = 0.998), but achieves 23.7 % in sampled worlds and is invalid under
  realistic timing (E9). This is the clearest evidence that the Bayesian component matters.
* **Disconnected city (scenario 2).** N1↔N2 is the only link between two halves and has P(Blocked) = 0.83.
  A* returns no path, so cross-city responders are simply not in the CSP domains; the plan still covers
  all 12 incidents because each half has suitable responders. If a capability existed only on the other
  side, the incident would stay unhandled. That is correct under our threshold, but a human dispatcher
  might prefer to gamble on the 17 % chance the road is passable.
* **Rolling horizon in action (scenario 2, t = 0).** I2 needs Traffic control; the only reachable police
  unit R10 is assigned to I3 at its own location. I2 stays unassigned (tentative None) and R10 is sent
  at t = 10 when it is free. Limitation: the CSP gives each responder one incident per round, so it
  cannot plan "R10 does I3, then I2" explicitly; the next event repairs this.
* **CSP equals greedy on all three scenarios.** Few incidents are pending at once, and the greedy
  incumbent usually already equals the relaxation bound (decision log: csp_nodes = 1, max 8).
  `test_csp_beats_greedy_on_constructed_case` shows where the CSP does matter.
* **The risk weight does nothing on the small graphs.** There are too few alternative routes for a
  penalty to change the choice. The hard threshold matters more: in scenario 3, excluding N5→N16
  (P(Blocked) = 0.53) forces a long detour and threshold 0.8 does better.
* **The prior dominates on unreported roads.** P(Blocked) = 0.135 because the prior includes a 20 % chance
  of Storm. Long routes in scenario 3 almost surely hit *some* blocked road in Monte Carlo (only ~4 % of
  worlds are fully passable).
* **Bugs found during development.** (1) The validator caught start times rounded to 3 decimals, which
  made responders depart ~0.0005 s before being free (E9); fixed. (2) The LLM's first "upper bound" on
  deadlines was wrong because it ignored responder repositioning; scenario 2 disproved it and it was
  renamed to a reference value.

## 6. Improvements, with how to check them

1. Optimise P(arrival ≤ deadline) instead of expected arrival, estimated by sampling. Check: MC deadline %.
2. Replace the threshold with expected cost including recourse. Check: MC deadline % vs the threshold
   variants.
3. Online re-planning when a responder discovers a blocked road. Check: MC with re-routing vs fixed plan.
4. Infer the city weather from reports for unreported roads. Check: sensitivity of plan and MC results.
5. Allow multi-step lookahead (assign a responder a sequence of incidents). Check: scenarios with bursts
   of incidents, compare with brute force on small cases.

## 7. Likely defence questions

* Why filtering and not Viterbi? Why one prediction step?
* Is your heuristic admissible? What happens if coordinates are wrong?
* Show the posterior for N5→N16 by hand. What if the sensor had said Blocked?
* Why is a late assignment better than none? What would change if deadlines were hard?
* Why does the CSP never beat greedy here? When would it?
* What does "commit only what starts now" buy you? What does it cost?
* Which assumption, if wrong, would change your results the most?
