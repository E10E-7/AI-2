# Defence prep, Assignment 2

Short answers to check yourself. Say them in your own words; don't learn them by heart.

## Adaptations

**How do you handle an incident that needs two skills?**
The CSP value is now a team instead of one responder. I build all *minimal* teams whose skills together
cover the requirement (no member can be dropped), using only the 4 earliest-arriving holders per skill.
Constraint: teams of different incidents share no responder. Team arrival = arrival of the last member,
because work only starts when every skill is on scene. All members stay busy until the work is done.

**Free vs on duty?**
On duty is the roster (known in advance, `[start, end)`), free is the operational state (not on a job).
A responder may only depart while on duty. A job that runs past the shift end is finished (overtime).
An off-duty responder can still be planned *tentatively* for when its next shift starts, from its station.

**Why does a job not get abandoned at shift end?** Leaving a patient halfway is unrealistic; we report
the overtime hours instead (about 10 h per day over 30 responders).

**How do you make sure you don't use future incidents?**
The simulator only receives incidents through `release_until(t)` (polled every second). The planner and
the state features only see `sim.incidents`, which holds released incidents. A test checks that at every
planning moment all known incidents have timestamp ≤ t. The validator checks departure ≥ timestamp.

**Why Dijkstra (uniform-cost) for the travel table and not A*?**
A* is better for one start and one goal. We need the routes from every node to every node; a one-to-all
search has to settle every node anyway, so the heuristic cannot save work. Road beliefs are fixed, so the
table is computed once (0.1 s). A test checks it gives the same costs as A*.

**Why does the CSP matter more now than in Assignment 1?**
Queues are long (often 20–30 pending incidents). Greedy gives the most urgent incident its fastest team,
even if that uses a responder another incident cannot do without. Greedy: 42.6 %, B&B: 55.5 % deadlines
met (3 validation days).

## Q-learning

**What is the learning problem?** Where an idle responder waits: stay, go back to its station, or go to
the district where its kind of incidents were most frequent in the last 30 minutes.

**State, action, reward?** State: 2-hour block, responder type, where it is compared with the hot
district, whether another idle responder of its type already covers it, recent demand level (324
states). Actions: stay / station / hot. Reward: +1 for every job until its next decision where its own
arrival was before the deadline.

**Why not −1 for late?** Then going back to the station and never being dispatched (reward 0) would
look better than helping a little late. The agent would learn to hide.

**Write the update rule.** Q(s,a) ← (1−α)·Q(s,a) + α·(r + γ·max over a' of Q(s',a')). For a terminal s'
(end of shift) the target is just r.

**Why is Q-learning model-free / why not value iteration?** Value iteration needs T(s,a,s') and R. Those
depend on the hidden incident process (not allowed to use). Q-learning only needs samples (s,a,r,s')
from simulated days.

**Off-policy?** It learns the value of the greedy policy (max in the target) while acting ε-greedy.

**Exploration?** ε-greedy, ε from 0.30 down to 0.02 over training. Without exploration an action that
looked bad early is never tried again.

**Learning rate?** α = max(0.02, 1/N(s,a)^0.7): large at first, then smaller, so the estimate becomes an
average of many samples (convergence conditions: explore enough, α decreasing but not too fast).

**What does γ mean here?** How much the responder values jobs after its next decision. γ = 0 would only
look at the next jobs; γ = 0.9 also values being well placed later.

**Why one table for all responders?** More data per state; the type is a state feature. Downside:
independent learners. Each one sees the others as part of the environment, which changes as they learn,
so the Markov assumption is only approximately true.

**What stays fixed during evaluation?** The Q-table (ε = 0, no updates), the city, road beliefs,
roster, planner settings and the days. Only the policy differs between rows of the table.

**Why separate training, validation and evaluation days?** Training days to learn the table,
validation days to choose γ, evaluation days to measure without bias. The validation result (+1.4)
dropped on evaluation days (+0.5): choosing the best of several settings on validation makes that
number optimistic.

**Is the improvement real?** Be honest: on the evaluation days the difference with the baseline
(+0.54 ± 0.61) is about one standard error, the same as the simple HOT rule. Other training seeds gave
−0.24 and +0.30. At lower demand (0.6) repositioning clearly helps (+2 to +3 points). The learned table has small
differences between actions (median 0.2 in well-visited states).

## Why the effect is small (alternative explanations)

* Overload: responders are rarely idle at peak times, so there is little to decide.
* The state does not see the queue or the positions of other responders.
* Local reward vs global objective.
* The 'load' feature was badly scaled: 77 % of decisions fall in its lowest bucket.
* Day-to-day variation (sd about 6 percentage points) is much bigger than the effect.

## Possible changed scenarios: how to adapt

For each: which assumptions stay valid, what data, which components change, how to validate.

* **Responders must return to the station after each job.** Remove the repositioning decision (or keep
  it only for idle time at the station); availability after a job = finish + travel back. Bayes, HMM,
  routes and team CSP unchanged. Validate: F7 must only accept the station as start location.
* **An incident needs two units of the SAME skill.** Skills become a multiset (skill → count); team
  generation must count holders; validator F5 counts too. Needs a count column in the data.
* **Road conditions change during the day.** Beliefs are no longer fixed: update Bayes with new reports
  at time t, HMM predict per time step; the all-pairs table must be recomputed (or switch back to A*
  per query). Repositioning state could include closed areas. Validate by replaying with a road blocked
  at time t and checking no route uses it after that.
* **Breaks inside shifts.** Extra off-duty intervals → same shift logic, more rows; check that a break
  does not interrupt a job (or allow it and report it).
* **Pre-emption: a Critical incident may take a responder from a Low job.** The CSP domain would include
  busy responders with a cost for abandoning their current job; needs a rule for what happens to the
  abandoned incident. Validator must allow a job to be interrupted.
* **More responders / lower demand.** Nothing structural changes; the repositioning decision then
  matters more because responders are idle more often. Retrain the Q-table (state distribution changes).
