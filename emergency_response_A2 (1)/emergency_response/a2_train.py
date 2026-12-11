"""Assignment 2: train the Q-learning repositioning policy on generated TRAINING days.

    python a2_train.py --seed 42 --train-days 96 --epochs 2 --gamma 0.5 --out models/qtable.json

* Training days: generator seed 42, split 'training', days 0..train_days-1 (fresh generator per day).
* Each epoch visits all training days in a shuffled order (fixed shuffle seed). The incident stream
  does not react to the policy, so a day can be replayed with different exploration.
* epsilon decays linearly from --eps-start to --eps-end over all training days.
* Afterwards the table is saved and evaluated FROZEN on the validation days (to choose settings).
* Training is sequential by nature (every day uses the table updated by the previous day). To use more
  cores, run several configurations/seeds at the same time; --workers only speeds up the validation.
* A learning curve (one line per training day) is written next to the model.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from ers.experiment import CITY, run_day, run_days_parallel, summarise
from ers.qlearning import QLearner
from ers.simulator import World


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-days", type=int, default=96)
    p.add_argument("--val-days", type=int, default=24)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--eps-start", type=float, default=0.3)
    p.add_argument("--eps-end", type=float, default=0.02)
    p.add_argument("--alpha-min", type=float, default=0.02)
    p.add_argument("--agent-seed", type=int, default=0)
    p.add_argument("--out", default="models/qtable.json")
    p.add_argument("--workers", type=int, default=1,
                   help="processes for the frozen VALIDATION only (training itself is sequential)")
    p.add_argument("--snapshot-every", type=int, default=0,
                   help="also save the table every N training days (for a frozen learning curve)")
    a = p.parse_args(argv)

    world = World(CITY)
    agent = QLearner(gamma=a.gamma, epsilon=a.eps_start, alpha_min=a.alpha_min, seed=a.agent_seed)
    order_rng = random.Random(a.agent_seed)
    schedule = []
    for _ in range(a.epochs):
        days = list(range(a.train_days))
        order_rng.shuffle(days)
        schedule += days
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    curve = []
    t0 = time.time()
    for k, day in enumerate(schedule):
        agent.epsilon = a.eps_start + (a.eps_end - a.eps_start) * k / max(1, len(schedule) - 1)
        stats, sim = run_day(world, agent, a.seed, "training", day)
        curve.append({"step": k, "day": day, "epsilon": round(agent.epsilon, 4),
                      "deadline_pct": stats["deadline_pct"], "decisions": stats["decisions"],
                      "q_states": len(agent.q), "updates": agent.updates})
        if a.snapshot_every and (k + 1) % a.snapshot_every == 0:
            agent.save(out.with_name(f"{out.stem}.step{k + 1}.json"))
        print(f"[{k + 1}/{len(schedule)}] day {day:3d} eps={agent.epsilon:.3f} "
              f"deadlines={stats['deadline_pct']:.1f}% decisions={stats['decisions']} "
              f"states={len(agent.q)} ({time.time() - t0:.0f}s)", flush=True)
    agent.save(out)
    config = {**vars(a), "training_seconds": round(time.time() - t0)}
    out.with_suffix(".config.json").write_text(json.dumps(config, indent=1))
    out.with_suffix(".curve.json").write_text(json.dumps(curve, indent=1))

    val = run_days_parallel(f"q:{out}", a.seed, "validation", range(a.val_days), workers=a.workers)
    out.with_suffix(".validation.json").write_text(json.dumps(val, indent=1))
    s = summarise(val)
    print(f"validation (frozen, {a.val_days} days): deadlines {s['deadline_pct'][0]:.2f}% "
          f"critical {s['critical_pct'][0]:.2f}% avg response {s['avg_response'][0]:.0f}s")


if __name__ == "__main__":
    main()
