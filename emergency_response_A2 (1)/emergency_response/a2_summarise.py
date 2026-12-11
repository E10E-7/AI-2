"""Assignment 2: combine the per-policy result files of one results folder into one table.

    python a2_summarise.py results/evaluation [--baseline stay]

(a2_evaluate.py can be run in several processes writing to the same folder; this merges them.)
"""
import argparse
import json
from pathlib import Path

from a2_evaluate import table

ORDER = ["stay", "station", "hot", "random"]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--baseline", default="stay")
    a = p.parse_args(argv)
    folder = Path(a.folder)
    results = {}
    files = sorted(folder.glob("*.json"), key=lambda f: (ORDER.index(f.stem) if f.stem in ORDER else 99, f.stem))
    for f in files:
        results[f.stem.replace("q_", "q:", 1) if f.stem.startswith("q_") else f.stem] = json.loads(f.read_text())
    first = next(iter(results.values()))
    days = sorted(r["day"] for r in first)
    text = f"seed={first[0]['seed']} split={first[0]['split']} days={days[0]}..{days[-1]}\n" + table(results, a.baseline)
    (folder / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
