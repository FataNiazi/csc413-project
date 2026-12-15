"""Summarise Task 1 evaluation results (results/*.json from eval_planner_task1.py)
into one markdown table: success rate, completion time, arm-contact rate,
closest arm-arm approach, per method and setting, mean +- std over seeds.

  uv run python scripts/summarize_task1.py --out results/task1_summary.md
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

import numpy as np

# Result-file name (without the seed suffix) -> table label, in table order.
GROUPS = [
  ("scripted-task1-fn", "Scripted (demo's hand-picked moves, batched)"),
  ("planner-seq-task1-fn", "Planner, arms one at a time"),
  ("planner-task1-fn", "Planner, overlapped (final)"),
  ("scripted-task1-fn-spawn6", "Scripted, peg jitter +-6 mm"),
  ("planner-task1-fn-spawn6", "Planner, peg jitter +-6 mm"),
  ("scripted-task1-fn-spawn10", "Scripted, peg jitter +-10 mm"),
  ("planner-task1-fn-spawn10", "Planner, peg jitter +-10 mm"),
]


def load(results_dir):
  runs = collections.defaultdict(list)
  for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
    name = os.path.basename(path)[:-5]
    base = re.sub(r"-s\d+$", "", name)
    with open(path) as f:
      try:
        r = json.load(f)
      except json.JSONDecodeError:
        continue
    if "per_episode" in r:
      runs[base].append(r)
  return runs


def stat(vals, fmt="{:.3f}"):
  vals = [v for v in vals if v is not None]
  if not vals:
    return "-"
  if len(vals) == 1:
    return fmt.format(vals[0])
  return f"{fmt.format(np.mean(vals))} +- {fmt.format(np.std(vals))}"


def row(label, rs):
  succ = [r["success_rate"] for r in rs]
  cont = [r["arm_contact_rate"] for r in rs]
  tmean = [r["success_time_s"]["mean"] for r in rs]
  tmed = [r["success_time_s"]["median"] for r in rs]
  clear = [r.get("min_clearance_mm", {}).get("min") for r in rs]
  cmed = [r.get("min_clearance_mm", {}).get("median") for r in rs]
  ms = [r.get("ms_per_step", {}).get("controller") for r in rs]
  n = sum(r["episodes"] for r in rs)
  return (f"| {label} | {len(rs)} x {rs[0]['episodes']} | {stat(succ)} | {stat(tmean, '{:.2f}')} s | "
          f"{stat(tmed, '{:.2f}')} s | {stat(cont)} | {stat(clear, '{:.1f}')} mm | {stat(cmed, '{:.1f}')} mm | "
          f"{stat(ms, '{:.0f}')} ms |"), n


def failures(rs):
  c = collections.Counter()
  for r in rs:
    for e in r["per_episode"]:
      if e["reason"] != "success":
        c[f"{e['reason']} in {e.get('stage', '?')}"] += 1
  return c


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--results", default="results")
  ap.add_argument("--out", default=None)
  args = ap.parse_args()
  runs = load(args.results)
  lines = ["| Method | Seeds x episodes | Success rate | Completion time, mean | Completion time, median "
           "| Arm-contact rate | Closest arm-arm approach (worst episode) | Closest approach (median episode) "
           "| Controller time / step (256 envs) |",
           "|---|---|---|---|---|---|---|---|---|"]
  fail_lines = []
  for base, label in GROUPS:
    if base not in runs:
      continue
    line, n = row(label, runs[base])
    lines.append(line)
    f = failures(runs[base])
    if f:
      fail_lines.append(f"- {label} ({sum(f.values())} of {n}): " +
                        ", ".join(f"{v} {k}" for k, v in f.most_common()))
  text = "\n".join(lines)
  if fail_lines:
    text += "\n\nFailed episodes, by how they ended and where:\n\n" + "\n".join(fail_lines)
  print(text)
  if args.out:
    with open(args.out, "w") as f:
      f.write(text + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
  main()
