"""Report Task 1 eval progress to W&B, one run per lane of run_task1_s42.sh.

Each call resumes the lane's run, sets its status, and (with --json) stores one
eval cell's headline numbers in the run summary and uploads the JSON itself, so
progress and results can be read from W&B without logging into the machine.

  uv run python scripts/t1_wandb_log.py --lane A1 --status "eval ppo-clean-s42 @ 2,5"
  uv run python scripts/t1_wandb_log.py --lane A1 --json results/t1_report/ppo-clean-s42_2_5.json
  uv run python scripts/t1_wandb_log.py --lane A1 --status done --file results/t1_report/report.md
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import time
from pathlib import Path

import wandb

PROJECT = "csc413-dual-psm"


def headline(r: dict) -> dict:
  g = lambda d, k: (r.get(d) or {}).get(k)
  return {
    "success": (r.get("rates") or {}).get("success"),
    "collision": r.get("collision_rate"),
    "time_out": (r.get("rates") or {}).get("time_out"),
    "success_time_mean_s": g("success_time_s", "mean"),
    "episode_time_p95_s": g("episode_time_s", "p95"),
    "slips_mean": g("slips_per_episode", "mean"),
  }


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--lane", required=True)
  ap.add_argument("--group", default="task1-report-s42")
  ap.add_argument("--status")
  ap.add_argument("--json", type=Path)
  ap.add_argument("--file", type=Path, action="append", default=[])
  a = ap.parse_args()

  run = wandb.init(project=PROJECT, id=f"{a.group}-{a.lane}", name=f"{a.group}-{a.lane}",
                   group=a.group, job_type="eval", resume="allow",
                   settings=wandb.Settings(console="off", silent=True))
  upd = {"host": socket.gethostname(), "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
  if a.status:
    upd["status"] = a.status
  up = []
  if a.json:
    for k, v in headline(json.loads(a.json.read_text())).items():
      upd[f"cells/{a.json.stem}/{k}"] = v
    d = Path(run.dir) / "cells"
    d.mkdir(exist_ok=True)
    up.append(shutil.copy(a.json, d / a.json.name))
  for f in a.file:
    if f.exists():
      up.append(shutil.copy(f, Path(run.dir) / f.name))
  for p in up:
    run.save(str(p), base_path=run.dir, policy="now")
  run.summary.update(upd)
  run.finish()


if __name__ == "__main__":
  main()
