"""Collect every Task 1 result into the report tables, and list what is still
missing: training runs to launch and evals to run (with ready-to-run scripts).

Experiments (every method tested at every TEST_NOISE level):
  exp1  trained WITHOUT noise              planner, PPO, hybrid a=0.25 / 0.5 / 1.0
  exp2  trained WITH 2 mm / 5 deg noise    same (the planner has no training: its row is exp1's)
  h4    (--h4) training-noise sweep 0 / 1,2.5 / 2,5 for PPO and the hybrids, for
        "training with noise has diminishing returns"

Reported per cell: success %, collision % (episodes ending in arm-arm contact),
time to success mean / median / p95, slips per episode mean / median / p95, plus
lost / timeout / handoff. Seed groups: success and collision as mean +- std over
seeds, the rest averaged over seeds.

Eval files (written by scripts/eval_task1_report.py) live in one folder:
  <method>-<train>-s<seed>_<pos>_<yaw>.json    e.g. hyb05-clean-s42_2_5.json
  planner_<pos>_<yaw>.json
--legacy DIR also reads the older eval_task1.py files (results/noise_matrix):
they give success / collision / time but no slips or p95, so those cells are
marked and listed for re-evaluation.

From code/:

  uv run python scripts/collect_task1_report.py results/t1_report \\
      --legacy results/noise_matrix --seeds 42 --shards 4 [--wandb] [--h4]

Writes into the results folder: report.md, cells.csv, exp*_noise.png,
todo.md and todo_evals_<k>.sh (one per shard; run each in its own tmux,
already-finished cells are skipped, so a shard can be restarted).
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
from pathlib import Path

PROJECT = "csc413-dual-psm"
TEST_NOISE = [(0.0, 0.0), (0.5, 1.25), (1.0, 2.5), (2.0, 5.0), (4.0, 10.0)]
EVAL_SEED = 1             # env seed for every eval: same initial scenes for every method
EVAL_ARGS = "--num-envs 256 --episodes 1024"

# method: (label, alpha or None for PPO)
METHODS = {
  "planner": ("Planner only", 0.0),
  "ppo": ("PPO", None),
  "hyb025": ("Hybrid α=0.25", 0.25),
  "hyb05": ("Hybrid α=0.5", 0.5),
  "hyb10": ("Hybrid α=1.0", 1.0),
}
TRAINED = ["ppo", "hyb025", "hyb05", "hyb10"]
TRAIN = {"clean": ("trained without noise", None),
         "n1_2.5": ("trained with 1 mm / 2.5°", "1,2.5"),
         "n2_5": ("trained with 2 mm / 5°", "2,5")}
COLORS = {"planner": "#257de0", "ppo": "#f47230", "hyb025": "#00b894", "hyb05": "#f2a600",
          "hyb10": "#ee7fac"}
MARKERS = {"planner": "o", "ppo": "s", "hyb025": "^", "hyb05": "D", "hyb10": "v"}

# Training runs already on wandb: (method, train, seed) -> (run id, checkpoint file).
KNOWN = {
  ("ppo", "clean", 42): ("xyh5dx7r", "model_5999.pt"),
  ("ppo", "clean", 43): ("ytueo24l", "model_5999.pt"),
  ("ppo", "clean", 44): ("b766t1kn", "model_5999.pt"),
  ("ppo", "clean", 45): ("jysv70jw", "model_5999.pt"),
  ("ppo", "n2_5", 42): ("yaawjpdq", "model_5999.pt"),
  # 6000-iteration run; model_1500 matches the 1500-iteration budget of the other hybrids
  ("hyb025", "clean", 42): ("2i2o3swl", "model_1500.pt"),
  ("hyb025", "n2_5", 42): ("5vdwu3b5", "model_1499.pt"),
  ("hyb05", "clean", 42): ("s6c9wrd2", "model_1499.pt"),
  ("hyb05", "n2_5", 42): ("wzib2he1", "model_1499.pt"),
  ("hyb10", "clean", 42): ("em4ew2qg", "model_1499.pt"),
  ("hyb10", "n2_5", 42): ("kstnh1xv", "model_1499.pt"),
}
# Rough wall time per run on an RTX 4080 (from the runs above).
TRAIN_H = {"ppo": 3.5, "hyb025": 5.0, "hyb05": 6.5, "hyb10": 4.0}
EVAL_MIN = {"ppo": 8, "planner": 20, "hyb025": 20, "hyb05": 20, "hyb10": 20}


def ntag(nz):
  return f"{nz[0]:g}_{nz[1]:g}"


def nlabel(nz):
  return "none" if nz == (0.0, 0.0) else f"{nz[0]:g} mm / {nz[1]:g}°"


def cell_name(m, tr, seed):
  return "planner" if m == "planner" else f"{m}-{tr}-s{seed}"


def run_name(m, tr, seed):
  noise = "" if tr == "clean" else "-noise" + TRAIN[tr][1].replace(",", "-")
  if m == "ppo":
    return (f"ppo-task1staged-v11-s{seed}-hn" if tr == "clean"
            else f"ppo-task1noisy{noise}-s{seed}-hn")
  return f"ppo-task1hybrid-residual-a{m[3:]}{noise}-s{seed}-hn"


def train_cmd(m, tr, seed):
  env = "" if tr == "clean" else f"T1_RING_NOISE={TRAIN[tr][1]} "
  if m == "ppo":
    task = "DualArm-Task1-Staged" if tr == "clean" else "DualArm-Task1-Noisy"
    extra = ""
  else:
    env = f"HYB_ALPHA={METHODS[m][1]} " + env
    task, extra = "DualArm-Task1-Hybrid", " --agent.max-iterations 1500"
  return (f"{env}MUJOCO_GL=egl uv run train {task} --env.scene.num-envs 1024 --agent.seed {seed}"
          f"{extra} --agent.run-name {run_name(m, tr, seed)}")


# --- loading -------------------------------------------------------------------------

FILE = re.compile(r"^(?P<pol>.+)_(?P<pos>[0-9.]+)_(?P<yaw>[0-9.]+)\.json$")
POL = re.compile(r"^(?P<m>planner|ppo|hyb\d+)(?:-(?P<tr>clean|n[0-9.]+_[0-9.]+))?(?:-s(?P<seed>\d+))?$")


def read_dir(d: Path, legacy: bool):
  out = {}
  for p in sorted(d.glob("*.json")):
    fm = FILE.match(p.name)
    pm = POL.match(fm["pol"]) if fm else None
    if not pm:
      continue
    m = pm["m"]
    tr = None if m == "planner" else (pm["tr"] or "clean")
    seed = None if m == "planner" else int(pm["seed"] or 42)
    r = json.loads(p.read_text())
    R = r.get("rates", {})
    st = r.get("success_time_s") or {}
    sl = r.get("slips_per_episode") or {}
    out[(m, tr, seed, (float(fm["pos"]), float(fm["yaw"])))] = {
      "file": str(p), "legacy": legacy or "slips_per_episode" not in r,
      "episodes": r.get("episodes"),
      "success": R.get("success", r.get("success_rate")),
      "collision": r.get("collision_rate", R.get("arm_contact", r.get("arm_contact_rate"))),
      "lost": R.get("lost"), "time_out": R.get("time_out"), "handoff": r.get("handoff_rate"),
      "t_mean": st.get("mean"), "t_median": st.get("median"), "t_p95": st.get("p95"),
      "slip_mean": sl.get("mean"), "slip_median": sl.get("median"), "slip_p95": sl.get("p95"),
      "slip_ep_rate": r.get("slip_episode_rate"),
    }
  return out


def norm_name(n: str) -> str:
  """Run name without the date prefix and the trainer's initials suffix (-hn, -as, ...),
  so a run counts whoever launched it."""
  n = re.sub(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", "", n)
  return re.sub(r"-[a-z]{2}$", "", n)


def wandb_runs():
  """{normalised run name: (id, state, last iteration)} for the project; a finished
  run wins over a crashed or running one with the same name."""
  import os

  import wandb
  api = wandb.Api(timeout=120)
  entity = os.environ.get("WANDB_ENTITY") or api.default_entity
  out = {}
  for r in api.runs(f"{entity}/{PROJECT}", per_page=200):
    args = (r.metadata or {}).get("args") or []
    names = [r.name] + [args[i + 1] for i, a in enumerate(args[:-1]) if a == "--agent.run-name"]
    for n in {norm_name(x) for x in names}:
      if n not in out or r.state == "finished":
        out[n] = (r.id, r.state, r.summary.get("_step"))
  return out


# --- tables --------------------------------------------------------------------------

def agg(cells, key):
  v = [c[key] for c in cells if c.get(key) is not None]
  if not v:
    return None, None
  mu = sum(v) / len(v)
  sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else None
  return mu, sd


def wilson(p, n, z=1.96):
  if not n or p is None:
    return None
  return z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


def fpct(cells, key):
  mu, sd = agg(cells, key)
  if mu is None:
    return "–"
  if sd is not None:
    return f"{100 * mu:.1f} ± {100 * sd:.1f}"
  ci = wilson(mu, cells[0].get("episodes"))
  return f"{100 * mu:.1f}" + (f" (±{100 * ci:.1f})" if ci is not None else "")


def fnum(cells, key, nd=1):
  mu, _ = agg(cells, key)
  return "–" if mu is None else f"{mu:.{nd}f}"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("dir", type=Path, help="folder with eval_task1_report.py JSONs (created if missing)")
  ap.add_argument("--legacy", type=Path, default=None, help="older eval_task1.py JSONs")
  ap.add_argument("--seeds", default="42", help="training seeds expected per trained method")
  ap.add_argument("--shards", type=int, default=4, help="number of todo_evals_<k>.sh scripts")
  ap.add_argument("--wandb", action="store_true", help="look up finished training runs on wandb")
  ap.add_argument("--h4", action="store_true", help="also expect the training-noise sweep")
  a = ap.parse_args()
  seeds = [int(s) for s in a.seeds.split(",")]
  a.dir.mkdir(parents=True, exist_ok=True)

  res = read_dir(a.legacy, legacy=True) if a.legacy and a.legacy.is_dir() else {}
  res.update(read_dir(a.dir, legacy=False))      # new files win
  runs = dict(KNOWN)
  wb = {}
  if a.wandb:
    wb = wandb_runs()
    for m in TRAINED:
      for tr in TRAIN:
        for s in seeds:
          hit = wb.get(norm_name(run_name(m, tr, s)))
          if (m, tr, s) not in runs and hit and hit[1] == "finished":
            ck = "model_5999.pt" if m == "ppo" else "model_1499.pt"
            runs[(m, tr, s)] = (hit[0], ck)

  exps = [("exp1", "Exp 1: trained without noise, tested with noise", ["clean"]),
          ("exp2", "Exp 2: trained with 2 mm / 5° noise, tested with noise", ["n2_5"])]
  if a.h4:
    exps.append(("h4", "H4: training-noise sweep (does more training noise keep helping?)",
                 ["clean", "n1_2.5", "n2_5"]))

  # Expected cells -> status.
  expected = []      # (exp, method, train, seed, noise)
  for ex, _, trs in exps:
    for m in METHODS:
      for tr in trs:
        if m == "planner":
          if tr == trs[0]:
            expected.append((ex, m, None, None, None))
          continue
        for s in seeds:
          expected.append((ex, m, tr, s, None))
  status = {}        # (m, tr, seed, nz) -> ok | legacy | eval | train
  need_train = {}
  for ex, m, tr, s, _ in expected:
    for nz in TEST_NOISE:
      k = (m, tr, s, nz)
      if k in status:
        continue
      r = res.get(k)
      if r and not r["legacy"]:
        status[k] = "ok"
      elif m != "planner" and (m, tr, s) not in runs:
        status[k] = "train"
        need_train[(m, tr, s)] = True
      else:
        status[k] = "legacy" if r else "eval"

  # --- report.md ---
  L = ["# Task 1 results", "",
       f"Eval: deterministic policy, {EVAL_ARGS.split()[-1]} episodes per cell, env seed {EVAL_SEED}. "
       "Single runs: success/collision with a 95% Wilson interval; seed groups: mean ± std over seeds.",
       "Collision = episode ended by arm-arm contact. Time = time to success (successful episodes). "
       "Slips = ring leaving a closed jaw (see eval_task1_report.py).",
       "† = older eval file (no slips / p95), re-run listed in todo.md.", ""]
  rows_csv = []
  for ex, title, trs in exps:
    L += [f"## {title}", ""]
    for key, name in (("success", "Success %"), ("collision", "Collision %")):
      L += [f"**{name}**", "", "| Policy | " + " | ".join(nlabel(n) for n in TEST_NOISE) + " |",
            "|---|" + "---|" * len(TEST_NOISE)]
      for m in METHODS:
        for tr in ([None] if m == "planner" else trs):
          if m == "planner" and ex != "exp1" and ex != "h4":
            label = METHODS[m][0] + " (no training; same as Exp 1)"
          else:
            label = METHODS[m][0] + ("" if tr is None or len(trs) == 1 else f", {TRAIN[tr][0]}")
          row = []
          for nz in TEST_NOISE:
            cs = [res[(m, tr, s, nz)] for s in ([None] if m == "planner" else seeds)
                  if (m, tr, s, nz) in res]
            row.append(fpct(cs, key) + ("†" if cs and any(c["legacy"] for c in cs) else ""))
          L.append(f"| {label} | " + " | ".join(row) + " |")
      L.append("")
    L += ["**Every metric**", "",
          "| Policy | Test noise | Success % | Collision % | Time mean / median / p95 (s) | "
          "Slips/ep mean / median / p95 | Episodes with a slip % | Lost % | Timeout % | Handoff % | seeds |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
      for tr in ([None] if m == "planner" else trs):
        label = METHODS[m][0] + ("" if tr is None else f", {TRAIN[tr][0]}")
        for nz in TEST_NOISE:
          ss = [None] if m == "planner" else seeds
          cs = [res[(m, tr, s, nz)] for s in ss if (m, tr, s, nz) in res]
          if not cs:
            continue
          leg = "†" if any(c["legacy"] for c in cs) else ""
          L.append(f"| {label}{leg} | {nlabel(nz)} | {fpct(cs, 'success')} | {fpct(cs, 'collision')} | "
                   f"{fnum(cs, 't_mean')} / {fnum(cs, 't_median')} / {fnum(cs, 't_p95')} | "
                   f"{fnum(cs, 'slip_mean', 2)} / {fnum(cs, 'slip_median', 1)} / {fnum(cs, 'slip_p95', 1)} | "
                   f"{fpct(cs, 'slip_ep_rate')} | {fpct(cs, 'lost')} | {fpct(cs, 'time_out')} | "
                   f"{fpct(cs, 'handoff')} | {len(cs)} |")
          if ex == exps[0][0] or m != "planner":
            for c, s in zip(cs, [s for s in ss if (m, tr, s, nz) in res]):
              rows_csv.append({"experiment": ex, "method": m, "train": tr or "", "seed": s or "",
                               "noise_pos_mm": nz[0], "noise_yaw_deg": nz[1],
                               **{k: v for k, v in c.items()}})
    L.append("")
  (a.dir / "report.md").write_text("\n".join(L) + "\n")
  if rows_csv:
    with open(a.dir / "cells.csv", "w", newline="") as f:
      w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
      w.writeheader()
      w.writerows(rows_csv)
  print("\n".join(L))

  # --- figures ---
  try:
    plot(a.dir, exps, res, seeds)
  except ImportError as e:
    print(f"(no figures: {e})")

  # --- todo ---
  T = ["# Task 1: what is still missing", ""]
  cnt = collections.Counter(status.values())
  T.append(f"Cells: {cnt['ok']} done, {cnt['legacy']} old-format (re-eval for slips/p95), "
           f"{cnt['eval']} not evaluated, {cnt['train']} waiting on a training run.")
  T += ["", "## Training runs to launch", ""]
  if need_train:
    T.append("Each in its own tmux on a free GPU, from code/ with the "
             "simulator package installed. Hybrids use ~5 GB, PPO a little less.")
    T.append("")
    for (m, tr, s) in need_train:
      hit = wb.get(norm_name(run_name(m, tr, s)))
      note = f"  # on wandb: {hit[0]} {hit[1]} at iter {hit[2]}" if hit else ""
      T.append(f"- {METHODS[m][0]}, {TRAIN[tr][0]}, seed {s} (~{TRAIN_H[m]} h){note}")
      T.append(f"  ```\n  {train_cmd(m, tr, s)}\n  ```")
    T.append("")
    T.append("After they finish: re-run this script with --wandb to pick them up.")
  else:
    T.append("None.")
  jobs = []
  for (m, tr, s, nz), st in status.items():
    if st in ("eval", "legacy"):
      jobs.append((m, tr, s, nz))
  jobs.sort(key=lambda j: (0 if j[1] in (None, "clean") else 1, j[0], j[2] or 0, j[3]))
  T += ["", "## Evals to run", ""]
  if jobs:
    k = max(1, min(a.shards, len(jobs)))
    shards = [[] for _ in range(k)]
    load = [0] * k
    for j in jobs:                      # greedy: next job to the least-loaded shard
      i = load.index(min(load))
      shards[i].append(j)
      load[i] += EVAL_MIN[j[0]]
    for i, sh in enumerate(shards, 1):
      p = a.dir / f"todo_evals_{i}.sh"
      p.write_text(shard_script(sh, a.dir, runs))
      p.chmod(0o755)
      T.append(f"- `bash {p}`  ({len(sh)} cells, ~{load[i - 1] / 60:.1f} h alone; "
               f"slower when shards share a GPU)")
    T += ["", "Run each in its own tmux (one GPU fits ~3–4; the home dir is shared, so shards can also "
          "go to a second free machine). Finished cells are skipped, so a shard can be restarted.", "",
          "Cells:"]
    for m, tr, s, nz in jobs:
      T.append(f"- {cell_name(m, tr, s)} @ {nlabel(nz)} ({status[(m, tr, s, nz)]})")
  else:
    T.append("None.")
  for old in a.dir.glob("todo_evals_*.sh"):
    if not jobs or int(old.stem.rsplit("_", 1)[1]) > len(shards):
      old.unlink()
  (a.dir / "todo.md").write_text("\n".join(T) + "\n")
  print("\n" + "\n".join(T))


def shard_script(jobs, out_dir: Path, runs) -> str:
  S = ["#!/usr/bin/env bash",
       "# Generated by scripts/collect_task1_report.py. Finished cells are skipped.",
       'cd "$(dirname "$0")" && O=$(pwd) && cd "$(git rev-parse --show-toplevel)/code" || exit 1',
       "ck() {  # wandb run id, checkpoint file -> local path (downloaded once)",
       '  local d=logs/wandb_ckpts/$1',
       '  [ -f "$d/$2" ] || uv run python -c "import os, wandb; a=wandb.Api(); '
       "e=os.environ.get('WANDB_ENTITY') or a.default_entity; "
       f"a.run(e + '/{PROJECT}/$1').file('$2').download(root='$d', replace=True)\" >&2",
       '  echo "$d/$2"',
       "}", ""]
  n = len(jobs)
  for i, (m, tr, s, nz) in enumerate(jobs, 1):
    out = f"$O/{cell_name(m, tr, s)}_{ntag(nz)}.json"
    noise = f"{nz[0]:g},{nz[1]:g}"
    if m == "planner":
      rid, ck = runs[("hyb025", "clean", 42)]
      env, task = "HYB_ALPHA=0", "DualArm-Task1-Hybrid"
    elif m == "ppo":
      rid, ck = runs[(m, tr, s)]
      env, task = "", "DualArm-Task1-Noisy"
    else:
      rid, ck = runs[(m, tr, s)]
      env, task = f"HYB_ALPHA={METHODS[m][1]}", "DualArm-Task1-Hybrid"
    S.append(f'echo "=== [{i}/{n}] {cell_name(m, tr, s)} @ {noise} ==="')
    S.append(f'[ -f "{out}" ] || {{ C=$(ck {rid} {ck}) && T1_RING_NOISE={noise} {env} uv run python '
             f'scripts/eval_task1_report.py --task {task} --checkpoint "$C" {EVAL_ARGS} '
             f'--seed {EVAL_SEED} --out "{out}"; }}')
  S.append('echo "=== shard done ==="')
  return "\n".join(S) + "\n"


def plot(out: Path, exps, res, seeds):
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  for ex, title, trs in exps:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200)
    any_line = False
    for ax, key, yl in ((axes[0], "success", "Success rate (%)"),
                        (axes[1], "collision", "Collision rate (%)")):
      for m in METHODS:
        for j, tr in enumerate([None] if m == "planner" else trs):
          xs, mu, lo, hi = [], [], [], []
          for x, nz in enumerate(TEST_NOISE):
            v = [res[(m, tr, s, nz)][key] for s in ([None] if m == "planner" else seeds)
                 if (m, tr, s, nz) in res and res[(m, tr, s, nz)][key] is not None]
            if v:
              xs.append(x)
              mu.append(100 * sum(v) / len(v))
              lo.append(100 * min(v))
              hi.append(100 * max(v))
          if not xs:
            continue
          any_line = True
          lab = METHODS[m][0] + ("" if tr is None or len(trs) == 1 else f", {TRAIN[tr][0]}")
          ls = ["-", "--", ":"][j % 3] if len(trs) > 1 else "-"
          ax.plot(xs, mu, color=COLORS[m], lw=2, ls=ls, marker=MARKERS[m], ms=6, mec="white",
                  mew=1.2, label=lab, zorder=3)
          if len(seeds) > 1 and m != "planner":
            ax.fill_between(xs, lo, hi, color=COLORS[m], alpha=0.15, lw=0, zorder=2)
      ax.set_xticks(range(len(TEST_NOISE)), [nlabel(n) for n in TEST_NOISE], fontsize=8)
      ax.set_xlabel("Ring-pose noise at test time (σ position / σ yaw)")
      ax.set_ylabel(yl)
      ax.grid(axis="y", color="#e6e6e6", lw=0.8)
      ax.set_axisbelow(True)
      for s in ("top", "right"):
        ax.spines[s].set_visible(False)
      for s in ("left", "bottom"):
        ax.spines[s].set_color("#9c9c9c")
      ax.tick_params(colors="#555555")
    axes[0].set_ylim(-2, 102)
    if not any_line:
      plt.close(fig)
      continue
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, loc="lower center", ncol=min(5, len(lab)))
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.1 if len(lab) <= 5 else 0.16, 1, 1))
    fig.savefig(out / f"{ex}_noise.png")
    plt.close(fig)
    print(f"wrote {out / f'{ex}_noise.png'}")


if __name__ == "__main__":
  main()
