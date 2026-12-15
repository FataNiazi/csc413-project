"""Evaluate a no-RL controller on Task 1 exactly as eval_task1_report.py evaluates PPO.

Same env (`DualArm-Task1-Staged`: 40 s episodes, ends on success,
ring lost, or ANY arm-arm contact), same episode labels

  arm_contact > lost > success > time_out

same completion time (steps to the ending x 0.02 s), same per-link-pair
breakdown of every arm-arm contact (eval_task1_report.ContactFlagger), and the same
equal-episodes-per-env counting. Every reset draws a new random start (ring
pose on the post, peg and goal jitter), so N episodes are N random starts.

On top of that, per episode: the highest stage the staged reward saw (phi_max;
the stage table is in dual_task1_staged.py) and where the controller's own
script was when the episode ended, so failures can be localised.

Controllers:
  scripted   the scripted demo's hand-picked moves, batched
             (planner.task1_scripted)
  planner    planned grasp side, task points, collision-free moves and standby
             spots, sequential arms (planner.task1_planner)

From code/ (with the simulator package installed; see README):

  uv run python scripts/eval_planner_task1.py --controller scripted \\
    --num-envs 256 --episodes 1024 --run-name scripted-task1-fn
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import math
import os
import sys
import time

os.environ.setdefault("DUAL_PSM_LAYOUT", "side")
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_task1_report import PRIORITY, ContactFlagger  # noqa: E402

# Bands of the staged potential PHI: the stage an episode got to.
PHI_BANDS = ((0.0, "arm 1 reach / grasp"), (1.0, "arm 1 lift"), (7.0, "arm 1 carry"),
             (10.0, "arm 1 set down / release"), (14.0, "arm 2 reach / grasp"),
             (15.0, "arm 2 lift"), (21.0, "arm 2 carry to peg"), (25.0, "arm 2 insert"),
             (29.0, "seated, not released"))


def phi_band(phi: float) -> str:
  name = PHI_BANDS[0][1]
  for lo, nm in PHI_BANDS:
    if phi >= lo - 1e-3:
      name = nm
  return name


def parse():
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--controller", default="scripted", choices=["scripted", "planner"])
  ap.add_argument("--task", default="DualArm-Task1-Staged")
  ap.add_argument("--num-envs", type=int, default=256)
  ap.add_argument("--episodes", type=int, default=1024,
                  help="total; rounded up to a whole number per env")
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--episode-s", type=float, default=None,
                  help="override the task's episode length (default: the task's own, 40 s)")
  ap.add_argument("--clip-actions", action=argparse.BooleanOptionalAction, default=True,
                  help="clip actions to [-1, 1] like the PPO actor (the demo does not)")
  ap.add_argument("--trace", action="store_true", help="print env 0's stage changes")
  ap.add_argument("--spawn-half-mm", type=float, default=None,
                  help="peg position jitter half-width (PEG_SPAWN_HALF_M; the task's default is 2 mm)")
  ap.add_argument("--clearance", action=argparse.BooleanOptionalAction, default=True,
                  help="track each episode's closest arm-arm approach (planner's distance model)")
  ap.add_argument("--run-name", default=None, help="names the result file: results/<run-name>.json")
  ap.add_argument("--out", default=None, help="JSON path (default results/<run-name>.json)")
  return ap.parse_args()


def make_controller(name, env, args):
  if name == "scripted":
    from planner.task1_scripted import ScriptedTask1
    return ScriptedTask1(env, clip_actions=args.clip_actions, trace=args.trace)
  if name == "planner":
    from planner.task1_planner import PlannedTask1
    return PlannedTask1(env, clip_actions=args.clip_actions, trace=args.trace)
  raise ValueError(name)


def main():
  args = parse()
  # Seeded before the env exists, as the scripted demo does, so --num-envs 1
  # --seed 0 draws the demo's starting state.
  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  if args.spawn_half_mm is not None:
    os.environ["PEG_SPAWN_HALF_M"] = str(args.spawn_half_mm / 1000.0)

  import task1  # noqa: F401  (registers the tasks)
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  from sim import dual_arm_scene as D  # not included (see README)

  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = args.num_envs
  if args.episode_s is not None:
    cfg.episode_length_s = args.episode_s

  # Which terminations fire on each step, and the contact pairs at the moment
  # arm_contact fires (the env resets right after, inside step()).
  fired: dict[str, torch.Tensor] = {}
  flagger_box: list[ContactFlagger] = []
  contact_now: dict[int, list] = {}
  staged = None
  if args.task == "DualArm-Task1-Staged":
    from task1 import dual_task1_staged as staged

  def wrap(name, fn):
    @functools.wraps(fn)
    def g(env, *a, **kw):
      out = fn(env, *a, **kw)
      fired[name] = out.clone()
      if name == "arm_contact" and bool(out.any()):
        contact_now.update(flagger_box[0].pairs(env, out))
      if staged is not None and "_phase1" not in fired:
        t = staged.terms(env)
        fired["_phase1"] = t["phase1"].clone()
        fired["_phi"] = t["phi"].clone()
      return out
    return g

  for name, term in cfg.terminations.items():
    if callable(term.func) and not isinstance(term.func, type):
      term.func = wrap(name, term.func)

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  flagger_box.append(ContactFlagger(env))
  env.reset()
  ctrl = make_controller(args.controller, env, args)

  N = args.num_envs
  per_env = math.ceil(args.episodes / N)
  dt = env.step_dt
  dev = args.device
  tools = lambda: torch.stack([D.tool_pos(env, asset_name=a) for a in ("robot", "robot2")], 1)  # noqa: E731
  model = None
  if args.clearance:
    model = getattr(ctrl, "model", None)
    if model is None:
      from planner.arm_geometry import ArmDistanceModel
      model = ArmDistanceModel(env, verbose=False)
  min_clear = torch.full((N,), float("inf"), device=dev)
  min_pair = torch.zeros(N, dtype=torch.long, device=dev)
  t_act = t_env = 0.0
  steps = torch.zeros(N, dtype=torch.long, device=args.device)
  done_count = torch.zeros(N, dtype=torch.long, device=args.device)
  phi_max = torch.zeros(N, device=args.device)
  episodes = []
  pair_count = collections.Counter()
  pair_depth = collections.defaultdict(float)
  contact_examples = []
  t0 = time.time()
  n_step = 0

  while int((done_count < per_env).sum()) > 0:
    fired.clear()
    contact_now.clear()
    if model is not None:
      tp = tools()
      d, pr, _ = model.distance(tp[:, 0], tp[:, 1])
      closer = d < min_clear
      min_clear = torch.where(closer, d, min_clear)
      min_pair = torch.where(closer, pr, min_pair)
    if dev.startswith("cuda"):
      torch.cuda.synchronize()
    ta = time.perf_counter()
    with torch.inference_mode():
      act = ctrl.act()
    if dev.startswith("cuda"):
      torch.cuda.synchronize()
    tb = time.perf_counter()
    _, _, term, tout, _ = env.step(act)
    if dev.startswith("cuda"):
      torch.cuda.synchronize()
    t_act += tb - ta
    t_env += time.perf_counter() - tb
    n_step += 1
    steps += 1
    if "_phi" in fired:
      phi_max = torch.maximum(phi_max, fired["_phi"])
    dones = term | tout
    ids = dones.nonzero().flatten().tolist()
    if ids:
      snaps = ctrl.snapshot(ids)
      for i, snap in zip(ids, snaps):
        if int(done_count[i]) < per_env:
          reason = next((r for r in PRIORITY if r in fired and bool(fired[r][i])), "other")
          handed = bool(fired["_phase1"][i]) if "_phase1" in fired else None
          ep = {"reason": reason, "t_s": float(steps[i]) * dt, "handed_off": handed,
                "phi_max": float(phi_max[i]), **snap}
          if model is not None:
            ep["min_clearance_mm"] = round(float(min_clear[i]) * 1000, 2)
            ep["min_clearance_pair"] = model.pair_name(int(min_pair[i]))
          episodes.append(ep)
          if reason == "arm_contact":
            prs = contact_now.get(i, [])
            for a, b, depth in set((a, b, round(dd, 2)) for a, b, dd in prs):
              pair_count[(a, b)] += 1
              pair_depth[(a, b)] = max(pair_depth[(a, b)], depth)
            if len(contact_examples) < 20:
              contact_examples.append({"t_s": round(ep["t_s"], 2), "stage": snap["stage"],
                                       "pairs": sorted({f"{a} x {b}" for a, b, _ in prs})})
        done_count[i] += 1
      idt = torch.tensor(ids, device=args.device)
      steps[idt] = 0
      phi_max[idt] = 0.0
      min_clear[idt] = float("inf")
      ctrl.reset(idt)
    if n_step % 200 == 0:
      print(f"  step {n_step}: {len(episodes)}/{per_env * N} episodes, "
            f"{time.time() - t0:.0f}s", flush=True)

  wall = time.time() - t0
  n = len(episodes)
  by = collections.Counter(e["reason"] for e in episodes)
  t_succ = sorted(e["t_s"] for e in episodes if e["reason"] == "success")
  handed = [e["handed_off"] for e in episodes if e["handed_off"] is not None]
  fails = [e for e in episodes if e["reason"] != "success"]

  def pct(q):
    return t_succ[min(len(t_succ) - 1, int(q * len(t_succ)))] if t_succ else float("nan")

  res = {
    "run_name": args.run_name, "controller": args.controller, "task": args.task,
    "episodes": n, "seed": args.seed, "num_envs": N, "clip_actions": args.clip_actions,
    "episode_s": env.max_episode_length_s, "wall_s": round(wall, 1),
    "spawn_half_mm": float(os.environ.get("PEG_SPAWN_HALF_M", "0.002")) * 1000,
    "ms_per_step": {"controller": round(1000 * t_act / n_step, 2), "sim": round(1000 * t_env / n_step, 2),
                    "envs": N},
    "ring_noise_pos_mm_yaw_deg": os.environ.get("PLAN_RING_NOISE", "0,0"),
    "rates": {r: by.get(r, 0) / n for r in PRIORITY + ("other",)},
    "success_rate": by.get("success", 0) / n,
    "arm_contact_rate": by.get("arm_contact", 0) / n,
    "handoff_rate": (sum(handed) / len(handed)) if handed else None,
    "success_time_s": {"mean": sum(t_succ) / len(t_succ) if t_succ else None,
                       "median": pct(0.5), "p10": pct(0.1), "p90": pct(0.9)},
    "failures_by_phi_stage": dict(collections.Counter(
      f"{e['reason']}: {phi_band(e['phi_max'])}" for e in fails).most_common()),
    "failures_by_script_stage": dict(collections.Counter(
      f"{e['reason']}: {e['stage']}" for e in fails).most_common()),
    "mean_grasp_retries": {
      "arm1": sum(e["retries"][0] for e in episodes) / n,
      "arm2": sum(e["retries"][1] for e in episodes) / n},
    "mean_plan_fail": (sum(e.get("plan_fail", 0) for e in episodes) / n),
    "mean_unjams": (sum(e.get("unjams", 0) for e in episodes) / n),
    "arm_contact_pairs": [
      {"arm1_link": a, "arm2_link": b, "episodes": c, "max_penetration_mm": round(pair_depth[(a, b)], 2)}
      for (a, b), c in pair_count.most_common()],
    "arm_contact_examples": contact_examples,
    "per_episode": episodes,
  }

  print(f"\n=== {args.controller} on {args.task}: {n} episodes ({per_env} per env x {N} envs), "
        f"{wall:.0f}s wall ===")
  for r in PRIORITY + ("other",):
    if by.get(r, 0):
      print(f"  {r:12s} {by[r] / n:6.3f}  ({by[r]} episodes)")
  if res["handoff_rate"] is not None:
    print(f"  handoff      {res['handoff_rate']:6.3f}  (ring flat on the goal, arm 1 let go)")
  if t_succ:
    s = res["success_time_s"]
    print(f"  completion time on success: mean {s['mean']:.2f} s, median {s['median']:.2f}, "
          f"p10 {s['p10']:.2f}, p90 {s['p90']:.2f}")
  print(f"  grasp retries per episode: arm 1 {res['mean_grasp_retries']['arm1']:.2f}, "
        f"arm 2 {res['mean_grasp_retries']['arm2']:.2f}; moves without a margin-clear path "
        f"{res['mean_plan_fail']:.2f}; insertion unjams {res['mean_unjams']:.2f}")
  if fails:
    print("  failures by stage reached (staged reward):")
    for k, c in res["failures_by_phi_stage"].items():
      print(f"    {c:5d}  {k}")
    print("  failures by script stage at the end:")
    for k, c in res["failures_by_script_stage"].items():
      print(f"    {c:5d}  {k}")
  if pair_count:
    print("  arm-arm contacts by link pair (episodes; deepest penetration):")
    for p in res["arm_contact_pairs"]:
      print(f"    arm 1 {p['arm1_link']:22s} x arm 2 {p['arm2_link']:22s} "
            f"{p['episodes']:4d}   {p['max_penetration_mm']:.2f} mm")
  elif by.get("arm_contact", 0):
    print("  arm-arm contact fired but no contact pair was found (sensor margin?)")
  else:
    print("  no arm-arm contact")

  if model is not None:
    mc = np.array([e["min_clearance_mm"] for e in episodes])
    res["min_clearance_mm"] = {"min": float(mc.min()), "p01": float(np.percentile(mc, 1)),
                               "p10": float(np.percentile(mc, 10)), "median": float(np.median(mc))}
    print(f"  closest arm-arm approach per episode (model, actual positions): min {mc.min():.2f} mm, "
          f"p1 {np.percentile(mc, 1):.2f}, p10 {np.percentile(mc, 10):.2f}, median {np.median(mc):.2f}")
  print(f"  time per control step ({N} envs): controller {res['ms_per_step']['controller']:.1f} ms, "
        f"sim {res['ms_per_step']['sim']:.1f} ms")

  out = args.out or (f"results/{args.run_name}.json" if args.run_name else None)
  if out:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
      json.dump(res, f, indent=2)
    print(f"wrote {out}")
  env.close()


if __name__ == "__main__":
  main()
