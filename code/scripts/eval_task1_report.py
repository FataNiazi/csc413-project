"""Task 1 evaluation for the report, on every Task 1 env.

Protocol: mean action, equal episodes per env, every episode labelled by what
ended it (arm_contact > lost > success > time_out). Per episode:

  * episode time (all episodes) and time to success: mean / median / p90 / p95
  * slips: the number of times a ring leaves a CLOSED jaw. Per arm, a slip
    starts when the arm held the ring on the previous step (strict `held`:
    both pads in contact, jaw closed, tool at a grip point) and both pads are
    no longer in contact. It counts if, for the next SLIP_CONFIRM_STEPS steps,
    the jaw has not opened by more than SLIP_OPEN_EPS rad and the pads have
    not touched the ring again. Opening the jaw (a release or the handoff) is
    not a slip, and neither is pad contact flickering for a step. If the
    episode ends while a slip is still being confirmed, it counts only when
    the episode ended with the ring lost.
  * handoff (arm 1 set the ring flat on the goal and let go)

Reads the true sim state, so with T1_RING_NOISE set only the policy and the
planner see noise; the numbers here do not.

From code/ (with the simulator package installed; see README):

  T1_RING_NOISE=2,5 uv run python scripts/eval_task1_report.py \\
    --task DualArm-Task1-Noisy --checkpoint <model.pt> \\
    --num-envs 256 --episodes 1024 --seed 1 --out results/t1_report/ppo-clean-s42_2_5.json

For the hybrid (and the planner, HYB_ALPHA=0) use --task DualArm-Task1-Hybrid
with HYB_ALPHA set; the planner still needs a hybrid checkpoint to build the
runner, but with HYB_ALPHA=0 the residual is multiplied by zero.
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import math
import os
from dataclasses import asdict

import torch

PRIORITY = ("nan_state", "arm_contact", "lost", "success", "time_out")
ARM_PREFIX = {"robot/": 1, "robot2/": 2}
SLIP_CONFIRM_STEPS = int(os.environ.get("SLIP_CONFIRM_STEPS", "5"))     # 0.1 s at 50 Hz
SLIP_OPEN_EPS = float(os.environ.get("SLIP_OPEN_EPS", "0.02"))          # rad; jaw is 0 closed .. 0.5 open


def parse():
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--task", default="DualArm-Task1-Staged")
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--num-envs", type=int, default=256)
  ap.add_argument("--episodes", type=int, default=1024,
                  help="total; rounded up to a whole number per env")
  ap.add_argument("--seed", type=int, default=None,
                  help="env seed (same seed -> same initial scenes for every method)")
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--out", default=None, help="optional JSON file for the numbers")
  return ap.parse_args()


class ContactFlagger:
  """Names the link pairs behind each arm-arm contact."""

  def __init__(self, env):
    import mujoco

    m = env.sim.mj_model
    arm, label = [0] * m.ngeom, [""] * m.ngeom
    for i in range(m.ngeom):
      g = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
      for pre, k in ARM_PREFIX.items():
        if g.startswith(pre):
          arm[i] = k
          body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[i])) or ""
          label[i] = body.split("/", 1)[-1]
    self.arm = torch.tensor(arm, device=env.device)
    self.label = label

  def pairs(self, env, env_mask: torch.Tensor) -> dict[int, list[tuple[str, str, float]]]:
    """{env id: [(arm 1 link, arm 2 link, penetration mm), ...]} for envs in env_mask."""
    d = env.sim.data
    n = int(d.nacon[0])
    out: dict[int, list] = {}
    if n == 0:
      return out
    g = d.contact.geom[:n].long()
    wid = d.contact.worldid[:n].long()
    dist = d.contact.dist[:n]
    a1, a2 = self.arm[g[:, 0]], self.arm[g[:, 1]]
    cross = ((a1 == 1) & (a2 == 2)) | ((a1 == 2) & (a2 == 1))
    cross &= env_mask[wid]
    for k in cross.nonzero().flatten().tolist():
      i, j = int(g[k, 0]), int(g[k, 1])
      if int(a1[k]) == 2:
        i, j = j, i
      out.setdefault(int(wid[k]), []).append(
        (self.label[i], self.label[j], -float(dist[k]) * 1000.0))
    return out


class SlipCounter:
  """Counts slips per env (both arms) from per-step held / contact / jaw."""

  def __init__(self, n, dev):
    z = lambda: torch.zeros(n, 2, dtype=torch.bool, device=dev)  # noqa: E731
    self.prev_held = z()
    self.prev_jaw = torch.zeros(n, 2, device=dev)
    self.pending = torch.zeros(n, 2, dtype=torch.long, device=dev)
    self.jaw_ref = torch.zeros(n, 2, device=dev)
    self.count = torch.zeros(n, dtype=torch.long, device=dev)

  def step(self, held, contact, jaw):
    # Resolve slips already being confirmed.
    p = self.pending > 0
    cancel = p & (((jaw - self.jaw_ref) > SLIP_OPEN_EPS) | contact)
    self.pending[cancel] = 0
    p = self.pending > 0
    self.pending[p] -= 1
    confirmed = p & (self.pending == 0)
    self.count += confirmed.sum(-1)
    # New candidates: held last step, both pads off now, not already pending.
    start = self.prev_held & ~contact & (self.pending == 0) & ~confirmed
    self.pending[start] = SLIP_CONFIRM_STEPS
    self.jaw_ref[start] = self.prev_jaw[start]
    self.prev_held = held.clone()
    self.prev_jaw = jaw.clone()

  def finish(self, i: int, lost: bool) -> int:
    """Slips for env i's finished episode; resets env i."""
    n = int(self.count[i]) + (int((self.pending[i] > 0).sum()) if lost else 0)
    self.count[i] = 0
    self.pending[i] = 0
    self.prev_held[i] = False
    return n


def stats(v, qs=(0.5, 0.9, 0.95)):
  v = sorted(v)
  if not v:
    return {"n": 0, "mean": None, **{("median" if q == 0.5 else f"p{round(q * 100)}"): None for q in qs}}
  out = {"n": len(v), "mean": sum(v) / len(v)}
  for q in qs:
    out["median" if q == 0.5 else f"p{round(q * 100)}"] = v[min(len(v) - 1, int(q * len(v)))]
  return out


def main():
  args = parse()
  os.environ.setdefault("MUJOCO_GL", "egl")
  import task1  # noqa: F401  (registers the tasks)
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from task1 import dual_task1_staged as S

  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = args.num_envs
  if args.seed is not None:
    cfg.seed = args.seed
  agent_cfg = load_rl_cfg(args.task)

  # Record which terminations fire on each step, the contact pairs at the
  # moment arm_contact fires, and the grasp state, all before the env resets
  # (inside step()). Every Task 1 variant (Staged / Noisy / Hybrid) uses the
  # staged terms, which are cached per step.
  fired: dict[str, torch.Tensor] = {}
  flagger_box: list[ContactFlagger] = []
  contact_now: dict[int, list] = {}

  def wrap(name, fn):
    @functools.wraps(fn)
    def g(env, *a, **kw):
      out = fn(env, *a, **kw)
      fired[name] = out.clone()
      if name == "arm_contact" and bool(out.any()):
        contact_now.update(flagger_box[0].pairs(env, out))
      if "_snap" not in fired:
        t = S.terms(env)
        fired["_snap"] = True
        fired["_phase1"] = t["phase1"].clone()
        fired["_held"] = t["held"].clone()
        fired["_contact"] = t["contact"].clone()
        fired["_jaw"] = t["jaw"].clone()
      return out
    return g

  for name, term in cfg.terminations.items():
    if callable(term.func) and not isinstance(term.func, type):
      term.func = wrap(name, term.func)

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  flagger_box.append(ContactFlagger(env))
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
  runner = runner_cls(venv, asdict(agent_cfg), device=args.device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True,
              map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  N = args.num_envs
  per_env = math.ceil(args.episodes / N)
  dt = env.step_dt
  steps = torch.zeros(N, dtype=torch.long, device=args.device)
  done_count = torch.zeros(N, dtype=torch.long, device=args.device)
  slips = SlipCounter(N, args.device)
  episodes = []        # (reason, seconds, handed_off, slips)
  pair_count = collections.Counter()
  pair_depth = collections.defaultdict(float)
  contact_examples = []

  obs, _ = venv.reset()
  while int((done_count < per_env).sum()) > 0:
    fired.clear()
    contact_now.clear()
    with torch.inference_mode():
      act = policy(obs)
    obs, _, dones, _ = venv.step(act)
    steps += 1
    if "_snap" in fired:
      slips.step(fired["_held"], fired["_contact"], fired["_jaw"])
    ids = dones.nonzero().flatten().tolist()
    for i in ids:
      reason = next((r for r in PRIORITY if r in fired and bool(fired[r][i])), "other")
      n_slip = slips.finish(i, lost=(reason == "lost"))
      if int(done_count[i]) < per_env:
        handed = bool(fired["_phase1"][i]) if "_phase1" in fired else None
        episodes.append((reason, float(steps[i]) * dt, handed, n_slip))
        if reason == "arm_contact":
          prs = contact_now.get(i, [])
          for a, b, depth in set((a, b, round(dd, 2)) for a, b, dd in prs):
            pair_count[(a, b)] += 1
            pair_depth[(a, b)] = max(pair_depth[(a, b)], depth)
          if len(contact_examples) < 20:
            contact_examples.append({"t_s": round(float(steps[i]) * dt, 2),
                                     "handed_off": handed,
                                     "pairs": sorted({f"{a} x {b}" for a, b, _ in prs})})
      done_count[i] += 1
      steps[i] = 0
    if len(episodes) and len(episodes) % 256 == 0 and ids:
      print(f"  {len(episodes)}/{per_env * N} episodes", flush=True)

  n = len(episodes)
  by = collections.Counter(e[0] for e in episodes)
  t_all = [e[1] for e in episodes]
  t_succ = [e[1] for e in episodes if e[0] == "success"]
  handed = [e[2] for e in episodes if e[2] is not None]
  sl = [e[3] for e in episodes]
  ts = stats(t_succ, (0.1, 0.5, 0.9, 0.95))

  res = {
    "task": args.task, "checkpoint": args.checkpoint, "episodes": n,
    "policy": "deterministic (mean action)",
    "env_seed": cfg.seed,
    "ring_noise_pos_mm_yaw_deg": os.environ.get("T1_RING_NOISE", "0,0"),
    "hyb_alpha": os.environ.get("HYB_ALPHA") if "Hybrid" in args.task else None,
    "rates": {r: by.get(r, 0) / n for r in PRIORITY + ("other",)},
    "collision_rate": by.get("arm_contact", 0) / n,
    "handoff_rate": (sum(handed) / len(handed)) if handed else None,
    "success_time_s": ts,
    "episode_time_s": stats(t_all),
    "slips_per_episode": stats(sl),
    "slip_episode_rate": sum(1 for x in sl if x > 0) / n,
    "slip_definition": {"confirm_steps": SLIP_CONFIRM_STEPS, "open_eps_rad": SLIP_OPEN_EPS},
    "arm_contact_pairs": [
      {"arm1_link": a, "arm2_link": b, "episodes": c, "max_penetration_mm": round(pair_depth[(a, b)], 2)}
      for (a, b), c in pair_count.most_common()],
    "arm_contact_examples": contact_examples,
  }

  print(f"\n=== {args.task}: {n} episodes ({per_env} per env x {N} envs), deterministic policy ===")
  print(f"checkpoint: {args.checkpoint}   ring noise: {res['ring_noise_pos_mm_yaw_deg']}   "
        f"alpha: {res['hyb_alpha']}   env seed: {cfg.seed}")
  for r in PRIORITY + ("other",):
    if by.get(r, 0):
      print(f"  {r:12s} {by[r] / n:6.3f}  ({by[r]} episodes)")
  if res["handoff_rate"] is not None:
    print(f"  handoff      {res['handoff_rate']:6.3f}  (ring flat on the goal, arm 1 let go)")
  if t_succ:
    print(f"  time to success: mean {ts['mean']:.2f} s, median {ts['median']:.2f}, "
          f"p90 {ts['p90']:.2f}, p95 {ts['p95']:.2f}")
  e = res["episode_time_s"]
  print(f"  episode time (all): mean {e['mean']:.2f} s, median {e['median']:.2f}, p95 {e['p95']:.2f}")
  s = res["slips_per_episode"]
  print(f"  slips/episode: mean {s['mean']:.3f}, median {s['median']}, p95 {s['p95']}; "
        f"episodes with a slip {res['slip_episode_rate']:.3f}")
  if pair_count:
    print("  arm-arm contacts by link pair (episodes; deepest penetration):")
    for p in res["arm_contact_pairs"]:
      print(f"    arm 1 {p['arm1_link']:22s} x arm 2 {p['arm2_link']:22s} "
            f"{p['episodes']:4d}   {p['max_penetration_mm']:.2f} mm")
  elif by.get("arm_contact", 0):
    print("  arm-arm contact fired but no contact pair was found (sensor margin?)")
  else:
    print("  no arm-arm contact")
  if args.out:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
      json.dump(res, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
