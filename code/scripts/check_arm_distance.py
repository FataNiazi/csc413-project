"""Check the planner's arm-to-arm distance model (planner.arm_geometry)
against MuJoCo, three ways:

  1. Table accuracy: interpolated capsule ends vs exact kinematics at random
     tool positions.
  2. Model vs exact geometry: for random pairs of tool positions (uniform over
     the workspace, and pairs pushed close together), the model's clearance vs
     MuJoCo's exact distance between EVERY collision geom of arm 1 and every one
     of arm 2 (mj_geomDistance), including the upper-link boxes the model
     leaves out. The model should never claim more clearance than there is.
  3. In the simulator: both arms servo to random targets at once (half the
     time arm 2 chases arm 1's tool), in many envs, with the task's arm-contact
     termination on. Every step: the model's clearance from the ACTUAL tool
     positions vs whether the contact sensor fired; on a sample of steps, also
     the exact distance from the actual joint state. This is the end-to-end
     error the planner's safety margin has to cover (tracking, the per-env
     orientation, the table).

From code/ (with the simulator package installed; see README):

  uv run python scripts/check_arm_distance.py --out results/arm_distance_check.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("DUAL_PSM_LAYOUT", "side")
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

# Tool target boxes per arm for the random checks (env frame, m).
BOX = {0: ((-0.065, 0.050), (-0.012, 0.050), (0.008, 0.105)),
       1: ((-0.095, 0.020), (-0.012, 0.050), (0.008, 0.105))}


def parse():
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--task", default="DualArm-Task1-Staged")
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--pairs", type=int, default=3000, help="random tool-position pairs for check 2")
  ap.add_argument("--num-envs", type=int, default=256, help="envs for check 3")
  ap.add_argument("--steps", type=int, default=3000, help="control steps for check 3")
  ap.add_argument("--out", default=None)
  return ap.parse_args()


def uniform(rng, k, n):
  b = np.array(BOX[k])
  return b[:, 0] + rng.random((n, 3)) * (b[:, 1] - b[:, 0])


def arm_geoms(m, arm):
  out = []
  for i in range(m.ngeom):
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
    if nm.startswith(f"{arm}/") and nm.endswith("_collision") and (m.geom_contype[i] or m.geom_conaffinity[i]):
      out.append(i)
  return out


class ExactDistance:
  """Closest distance between ANY collision geom of arm 1 and any of arm 2,
  from MuJoCo's own collision test on a copy of the model with a margin on the
  arm geoms (contacts then report separation up to the margin). Not
  mj_geomDistance: it returns 0.0 for these large upper-link boxes even when
  they are ~280 mm apart (MuJoCo 3.10)."""

  def __init__(self, m, g1s, g2s, margin=0.05):
    import copy

    self.mp = copy.deepcopy(m)
    for g in g1s + g2s:
      self.mp.geom_margin[g] = margin
    self.dp = mujoco.MjData(self.mp)
    self.g1, self.g2, self.margin = set(g1s), set(g2s), margin
    self.name = [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").split("/")[-1]
                 .replace("_collision", "") for i in range(m.ngeom)]

  def __call__(self, d):
    """(closest over all pairs, closest over pairs with an upper-link box, pair)."""
    dp = self.dp
    dp.qpos[:] = d.qpos
    dp.mocap_pos[:] = d.mocap_pos
    dp.mocap_quat[:] = d.mocap_quat
    mujoco.mj_kinematics(self.mp, dp)
    mujoco.mj_collision(self.mp, dp)
    best, best_box, pair = self.margin, self.margin, None
    for c in dp.contact[:dp.ncon]:
      a, b = c.geom1, c.geom2
      if a in self.g2:
        a, b = b, a
      if a not in self.g1 or b not in self.g2:
        continue
      na, nb = self.name[a], self.name[b]
      if "box" in na or "box" in nb:
        best_box = min(best_box, c.dist)
      if c.dist < best:
        best, pair = c.dist, (na, nb)
    return best, best_box, pair


def main():
  args = parse()
  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  import task1  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  from planner import arm_geometry as AG
  from sim import dual_arm_scene as D  # not included (see README)

  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = args.num_envs
  # Contact must not end the episode here: check 3 reads the sensor after the
  # step, and a reset inside the step would wipe the state it fired on.
  cfg.terminations.pop("arm_contact", None)
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env.reset()
  model = AG.ArmDistanceModel(env)
  geo, m, d = model.geo, model.geo.m, model.geo.d
  dev = args.device
  res = {"build_s": model.build_s, "grid_shapes": [tuple(e.shape[:3]) for e in model.ends],
         "spacing_mm": model.spacing * 1000,
         "ik_loop_error_mm": [e * 1000 for e in model.loop_err],
         "jaw_cover_radius_mm": [float(r[3]) * 1000 for r in model.radii]}

  # --- 1. table accuracy -------------------------------------------------------
  errs = []
  for k in range(2):
    P = uniform(rng, k, 500)
    q6, ok = geo.ik(k, P)
    S = np.zeros_like(P)
    for i in np.nonzero(ok)[0]:
      geo.set_arm(k, q6[i])
      geo.forward()
      S[i] = geo.tool(k)
    ends, vok = model.capsules(k, torch.tensor(S, dtype=torch.float32, device=dev))
    ends = ends.cpu().numpy()
    for i in np.nonzero(ok & vok.cpu().numpy())[0]:
      geo.set_arm(k, q6[i])
      geo.forward()
      for c, n in enumerate(AG.CAPSULE_NAMES[:3]):
        g = AG._gid(m, f"{AG.ARMS[k]}/{AG._OWN_CAPSULES[n]}")
        ax = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1]
        ex = np.stack([d.geom_xpos[g] - ax, d.geom_xpos[g] + ax]) - geo.origin
        # Only the part of the shaft near the tool matters; compare its lower end.
        errs.append(np.linalg.norm(ends[i, c] - ex, axis=-1).max() if n != "shaft"
                    else np.linalg.norm(ends[i, c, 0] - ex[0]))
  res["table_error_mm"] = {"max": float(np.max(errs)) * 1000, "mean": float(np.mean(errs)) * 1000}
  print(f"[1] table: capsule-end interpolation error max {res['table_error_mm']['max']:.3f} mm, "
        f"mean {res['table_error_mm']['mean']:.3f} mm", flush=True)

  # --- 2. model vs exact geometry ----------------------------------------------
  g1s, g2s = arm_geoms(m, "robot"), arm_geoms(m, "robot2")
  exact = ExactDistance(m, g1s, g2s)
  n_u = args.pairs // 2
  P1 = np.concatenate([uniform(rng, 0, n_u), uniform(rng, 0, args.pairs - n_u)])
  P2 = np.concatenate([uniform(rng, 1, n_u), np.zeros((args.pairs - n_u, 3))])
  # Near pairs: arm 2's tool within ~25 mm of arm 1's.
  P2[n_u:] = P1[n_u:] + rng.normal(0, 0.012, (args.pairs - n_u, 3))
  q1, ok1 = geo.ik(0, P1)
  q2, ok2 = geo.ik(1, P2)
  t0 = time.time()
  ex, S1, S2 = {}, np.zeros_like(P1), np.zeros_like(P2)
  for i in np.nonzero(ok1 & ok2)[0]:
    geo.set_arm(0, q1[i])
    geo.set_arm(1, q2[i])
    geo.forward()
    S1[i], S2[i] = geo.tool(0), geo.tool(1)
    ex[i] = exact(d)
  dm, pair, okm = model.distance(torch.tensor(S1, dtype=torch.float32, device=dev),
                                 torch.tensor(S2, dtype=torch.float32, device=dev))
  dm, pair, okm = dm.cpu().numpy(), pair.cpu().numpy(), okm.cpu().numpy()
  rows = []
  for i in ex:
    if okm[i]:
      de, dbox, names = ex[i]
      rows.append((dm[i], de, dbox, names, i >= n_u, int(pair[i]), S1[i], S2[i]))
  dmv = np.array([r[0] for r in rows])
  dev_ = np.array([r[1] for r in rows])
  dbox = np.array([r[2] for r in rows])
  near = np.array([r[4] for r in rows])
  # Where the answer matters: the arms apart but within 30 mm. (When both say
  # "overlapping", how deep is irrelevant to a planner that keeps a margin.)
  close = (dev_ >= 0) & (dev_ < 0.03)
  over = dmv - dev_                           # > 0: the model claims clearance that is not there
  res["model_vs_exact"] = {
    "pairs": len(rows), "pairs_apart_within_30mm": int(close.sum()),
    "max_overclaim_mm_apart_within_30mm": float(over[close].max()) * 1000 if close.any() else None,
    "mean_conservatism_mm_apart_within_30mm": float(-over[close].mean()) * 1000 if close.any() else None,
    "upper_link_box_closest_mm": float(dbox.min()) * 1000,
    "exact_overlaps": int((dev_ < 0).sum()), "model_overlaps": int((dmv < 0).sum()),
    "overlaps_missed_by_model": int(((dev_ < 0) & (dmv >= 0)).sum()),
    "wall_s": round(time.time() - t0, 1),
  }
  worst = sorted((r for r in rows if 0 <= r[1] < 0.03), key=lambda r: r[1] - r[0])[:5]
  res["model_vs_exact"]["worst"] = [
    {"model_mm": round(float(r[0]) * 1000, 2), "exact_mm": round(float(r[1]) * 1000, 2), "exact_pair": r[3],
     "model_pair": AG.ArmDistanceModel.pair_name(r[5]), "tool1_mm": np.round(r[6] * 1000, 1).tolist(),
     "tool2_mm": np.round(r[7] * 1000, 1).tolist()} for r in worst]
  mv = res["model_vs_exact"]
  print(f"[2] model vs exact over {len(rows)} tool-position pairs ({int(near.sum())} pushed close): "
        f"apart but within 30 mm ({mv['pairs_apart_within_30mm']}), model over-claims by at most "
        f"{mv['max_overclaim_mm_apart_within_30mm']:.3f} mm, is conservative by "
        f"{mv['mean_conservatism_mm_apart_within_30mm']:.3f} mm on average; exact overlaps "
        f"{mv['exact_overlaps']}, model overlaps {mv['model_overlaps']}, missed "
        f"{mv['overlaps_missed_by_model']}; upper-link boxes never closer than "
        f"{mv['upper_link_box_closest_mm']:.1f} mm", flush=True)
  for w in mv["worst"]:
    print(f"      model {w['model_mm']:7.2f} mm ({w['model_pair']})  exact {w['exact_mm']:7.2f} mm "
          f"{w['exact_pair']}  tools {w['tool1_mm']} {w['tool2_mm']}")

  # --- 3. in the simulator ---------------------------------------------------------
  N = args.num_envs
  terms = [env.action_manager.get_term(t) for t in AG.ACTION_TERM]
  box = [torch.tensor(BOX[k], dtype=torch.float32, device=dev) for k in range(2)]

  def sample(k, n):
    b = box[k]
    return b[:, 0] + torch.rand(n, 3, device=dev) * (b[:, 1] - b[:, 0])

  tgt = [sample(0, N), sample(1, N)]
  chase = torch.rand(N, device=dev) < 0.5
  log_d, log_c = [], []
  samples = []
  cpu_every = max(1, args.steps // 200)
  for step in range(args.steps):
    tools = torch.stack([D.tool_pos(env, asset_name=a) for a in AG.ARMS], 1)
    dmod, _, okm = model.distance(tools[:, 0], tools[:, 1])
    if step % cpu_every == 0:
      # Exact distance from the actual joint state, a few envs per sample step.
      qpos = env.sim.data.qpos.cpu().numpy()
      for e in range(0, N, max(1, N // 4)):
        d.qpos[:] = qpos[e]
        mujoco.mj_kinematics(m, d)
        de, _, _ = exact(d)
        samples.append((float(dmod[e]), de, bool(okm[e])))
    # New targets on arrival; chasers re-aim at arm 1's tool every step.
    for k in range(2):
      arrived = torch.linalg.norm(tgt[k] - tools[:, k], dim=-1) < 0.002
      if bool(arrived.any()):
        tgt[k][arrived] = sample(k, int(arrived.sum()))
    t2 = torch.where(chase[:, None], tools[:, 0] + torch.tensor([0.0, 0.0, 0.004], device=dev), tgt[1])
    a = torch.zeros(N, 8, device=dev)
    a[:, 3] = a[:, 7] = 1.0
    for k, tg in enumerate((tgt[0], t2)):
      t = terms[k]
      q = env.scene[AG.ARMS[k]].data.joint_pos[:, t._joint_ids]
      ld = t._ee_target_tf[:, :3, 3] - t._fk_fn(q)[:, :3, 3]
      new = ld + ((tg - tools[:, k]) / 0.0005).clamp(-1, 1) * 0.0005
      nn = torch.linalg.norm(new, dim=-1, keepdim=True)
      new = torch.where(nn > 0.004, new * 0.004 / nn, new)
      a[:, 4 * k:4 * k + 3] = ((new - ld) / 0.0005).clamp(-1, 1)
    env.step(a)
    # Distance and contact from the same (post-step) state.
    tools = torch.stack([D.tool_pos(env, asset_name=a) for a in AG.ARMS], 1)
    dpost, _, okp = model.distance(tools[:, 0], tools[:, 1])
    log_d.append(dpost)
    log_c.append(D.arm_arm_contact(env).clone() & okp)
    done = env.termination_manager.terminated | env.termination_manager.time_outs
    if bool(done.any()):
      ids = done.nonzero().flatten()
      tgt[0][ids], tgt[1][ids] = sample(0, len(ids)), sample(1, len(ids))
      chase[ids] = torch.rand(len(ids), device=dev) < 0.5
    if step % 50 == 0:
      # Re-draw who chases, so contacts happen all over the workspace.
      chase = torch.rand(N, device=dev) < 0.5
  Dm = torch.stack(log_d)
  Cf = torch.stack(log_c)
  at_contact = Dm[Cf]
  sm = np.array([(a, b) for a, b, ok in samples if ok])
  close = (sm[:, 1] >= 0) & (sm[:, 1] < 0.03)
  res["in_sim"] = {
    "env_steps": args.steps * N, "contact_steps": int(Cf.sum()),
    "model_clearance_at_contact_mm": {
      "max": float(at_contact.max()) * 1000 if len(at_contact) else None,
      "p99": float(at_contact.quantile(0.99)) * 1000 if len(at_contact) else None,
      "median": float(at_contact.median()) * 1000 if len(at_contact) else None},
    "exact_samples": int(len(sm)), "exact_samples_apart_within_30mm": int(close.sum()),
    "max_overclaim_mm_apart_within_30mm": float((sm[close, 0] - sm[close, 1]).max()) * 1000 if close.any() else None,
    "mean_conservatism_mm_apart_within_30mm": float((sm[close, 1] - sm[close, 0]).mean()) * 1000 if close.any() else None,
  }
  r = res["in_sim"]
  print(f"[3] in sim: {r['contact_steps']} contact steps over {r['env_steps']} env-steps; model clearance "
        f"when the sensor fired: max {r['model_clearance_at_contact_mm']['max']} mm, "
        f"p99 {r['model_clearance_at_contact_mm']['p99']} mm; vs exact on {r['exact_samples']} actual "
        f"states ({r['exact_samples_apart_within_30mm']} apart within 30 mm): over-claims by at most "
        f"{r['max_overclaim_mm_apart_within_30mm']} mm, conservative by {r['mean_conservatism_mm_apart_within_30mm']} mm "
        f"on average", flush=True)
  if args.out:
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
      json.dump(res, f, indent=2)
    print(f"wrote {args.out}")
  env.close()


if __name__ == "__main__":
  main()
