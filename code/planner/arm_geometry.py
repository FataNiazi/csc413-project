"""Arm-to-arm distance for planning: each PSM reduced to capsules (plus its yaw
housing), tabulated over tool positions, so the clearance between the two arms
for any pair of tool positions is a batched GPU lookup.

Why a function of the TOOL position alone. The tasks drive each arm by
Cartesian position deltas with the tool orientation held fixed, and the PSM's
6 actuated joints are fully determined by a tool pose (analytic IK,
sim.kinematics.compute_psm_ik); the four parallelogram joints follow
outer_pitch (equality constraints, +-1). So every link is a function of where
the tool is. The fixed orientation differs by <= 2 deg between envs (home-pose
jitter); the table uses the mean one, which moves the wrist by <= ~0.35 mm.

The model (cuRobo / cuArms use spheres; capsules fit this arm better):

  shaft        the instrument shaft's own collision capsule (r 4.2 mm, 406 mm)
  wrist_roll   its own capsule (r 4.4 mm)
  wrist_pitch  its own capsule (r 3.3 mm)
  jaws         ONE capsule covering all six jaw geoms, open AND closed
  yaw housing  the two arms' yaw-link boxes, as an exact 2-D table of their
               distance over (outer_yaw 1, outer_yaw 2): a yaw link moves with
               outer_yaw only. 20 mm apart at home, down to ~2 mm inside the
               task regions.

The other upper-link boxes stay >= 11 mm apart inside the task regions (arm 1
yaw housing x arm 2 parallelogram back link) and >= 28 mm for every other pair
(20000 random pairs, MuJoCo's own collision test with a margin), so they are
left out; `scripts/check_arm_distance.py` measures the whole model against the
full geometry.

Each arm's table covers its own task region (TASK_BOUNDS): capsule ends and
outer_yaw at every node of a 3 mm grid of tool positions, from the analytic IK
(with one correction pass so the tool lands on the node) and MuJoCo's
kinematics on the CPU model; queries interpolate trilinearly. A few seconds to
build.
"""

from __future__ import annotations

import copy
import time

import mujoco
import numpy as np
import torch

from sim.kinematics import compute_psm_fk, compute_psm_ik  # not included (see README)

ARMS = ("robot", "robot2")
ACTION_TERM = ("cartesian_delta", "cartesian_delta_2")
# Tool-position region each arm is planned in, env frame (m). Arm 1 works from
# the peg (+x of the goal) out to its park at x=+35 mm, arm 2 from the far side
# of the goal (-48 mm) out to its park at -85 mm; both reach past the other's
# side of the peg/goal and from the floor to above the park height.
TASK_BOUNDS = {0: ((-0.070, 0.065), (-0.025, 0.060), (-0.002, 0.115)),
               1: ((-0.105, 0.025), (-0.025, 0.060), (-0.002, 0.115))}
SPACING = 0.003
CAPSULE_NAMES = ("shaft", "wrist_roll", "wrist_pitch", "jaws")
_OWN_CAPSULES = {"shaft": "main_insertion_link_collision",
                 "wrist_roll": "tool_roll_capsule_collision",
                 "wrist_pitch": "tool_pitch_capsule_collision"}
_JAW_GEOMS = ("rg1", "rg2", "rg3", "lg1", "lg2", "lg3")
JAW_FRAME = "tool_yaw_link"            # parent of both jaw links
JAW_STATES = (0.0, 0.25, 0.5)          # rad: closed, threshold, open (binary jaw)
YAW_BOX = "yaw_link_box_collision"
YAW_STEP = 0.002                       # rad, yaw-housing table resolution
YAW_MARGIN = 0.06                      # distances beyond this are stored as this
# Coupled joints: (joint, follows, multiplier), from the model's equality constraints.
_COUPLED = (("pitch_bottom_joint", "outer_pitch", -1.0), ("pitch_end_joint", "outer_pitch", 1.0),
            ("pitch_top_joint", "outer_pitch", -1.0), ("pitch_front_joint", "outer_pitch", 1.0),
            ("tool_gripper1_joint", "jaw", -1.0))
_IK_JOINTS = ("outer_yaw", "outer_pitch", "main_insertion", "tool_roll", "tool_pitch", "tool_yaw")


def _gid(m, name):
  return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)


def _bid(m, name):
  return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)


def _jid(m, name):
  return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)


def geom_hull(m, d, g):
  """(points (k,3), radius): a geom as the convex hull of points, grown by a
  radius. Capsule = its two segment ends + r; box = its 8 corners + 0."""
  c, R, s = d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy(), m.geom_size[g]
  t = int(m.geom_type[g])
  if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
    ax = R[:, 2] * s[1]
    return np.stack([c - ax, c + ax]), float(s[0])
  if t == mujoco.mjtGeom.mjGEOM_BOX:
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * s
    return c + corners @ R.T, 0.0
  if t == mujoco.mjtGeom.mjGEOM_SPHERE:
    return c[None], float(s[0])
  raise ValueError(f"geom type {t} not handled")


def fit_cover_capsule(hulls):
  """Capsule (a, b, r) containing every (points, radius) hull: axis along the
  points' principal direction, radius the largest distance from that axis
  (plus the point's own radius), and the ends pulled in as far as the end caps
  still cover every point. A capsule is convex, so containing the points
  (grown) contains their hulls."""
  pts = np.concatenate([h[0] for h in hulls])
  rad = np.concatenate([np.full(len(h[0]), h[1]) for h in hulls])
  mu = pts.mean(0)
  u = np.linalg.svd(pts - mu)[2][0]
  s = (pts - mu) @ u
  rho = np.linalg.norm((pts - mu) - np.outer(s, u), axis=1)
  r = float((rho + rad).max())
  reach = np.sqrt(np.maximum((r - rad) ** 2 - rho ** 2, 0.0))
  s_a, s_b = float((s + reach).min()), float((s - reach).max())
  if s_a > s_b:
    s_a = s_b = 0.5 * (s_a + s_b)
    r = float((np.sqrt((s - s_a) ** 2 + rho ** 2) + rad).max())
  return mu + s_a * u, mu + s_b * u, r


def segment_distance(a1, b1, a2, b2, eps=1e-12):
  """Closest distance between segments a1-b1 and a2-b2, broadcast over leading
  dims (Ericson, Real-Time Collision Detection 5.1.9)."""
  d1, d2, r = b1 - a1, b2 - a2, a1 - a2
  a = (d1 * d1).sum(-1)
  e = (d2 * d2).sum(-1)
  f = (d2 * r).sum(-1)
  c = (d1 * r).sum(-1)
  b = (d1 * d2).sum(-1)
  den = a * e - b * b
  s = torch.where(den > eps, ((b * f - c * e) / den.clamp_min(eps)).clamp(0.0, 1.0),
                  torch.zeros_like(den))
  t = (b * s + f) / e.clamp_min(eps)
  s = torch.where(t < 0.0, (-c / a.clamp_min(eps)).clamp(0.0, 1.0), s)
  s = torch.where(t > 1.0, ((b - c) / a.clamp_min(eps)).clamp(0.0, 1.0), s)
  t = t.clamp(0.0, 1.0)
  p1 = a1 + s[..., None] * d1
  p2 = a2 + t[..., None] * d2
  return torch.linalg.norm(p1 - p2, dim=-1)


def _trilinear(table, lo, spacing, p):
  """Interpolate table (X,Y,Z,...) at points p (N,3); also returns 'inside'."""
  shape = table.shape[:3]
  g = (p - lo) / spacing
  hi = torch.tensor(shape, device=p.device) - 1
  inside = ((g >= -1e-6) & (g <= hi + 1e-6)).all(-1)
  g = torch.minimum(g.clamp_min(0.0), hi.float())
  i0 = torch.minimum(g.floor().long(), hi - 1)
  f = g - i0
  out = 0.0
  for dx in (0, 1):
    for dy in (0, 1):
      for dz in (0, 1):
        w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
             * (f[:, 2] if dz else 1 - f[:, 2]))
        v = table[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
        out = out + w.reshape(-1, *([1] * (v.dim() - 1))) * v.float()
  return out, inside


class ArmGeometry:
  """CPU-side kinematics of both arms: tool position -> full joint vector ->
  every geom's pose, in the env frame."""

  def __init__(self, env, n_calib: int = 16):
    self.env = env
    self.m = env.sim.mj_model
    self.d = mujoco.MjData(self.m)
    self.d.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
    if self.m.nmocap:
      self.d.mocap_pos[:] = env.sim.data.mocap_pos[0].cpu().numpy()
      self.d.mocap_quat[:] = env.sim.data.mocap_quat[0].cpu().numpy()
    mujoco.mj_kinematics(self.m, self.d)
    # The CPU model is env 0's world: subtract its origin to get the env frame.
    self.origin = env.scene.env_origins[0].cpu().numpy().astype(np.float64)
    self.qadr = {}
    for arm in ARMS:
      for jn in env.scene[arm].joint_names:
        self.qadr[(arm, jn)] = int(self.m.jnt_qposadr[_jid(self.m, f"{arm}/{jn}")])
    self.site = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, f"{a}/tool_midpoint")
                 for a in ARMS]
    # Per arm, from the envs' (fresh) home joints: the fixed tool orientation
    # (mean, re-orthonormalised) and the offset tool_midpoint - fk position,
    # measured on the CPU model (the env's site buffers lag a reset).
    self.R_ee, self.c = [], []
    for k, (arm, tn) in enumerate(zip(ARMS, ACTION_TERM)):
      t = env.action_manager.get_term(tn)
      q = env.scene[arm].data.joint_pos[:n_calib, t._joint_ids].double().cpu()
      T = compute_psm_fk(q)
      u, _, vt = np.linalg.svd(T[:, :3, :3].mean(0).numpy())
      self.R_ee.append(u @ vt)
      cs = []
      for i in range(len(q)):
        self.set_arm(k, q[i].numpy())
        self.forward()
        cs.append(self.tool(k) - T[i, :3, 3].numpy())
      self.c.append(np.mean(cs, axis=0))
    self.d.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
    self.forward()

  def ik(self, k: int, P: np.ndarray):
    """(G,3) env-frame tool positions -> (G,6) joints [_IK_JOINTS], valid (G,)."""
    p0 = torch.as_tensor(P - self.c[k], dtype=torch.float64)
    T = torch.eye(4, dtype=torch.float64).repeat(len(P), 1, 1)
    T[:, :3, :3] = torch.as_tensor(self.R_ee[k])
    T[:, :3, 3] = p0
    q = compute_psm_ik(T).numpy()
    ok = np.isfinite(q).all(1)
    for i, jn in enumerate(_IK_JOINTS):
      lo, hi = self.m.jnt_range[_jid(self.m, f"{ARMS[k]}/{jn}")]
      ok &= (q[:, i] >= lo) & (q[:, i] <= hi)
    return q, ok

  def set_arm(self, k: int, q6, jaw: float = 0.5):
    arm = ARMS[k]
    vals = dict(zip(_IK_JOINTS, q6))
    vals["jaw"] = jaw
    for jn, src, mult in _COUPLED:
      vals[jn] = mult * vals[src]
    for jn, v in vals.items():
      self.d.qpos[self.qadr[(arm, jn)]] = v

  def forward(self):
    mujoco.mj_kinematics(self.m, self.d)

  def tool(self, k: int) -> np.ndarray:
    return self.d.site_xpos[self.site[k]] - self.origin


class ArmDistanceModel:
  """Clearance between the two arms as a function of their tool positions."""

  def __init__(self, env, spacing: float = SPACING, bounds=TASK_BOUNDS, verbose: bool = True):
    t0 = time.time()
    self.dev = env.device
    self.geo = geo = ArmGeometry(env)
    m, d = geo.m, geo.d
    self.spacing = spacing
    self.lo, self.ends, self.yaw, self.valid, self.radii, self.loop_err = [], [], [], [], [], []
    for k, arm in enumerate(ARMS):
      axes = [np.arange(b[0], b[1] + 1e-9, spacing) for b in bounds[k]]
      shape = tuple(len(a) for a in axes)
      P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
      jaw_local = self._fit_jaw_cover(k)
      caps = [_gid(m, f"{arm}/{_OWN_CAPSULES[n]}") for n in CAPSULE_NAMES[:3]]
      jb = _bid(m, f"{arm}/{JAW_FRAME}")
      # Pass 1: where the IK actually puts the tool; pass 2: aim off by that error.
      q6, ok = geo.ik(k, P)
      S = np.zeros_like(P)
      for i in np.nonzero(ok)[0]:
        geo.set_arm(k, q6[i])
        geo.forward()
        S[i] = geo.tool(k)
      q6, ok2 = geo.ik(k, np.where(ok[:, None], 2 * P - S, P))
      ok &= ok2
      ends = np.zeros((len(P), len(CAPSULE_NAMES), 2, 3))
      err = np.zeros(len(P))
      for i in np.nonzero(ok)[0]:
        geo.set_arm(k, q6[i])
        geo.forward()
        for c, g in enumerate(caps):
          ctr, ax = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1]
          ends[i, c, 0], ends[i, c, 1] = ctr - ax, ctr + ax
        Rb, pb = d.xmat[jb].reshape(3, 3), d.xpos[jb]
        ends[i, 3, 0] = pb + Rb @ jaw_local[0]
        ends[i, 3, 1] = pb + Rb @ jaw_local[1]
        err[i] = np.linalg.norm(geo.tool(k) - P[i])
      ends -= geo.origin
      radii = [float(m.geom_size[g][0]) for g in caps] + [jaw_local[2]]
      self.lo.append(torch.tensor([b[0] for b in bounds[k]], dtype=torch.float32, device=self.dev))
      self.radii.append(torch.tensor(radii, dtype=torch.float32, device=self.dev))
      self.ends.append(torch.tensor(ends.reshape(*shape, len(CAPSULE_NAMES), 2, 3),
                                    dtype=torch.float32, device=self.dev))
      self.yaw.append(torch.tensor(q6[:, 0].reshape(shape), dtype=torch.float64, device=self.dev))
      self.valid.append(torch.tensor(ok.reshape(shape), device=self.dev))
      self.loop_err.append(float(err[ok].max()) if ok.any() else float("nan"))
    self._build_yaw_table()
    self.build_s = time.time() - t0
    if verbose:
      print(f"[arm-distance] tables {[tuple(e.shape[:3]) for e in self.ends]} on a "
            f"{spacing * 1000:.0f} mm grid in {self.build_s:.1f}s; reachable "
            f"{[f'{float(v.float().mean()):.3f}' for v in self.valid]}; IK loop error max "
            f"{[f'{e * 1000:.3f} mm' for e in self.loop_err]}; jaw cover radius "
            f"{[f'{float(r[3]) * 1000:.2f} mm' for r in self.radii]}; yaw housings "
            f"{tuple(self.yaw_table.shape)} table, closest {float(self.yaw_table.min()) * 1000:.1f} mm",
            flush=True)

  def _fit_jaw_cover(self, k):
    """The jaws' cover capsule in JAW_FRAME coordinates, over JAW_STATES."""
    geo, m, d = self.geo, self.geo.m, self.geo.d
    arm = ARMS[k]
    q6, ok = geo.ik(k, np.array([[0.0, 0.012, 0.07] if k == 0 else [-0.045, 0.012, 0.07]]))
    assert ok[0]
    jb = _bid(m, f"{arm}/{JAW_FRAME}")
    hulls = []
    for jaw in JAW_STATES:
      geo.set_arm(k, q6[0], jaw=jaw)
      geo.forward()
      Rb, pb = d.xmat[jb].reshape(3, 3), d.xpos[jb]
      for gn in _JAW_GEOMS:
        pts, r = geom_hull(m, d, _gid(m, f"{arm}/{gn}_collision"))
        hulls.append(((pts - pb) @ Rb, r))
    return fit_cover_capsule(hulls)

  def _build_yaw_table(self):
    """Exact distance between the two yaw-housing boxes over (outer_yaw 1,
    outer_yaw 2), from MuJoCo's collision test with a margin on a copy of the
    model where only those two boxes collide. (mj_geomDistance mis-reports
    these large boxes: 0.0 for boxes ~280 mm apart.)"""
    geo, m = self.geo, self.geo.m
    mp = copy.deepcopy(m)
    g = [_gid(m, f"{a}/{YAW_BOX}") for a in ARMS]
    mp.geom_contype[:] = 0
    mp.geom_conaffinity[:] = 0
    mp.geom_contype[g[0]], mp.geom_conaffinity[g[1]] = 1, 1
    mp.geom_margin[g[0]] = mp.geom_margin[g[1]] = YAW_MARGIN
    dp = mujoco.MjData(mp)
    dp.qpos[:] = geo.d.qpos
    dp.mocap_pos[:] = geo.d.mocap_pos
    dp.mocap_quat[:] = geo.d.mocap_quat
    ranges = []
    for k in range(2):
      y = self.yaw[k][self.valid[k]]
      ranges.append((float(y.min()) - 2 * YAW_STEP, float(y.max()) + 2 * YAW_STEP))
    grids = [np.arange(r[0], r[1] + 1e-12, YAW_STEP) for r in ranges]
    a0 = geo.qadr[(ARMS[0], "outer_yaw")]
    a1 = geo.qadr[(ARMS[1], "outer_yaw")]
    D = np.full((len(grids[0]), len(grids[1])), YAW_MARGIN)
    for i, y1 in enumerate(grids[0]):
      dp.qpos[a0] = y1
      for j, y2 in enumerate(grids[1]):
        dp.qpos[a1] = y2
        mujoco.mj_kinematics(mp, dp)
        mujoco.mj_collision(mp, dp)
        if dp.ncon:
          D[i, j] = min(c.dist for c in dp.contact[:dp.ncon])
    self.yaw_lo = torch.tensor([r[0] for r in ranges], dtype=torch.float64, device=self.dev)
    self.yaw_table = torch.tensor(D, dtype=torch.float32, device=self.dev)

  # --- queries -----------------------------------------------------------------

  def capsules(self, k: int, p: torch.Tensor):
    """Arm k's capsules with its tool at p (...,3): ends (...,C,2,3), valid (...)."""
    sh = p.shape[:-1]
    ends, inside = _trilinear(self.ends[k], self.lo[k], self.spacing, p.reshape(-1, 3))
    ok = inside & (_trilinear(self.valid[k].float()[..., None], self.lo[k], self.spacing,
                              p.reshape(-1, 3))[0][:, 0] > 0.999)
    return ends.reshape(*sh, *ends.shape[1:]), ok.reshape(sh)

  def outer_yaw(self, k: int, p: torch.Tensor):
    return _trilinear(self.yaw[k][..., None], self.lo[k], self.spacing,
                      p.reshape(-1, 3))[0][:, 0].reshape(p.shape[:-1])

  def yaw_distance(self, y1: torch.Tensor, y2: torch.Tensor):
    """Bilinear lookup in the yaw-housing table (clamped at its edges)."""
    T = self.yaw_table
    g1 = ((y1.double() - self.yaw_lo[0]) / YAW_STEP).clamp(0, T.shape[0] - 1.000001)
    g2 = ((y2.double() - self.yaw_lo[1]) / YAW_STEP).clamp(0, T.shape[1] - 1.000001)
    i, j = g1.floor().long(), g2.floor().long()
    fi, fj = (g1 - i).float(), (g2 - j).float()
    return ((1 - fi) * (1 - fj) * T[i, j] + fi * (1 - fj) * T[i + 1, j]
            + (1 - fi) * fj * T[i, j + 1] + fi * fj * T[i + 1, j + 1])

  def distance(self, p1: torch.Tensor, p2: torch.Tensor):
    """Clearance between the arms with tools at p1, p2 (...,3), metres
    (negative = overlap); which pair sets it (pair_name(index)); and whether
    both positions are inside their arm's reachable task region."""
    e1, ok1 = self.capsules(0, p1)
    e2, ok2 = self.capsules(1, p2)
    C = len(CAPSULE_NAMES)
    a1, b1 = e1[..., :, None, 0, :], e1[..., :, None, 1, :]
    a2, b2 = e2[..., None, :, 0, :], e2[..., None, :, 1, :]
    dist = segment_distance(a1, b1, a2, b2) - self.radii[0][:, None] - self.radii[1][None, :]
    flat = dist.reshape(*dist.shape[:-2], C * C)
    dy = self.yaw_distance(self.outer_yaw(0, p1), self.outer_yaw(1, p2))
    flat = torch.cat([flat, dy[..., None]], -1)
    v, i = flat.min(-1)
    return v, i, ok1 & ok2

  @staticmethod
  def pair_name(i: int) -> str:
    C = len(CAPSULE_NAMES)
    if i == C * C:
      return "arm 1 yaw housing x arm 2 yaw housing"
    return f"arm 1 {CAPSULE_NAMES[i // C]} x arm 2 {CAPSULE_NAMES[i % C]}"
