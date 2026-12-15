"""Grasp planning for the fixed-orientation jaw: where on the ring, and how deep.

The jaw closes along a fixed world axis, so a grasp is a line parallel to that
axis that crosses the ring wall; the demo / teacher only use the line through
the ring's centre (two crossings) at a fixed height. Two facts make that fail:

  * the open fingers are slanted, so the jaw is narrower near its root: at the
    teacher's grasp height the ring's top edge meets the fingers where they are
    only ~1.9 mm apart, while the wall along the jaw axis is 1.2 mm thick
    through a face but up to 5.4 mm through a corner. A thick crossing stops
    the jaw on the wall's top edge, short of the grasp, and the grip slips;
  * on the side the ring is pushed towards, the inner open finger comes down
    on the post.

So each env gets M = 3 x 2 candidate lines (offset sideways from
the centre, either direction along the jaw axis). For each: the wall's
thickness along the jaw axis at its first crossing (from the ring's actual
cross-section: outside the bore, inside the outer hull), the lowest tool
height at which the open jaw's inner gap (measured from the finger geoms) fits
that wall with FIT_CLEAR either side, and how well the open fingers clear the
post on the way down. Ranked: post-clear candidates first (deepest grip, then
nearest the centre line), the rest by post clearance.
"""

from __future__ import annotations

import math
import os

import mujoco
import numpy as np
import torch

from sim import ring_peg_scene as LS  # not included (see README)
from sim import scripted_teacher as T  # not included (see README)
from sim.math import quat_apply  # not included (see README)

from . import arm_geometry as AG
from . import obstacles as OB

OFFSETS = {k: (-0.004, -0.002, 0.0, 0.002, 0.004) for k in (0, 1)}   # sideways, m
FIT_CLEAR = 0.0003           # open-jaw clearance either side of the wall
POST_OK = 0.0005             # open fingers must clear the post by this on the way down
MAX_THICK = 0.0060           # thicker crossings are not graspable
# Grasp height (tool point above the ring's underside), mm; "fit" = the lowest
# at which the open jaw fits the wall (jaw_gap_profile). Measured over 256 envs
# per setting (first-try lift / ring set on the goal): 10.3 mm (the teacher's,
# from human demos) 0.977 / 0.977, 11.3 0.980 / 0.973, 12.3 0.969 / 0.945,
# 13.3 0.938 / 0.938, fit 0.980 / 0.969. Higher grips are shallower and slip;
# the fingers bend and the ring yields enough that the low grip works.
GRASP_Z = os.environ.get("PLAN_GRASP_Z_MM", f"{T.GRASP_LOCAL_Z * 1000:.2f}")
S_MAX, S_STEP = 0.013, 0.00005


def _surface(m, d, g, h=0.00005):
  c, R, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
  if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
    ax = [np.linspace(-s[i], s[i], max(2, int(2 * s[i] / h) + 1)) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    G = G[(np.abs(np.abs(G) - s) < 1e-12).any(1)]
    return c + G @ R.T
  r, hl = s[0], s[1]
  pts = []
  th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
  for z in np.linspace(-hl - r, hl + r, 200):
    rr = r if abs(z) <= hl else math.sqrt(max(r * r - (abs(z) - hl) ** 2, 0.0))
    pts.append(np.stack([rr * np.cos(th), rr * np.sin(th), np.full_like(th, z)], 1))
  return c + np.concatenate(pts) @ R.T


def jaw_gap_profile(geo: AG.ArmGeometry, k: int, levels):
  """Open jaw's inner gap (m) at heights `levels` (m) above the tool point."""
  m, d = geo.m, geo.d
  q, ok = geo.ik(k, np.array([[0.0, 0.012, 0.04] if k == 0 else [-0.045, 0.012, 0.04]]))
  geo.set_arm(k, q[0], jaw=0.5)
  geo.forward()
  tool = geo.tool(k)
  L = np.concatenate([_surface(m, d, AG._gid(m, f"{AG.ARMS[k]}/lg{i}_collision")) for i in (1, 2, 3)])
  R = np.concatenate([_surface(m, d, AG._gid(m, f"{AG.ARMS[k]}/rg{i}_collision")) for i in (1, 2, 3)])
  L, R = L - geo.origin - tool, R - geo.origin - tool
  u = R.mean(0) - L.mean(0)
  u[2] = 0.0
  u /= np.linalg.norm(u)
  gap = []
  for z in levels:
    sl, sr = np.abs(L[:, 2] - z) < 0.00015, np.abs(R[:, 2] - z) < 0.00015
    gap.append((R[sr] @ u).min() - (L[sl] @ u).max() if sl.any() and sr.any() else 0.0)
  return np.array(gap)


class GraspPlanner:

  def __init__(self, env, geo: AG.ArmGeometry, body: OB.ToolBody):
    self.env, self.body, self.dev = env, body, env.device
    hull, bore, _, _ = LS._block_section()
    h = np.asarray(hull, dtype=np.float64)
    if np.cross(h[1] - h[0], h[2] - h[1]) < 0:            # make it counter-clockwise
      h = h[::-1].copy()
    self.hull_a = torch.tensor(h, dtype=torch.float32, device=self.dev)
    self.hull_e = torch.tensor(np.roll(h, -1, 0) - h, dtype=torch.float32, device=self.dev)
    self.bore = float(bore)
    self.offsets_k = [torch.tensor(OFFSETS[k], dtype=torch.float32, device=self.dev) for k in range(2)]
    assert len(OFFSETS[0]) == len(OFFSETS[1])
    self.s = torch.arange(0.0, S_MAX, S_STEP, device=self.dev)
    # Tool height above which the ring's top edge (at that level above the
    # tool) still fits a wall of thickness t: u_max(t), tabulated over t.
    lev = np.arange(0.0, 0.0062, 0.0001)
    self.u_max = []
    for k in range(2):
      gap = jaw_gap_profile(geo, k, lev)
      # Monotone from the tip up to the narrowest point.
      stop = int(np.argmin(gap[: int(0.0052 / 0.0001)]))
      gap, lv = np.minimum.accumulate(gap[: stop + 1]), lev[: stop + 1]
      ts = np.arange(0.0, 0.008, 0.0001)
      um = np.array([lv[gap >= t + 2 * FIT_CLEAR].max() if (gap >= t + 2 * FIT_CLEAR).any() else -1.0
                     for t in ts])
      self.u_max.append(torch.tensor(um, dtype=torch.float32, device=self.dev))
    self.M = 2 * len(OFFSETS[0])

  def _inside(self, p):
    """Ring material at ring-frame points p (...,2): outside the bore, inside the hull."""
    rel = p[..., None, :] - self.hull_a                       # (...,H,2)
    cross = self.hull_e[..., 0] * rel[..., 1] - self.hull_e[..., 1] * rel[..., 0]
    return (cross >= 0).all(-1) & (torch.linalg.norm(p, dim=-1) >= self.bore)

  def candidates(self, sc, k: int, jaw_axis):
    """Grasp tool points (n,M,3), wall thickness (n,M), valid (n,M) for arm k.
    jaw_axis (n,2) world xy."""
    q = sc.ring_q
    yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                      1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    c, s_ = torch.cos(-yaw), torch.sin(-yaw)
    u = torch.stack([c * jaw_axis[:, 0] - s_ * jaw_axis[:, 1], s_ * jaw_axis[:, 0] + c * jaw_axis[:, 1]], -1)
    nrm = torch.stack([-u[:, 1], u[:, 0]], -1)
    sig = torch.tensor([1.0, -1.0], device=self.dev)
    # (n, 2, E, S, 2) points along each candidate line
    base = self.offsets_k[k][None, None, :, None, None] * nrm[:, None, None, None, :]
    dirn = sig[None, :, None, None, None] * u[:, None, None, None, :]
    pts = base + self.s[None, None, None, :, None] * dirn
    mat = self._inside(pts)                                    # (n,2,E,S)
    S = mat.shape[-1]
    idx = torch.arange(S, device=self.dev).expand_as(mat)
    first = torch.where(mat, idx, torch.full_like(idx, S)).amin(-1)          # (n,2,E)
    after = mat & (idx >= first[..., None])
    # end of the first run of material: first non-material index after `first`
    gapi = torch.where(~mat & (idx > first[..., None]), idx, torch.full_like(idx, S)).amin(-1)
    valid = first < S
    s_in = first.float() * S_STEP
    s_out = gapi.clamp_max(S - 1).float() * S_STEP
    thick = (s_out - s_in).clamp_min(0.0)
    smid = 0.5 * (s_in + s_out)
    del after
    loc = base[..., 0, :] + smid[..., None] * dirn[..., 0, :]                # (n,2,E,2)
    tbl = self.u_max[k]
    ti = (thick / 0.0001).round().long().clamp(0, len(tbl) - 1)
    um = tbl[ti]
    valid &= (um >= 0) & (thick <= MAX_THICK)
    if GRASP_Z == "fit":
      zl = torch.maximum(torch.full_like(thick, T.GRASP_LOCAL_Z), OB.RING_H - um.clamp_min(0.0))
    else:
      zl = torch.full_like(thick, float(GRASP_Z) / 1000.0)
      valid = (first < S) & (thick <= MAX_THICK)
    local = torch.cat([loc, zl[..., None]], -1).reshape(q.shape[0], self.M, 3)
    P = sc.ring[:, None, :] + quat_apply(q.repeat_interleave(self.M, 0), local.reshape(-1, 3)).reshape(-1, self.M, 3)
    return P, thick.reshape(-1, self.M), valid.reshape(-1, self.M), zl.reshape(-1, self.M)

  def rank(self, sc, k: int, jaw_axis, ids, place=None):
    """Candidate indices per env (len(ids), M), best first; the points; which
    are good. place = (xy (m,2), ring z at the top (m,), ring z at the bottom
    (m,)): where the ring will be lowered with this grip; a candidate is then
    only good if the closed jaw and wrist also clear the post and plate all the
    way down (arm 2's wrist leans ~4-8 mm towards -x: gripped on the wrong
    side, it lands on the post before the ring is centred on it)."""
    P, thick, valid, zl = self.candidates(sc, k, jaw_axis)
    P, thick, valid, zl = P[ids], thick[ids], valid[ids], zl[ids]
    S = 24
    t = torch.linspace(0.0, 1.0, S, device=self.dev)
    ztop = torch.maximum(torch.full_like(P[..., 2], OB.POST_TOP + 0.005), P[..., 2])
    z = ztop[..., None] + t * (P[..., 2:3] - ztop[..., None])
    X = torch.cat([P[:, :, None, :2].expand(-1, -1, S, -1), z[..., None]], -1)
    cl = OB.tool_clearance(self.body, k, X, True, sc.peg[ids]).amin(-1)      # (m,M)
    if place is not None:
      xy, z_hi, z_lo = place
      off = sc.ring[ids][:, None] - P                                          # ring - tool
      rz = z_hi[:, None] + t[None] * (z_lo - z_hi)[:, None]                    # (m,S) ring heights
      Xp = torch.cat([(xy[:, None] - off[..., :2])[:, :, None].expand(-1, -1, S, -1),
                      (rz[:, None] - off[..., 2:3]).unsqueeze(-1)], -1)        # (m,M,S,3)
      clp = OB.tool_clearance(self.body, k, Xp, False, sc.peg[ids]).amin(-1)
      cl = torch.minimum(cl, clp)
    good = valid & (cl >= POST_OK)
    off_ = self.offsets_k[k].repeat(2).abs()[None]
    # Clear first: deepest grip, then thinnest wall, then nearest the centre
    # line. (Tried and measured worse over 512 episodes: centre line first,
    # per-arm offset subsets, and ranking by contact angle against the outer
    # hull / bore circle -- the ring collides as 12 box sectors, not that shape.)
    score = torch.where(good, zl + 0.2 * thick + 0.05 * off_, 1.0 - cl + 10.0 * (~valid).float())
    return score.argsort(1), P, good
