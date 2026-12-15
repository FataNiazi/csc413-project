"""The static scene as signed distance functions, and what of each arm can hit it.

Only the jaws and the wrist-pitch link touch the world in the physics (the
shaft and wrist-roll pass through the peg, ring and floor), so for the scene a
tool is a set of spheres: five along each finger's cover capsule and three
along the wrist-pitch capsule. The tool orientation is fixed, so the spheres
sit at constant offsets from the tool point; there is one set with the jaw
open and one closed, measured on the CPU model.

Obstacles (env frame, from the live scene):
  post   capsule, r 2.2 mm, from the plate (6 mm) to its top at 36 mm
  plate  box 60 x 60 x 6 mm centred under the post
  floor  z = 0 (the goal square is flush with it)
  ring   when it is not being carried: a flat cylinder, r 11.43 mm (its outer
         hull), 15 mm tall, from its origin (its underside) up

A carried ring is checked against the post, plate and floor as a cylinder
hanging at a fixed offset from the tool, lowered by its tilt.
"""

from __future__ import annotations

import numpy as np
import torch

from sim import ring_peg_scene as LS  # not included (see README)

from . import arm_geometry as AG

POST_R = LS.PEG_POST_RADIUS
POST_TOP = LS.PEG_POST_TOP
POST_BOTTOM = LS.PEG_Z
PLATE_HALF = LS.PEG_PLATE_HALF
_hull, RING_BORE, _rz0, _rz1 = LS._block_section()
RING_OUT_R = float(np.linalg.norm(_hull, axis=1).max())
RING_H = float(_rz1 - _rz0)
FINGER_SPHERES = 5
PITCH_SPHERES = 3


def _box_sdf(q):
  """SDF of an axis-aligned box from per-axis |x - c| - half (...,D)."""
  return torch.linalg.norm(q.clamp_min(0.0), dim=-1) + q.amax(-1).clamp_max(0.0)


def sdf_post(x, peg):
  z = x[..., 2].clamp(POST_BOTTOM, POST_TOP - POST_R)
  d = torch.stack([x[..., 0] - peg[..., 0], x[..., 1] - peg[..., 1], x[..., 2] - z], -1)
  return torch.linalg.norm(d, dim=-1) - POST_R


def sdf_plate(x, peg):
  h = torch.tensor(PLATE_HALF, dtype=x.dtype, device=x.device)
  c = torch.stack([peg[..., 0], peg[..., 1], torch.full_like(peg[..., 0], PLATE_HALF[2])], -1)
  return _box_sdf((x - c).abs() - h)


def sdf_ring(x, ring):
  """Flat cylinder over the ring's outer hull; ring = its origin (underside centre)."""
  radial = torch.linalg.norm(x[..., :2] - ring[..., :2], dim=-1) - RING_OUT_R
  zc = ring[..., 2] + 0.5 * RING_H
  vert = (x[..., 2] - zc).abs() - 0.5 * RING_H
  return _box_sdf(torch.stack([radial, vert], -1))


class ToolBody:
  """Per arm, per jaw state (0 closed, 1 open): sphere offsets from the tool
  point (K, 3) and radii (K,)."""

  def __init__(self, geo: AG.ArmGeometry, device):
    m, d = geo.m, geo.d
    self.off = [[None, None], [None, None]]
    self.rad = [[None, None], [None, None]]
    self.bottom = [[0.0, 0.0], [0.0, 0.0]]      # lowest point below the tool, m (<0)
    for k, arm in enumerate(AG.ARMS):
      q, ok = geo.ik(k, np.array([[0.0, 0.012, 0.04] if k == 0 else [-0.045, 0.012, 0.04]]))
      assert ok[0]
      for js, jaw in ((0, 0.0), (1, 0.5)):
        geo.set_arm(k, q[0], jaw=jaw)
        geo.forward()
        tool = geo.tool(k)
        cs, rs, lows = [], [], []
        for side in ("rg", "lg"):
          hulls = [AG.geom_hull(m, d, AG._gid(m, f"{arm}/{side}{i}_collision")) for i in (1, 2, 3)]
          hulls = [(h[0] - geo.origin - tool, h[1]) for h in hulls]
          a, b, r = AG.fit_cover_capsule(hulls)
          for t in np.linspace(0.0, 1.0, FINGER_SPHERES):
            cs.append(a + t * (b - a))
            rs.append(r)
          lows.append(min(float((h[0][:, 2] - h[1]).min()) for h in hulls))
        g = AG._gid(m, f"{arm}/tool_pitch_capsule_collision")
        ax = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1]
        c = d.geom_xpos[g] - geo.origin - tool
        for t in np.linspace(-1.0, 1.0, PITCH_SPHERES):
          cs.append(c + t * ax)
          rs.append(float(m.geom_size[g][0]))
        self.off[k][js] = torch.tensor(np.array(cs), dtype=torch.float32, device=device)
        self.rad[k][js] = torch.tensor(rs, dtype=torch.float32, device=device)
        self.bottom[k][js] = min(lows)

  def spheres(self, k: int, x, jaw_open):
    """Sphere centres (...,K,3) and radii (...,K) for tool points x (...,3);
    jaw_open broadcastable to x[..., 0]."""
    jo = torch.as_tensor(jaw_open, device=x.device)
    while jo.dim() < x.dim() - 1:
      jo = jo[..., None]
    jo = jo.expand(x.shape[:-1])
    off = torch.where(jo[..., None, None], self.off[k][1], self.off[k][0])
    rad = torch.where(jo[..., None], self.rad[k][1], self.rad[k][0])
    return x[..., None, :] + off, rad


def _bcast(v, like):
  """(n,3) -> (n,1,...,1,3) matching like (n,...,3)."""
  while v.dim() < like.dim():
    v = v[:, None]
  return v


def tool_clearance(body: ToolBody, k: int, x, jaw_open, peg, ring=None, ring_on=None):
  """Smallest clearance (m) between arm k's jaws/wrist and the scene, with the
  tool at x (n,...,3). ring (n,3) is an obstacle where ring_on (n,) is set."""
  c, r = body.spheres(k, x, jaw_open)
  pg = _bcast(peg, c)
  d = torch.minimum(sdf_post(c, pg), sdf_plate(c, pg))
  d = torch.minimum(d, c[..., 2])
  if ring is not None:
    dr = sdf_ring(c, _bcast(ring, c))
    if ring_on is not None:
      on = ring_on
      while on.dim() < dr.dim():
        on = on[..., None]
      dr = torch.where(on, dr, torch.full_like(dr, 1.0))
    d = torch.minimum(d, dr)
  return (d - r).amin(-1)


def held_ring_clearance(x, ring_off, drop, peg):
  """Clearance (m) of a carried ring from the post, plate and floor, with the
  tool at x (n,...,3). ring_off (n,3): ring origin - tool; drop (n,): how far
  its lowest rim hangs below its origin (tilt)."""
  r = x + _bcast(ring_off, x)
  dr = drop
  while dr.dim() < r.dim() - 1:
    dr = dr[..., None]
  low = r[..., 2] - dr
  pg = _bcast(peg, r)
  dh = torch.linalg.norm(r[..., :2] - pg[..., :2], dim=-1)
  post = torch.maximum(dh - (RING_OUT_R + POST_R), low - POST_TOP)
  qx = (r[..., 0] - pg[..., 0]).abs() - (PLATE_HALF[0] + RING_OUT_R)
  qy = (r[..., 1] - pg[..., 1]).abs() - (PLATE_HALF[1] + RING_OUT_R)
  plate = torch.maximum(torch.maximum(qx, qy), low - 2 * PLATE_HALF[2])
  return torch.minimum(torch.minimum(post, plate), low)


def ring_drop(ring_q):
  """How far the lowest rim point sits below the ring origin's height, from its tilt."""
  q = ring_q
  cz = (1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1.0, 1.0)
  sz = torch.sqrt((1.0 - cz ** 2).clamp_min(0.0))
  return RING_OUT_R * sz
