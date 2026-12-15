"""Batched path planning in tool space, cuRobo / cuArms style: generate many
candidate paths per env at once, check every one of them for collisions in a
few large GPU batches, keep the fastest collision-free one.

A path from A to B is a polyline A -> (A.xy, h1) -> (B.xy, h2) -> B: h1 = A.z
and h2 = B.z is the straight line, h1 = A.z alone a diagonal then a drop, h2 =
B.z alone a rise then a diagonal, and both raised an up-over-down at a cruise
height. Heights come from A.z, B.z and LEVELS, so (len(LEVELS) + 2)^2
candidates per env. Each is sampled densely and scored by a caller-supplied
clearance function (the scene, the other arm, a carried ring); its cost is its
duration under the action limit (0.5 mm per step per axis) plus a settle cost
per corner.

Standby spots for the idle arm are picked the same way from a grid of
candidates: the cheapest (time to get there + time from there to where the arm
goes next) whose clearance from the other arm's whole predicted path is enough.
"""

from __future__ import annotations

import torch

from .stage_machine import POS_SCALE

LEVELS = (0.025, 0.035, 0.045, 0.055, 0.065, 0.080)
SAMPLES = 40                 # per segment (<= ~2.5 mm apart on a 100 mm segment)
CORNER_STEPS = 6
CHUNK = 64                   # envs per batch
END_FREE = 0.0025            # path length at each end exempt from the margin


def polylines(A, B, levels=LEVELS):
  """(n, C, 4, 3) candidate polylines from A (n,3) to B (n,3)."""
  n = A.shape[0]
  L = torch.tensor(levels, dtype=A.dtype, device=A.device).expand(n, -1)
  H = torch.cat([A[:, 2:3], B[:, 2:3], L], 1)
  M = H.shape[1]
  h1 = torch.maximum(H, A[:, 2:3])[:, :, None].expand(n, M, M).reshape(n, M * M)
  h2 = torch.maximum(H, B[:, 2:3])[:, None, :].expand(n, M, M).reshape(n, M * M)
  C = M * M
  W1 = torch.cat([A[:, None, :2].expand(n, C, 2), h1[..., None]], -1)
  W2 = torch.cat([B[:, None, :2].expand(n, C, 2), h2[..., None]], -1)
  return torch.stack([A[:, None].expand(n, C, 3), W1, W2, B[:, None].expand(n, C, 3)], 2)


def sample(W, S=SAMPLES):
  """(..., P, 3) polylines -> (..., (P-1)*S, 3) points along them."""
  t = torch.linspace(0.0, 1.0, S, dtype=W.dtype, device=W.device)[:, None]
  a, b = W[..., :-1, None, :], W[..., 1:, None, :]
  pts = a + t * (b - a)
  return pts.reshape(*W.shape[:-2], -1, 3)


def steps(W):
  """Duration (control steps) of polylines (..., P, 3) under the per-axis limit."""
  d = (W[..., 1:, :] - W[..., :-1, :]).abs().amax(-1)
  return (d / POS_SCALE).sum(-1) + CORNER_STEPS * (d > 1e-4).sum(-1)


def plan_move(A, B, clear_fn, margin, levels=LEVELS, chunk=CHUNK):
  """Fastest candidate polyline from A to B (n,3) whose clearance stays >=
  margin; if none does, the one with the most clearance.

  clear_fn(X, ids) -> (len(ids), C, S) clearance for points X (len(ids), C, S, 3)
  of the envs `ids` (indices into A/B). The first and last END_FREE of a path
  are exempt (it may start or end close to something on purpose; the caller
  checks the arm-vs-arm clearance over the whole path itself). Returns W
  (n,4,3), ok (n,), clearance (n,), steps (n,)."""
  n = A.shape[0]
  out_W = torch.zeros(n, 4, 3, dtype=A.dtype, device=A.device)
  out_ok = torch.zeros(n, dtype=torch.bool, device=A.device)
  out_cl = torch.zeros(n, dtype=A.dtype, device=A.device)
  out_t = torch.zeros(n, dtype=A.dtype, device=A.device)
  for s in range(0, n, chunk):
    ids = torch.arange(s, min(n, s + chunk), device=A.device)
    W = polylines(A[ids], B[ids], levels)
    X = sample(W)
    cl = clear_fn(X, ids)
    # A path may start or end inside the margin (leaving a grasp, arriving to
    # set down): only its middle is held to it.
    seg = torch.linalg.norm(X[..., 1:, :] - X[..., :-1, :], dim=-1)
    arc = torch.cat([torch.zeros_like(seg[..., :1]), seg.cumsum(-1)], -1)
    free = (arc < END_FREE) | (arc[..., -1:] - arc < END_FREE)
    cl = torch.where(free, torch.full_like(cl, float("inf")), cl).amin(-1)
    t = steps(W)
    ok = cl >= margin
    cost = torch.where(ok, t, torch.full_like(t, float("inf")))
    best = torch.where(ok.any(1), cost.argmin(1), cl.argmax(1))
    r = torch.arange(len(ids), device=A.device)
    out_W[ids], out_ok[ids] = W[r, best], ok[r, best]
    out_cl[ids], out_t[ids] = cl[r, best], t[r, best]
  return out_W, out_ok, out_cl, out_t


def straight_steps(A, B):
  return (B - A).abs().amax(-1) / POS_SCALE


def choose_standby(cands, cur, nxt, clear_fn, margin, chunk=16, soft=0.006, per_m=15000.0):
  """Pick a standby spot per env from cands (Q,3): least
  steps(cur -> spot) + steps(spot -> nxt) among spots with clearance >= margin
  (else the most clearance), plus per_m steps per metre of clearance short of
  margin + soft (roomier spots win when they cost little more).
  clear_fn(X (m,Q,3), ids) -> (m,Q) clearance. Returns spot (n,3), ok (n,),
  clearance (n,)."""
  n = cur.shape[0]
  out = torch.zeros(n, 3, dtype=cur.dtype, device=cur.device)
  out_ok = torch.zeros(n, dtype=torch.bool, device=cur.device)
  out_cl = torch.zeros(n, dtype=cur.dtype, device=cur.device)
  for s in range(0, n, chunk):
    ids = torch.arange(s, min(n, s + chunk), device=cur.device)
    X = cands[None].expand(len(ids), -1, -1)
    cl = clear_fn(X, ids)
    cost = straight_steps(cur[ids][:, None], X) + straight_steps(X, nxt[ids][:, None])
    cost = cost + per_m * (margin + soft - cl).clamp_min(0.0)
    ok = cl >= margin
    cost = torch.where(ok, cost, torch.full_like(cost, float("inf")))
    best = torch.where(ok.any(1), cost.argmin(1), cl.argmax(1))
    r = torch.arange(len(ids), device=cur.device)
    out[ids], out_ok[ids], out_cl[ids] = X[r, best], ok[r, best], cl[r, best]
  return out, out_ok, out_cl


def densify(P, S=8):
  """(n, K, 3) key points -> (n, (K-1)*S, 3) points along the polyline through them."""
  return sample(P, S)
