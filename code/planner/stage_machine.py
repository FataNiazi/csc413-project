"""A batched stage machine for driving both PSMs: one copy per env, every env
in its own stage, all of them advanced together on the GPU.

A stage is one of

  goto    servo one arm's tool to a target until an xy / z gate passes, or give
          up after `steps` steps (the gate is checked BEFORE the step is taken,
          so an env that arrives moves on in the same control step);
  servo   servo one arm to a target for exactly `steps` steps (jaw closing);
  wait    hold still for `steps` steps;
  pass    nothing: run `enter` and move on at once.

`enter(sc, ids)` runs when an env enters the stage, `pre(sc, mask)` every step
before the gate is checked (e.g. to advance along a path), and `next` picks the
following stage by name or with `(sc, ids, arrived) -> stage ids`.

The servo is the scripted demo's: a P-step on each arm's integrated
Cartesian target, with the target's lead over the actual tool capped at
LEAD_MAX (the task runs without anti-windup, like the real arm, so commanding
motion against a blocked tool would otherwise wind the target up without
limit). Computed in float64 as the demo does. `clip_actions` also clips the
action to [-1, 1], as the PPO actor's is.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Callable

import torch

ARMS = ("robot", "robot2")
POS_SLICE = (slice(0, 3), slice(4, 7))
JAW_INDEX = (3, 7)
ACTION_TERM = ("cartesian_delta", "cartesian_delta_2")
POS_SCALE = 0.0005           # must match CartesianDeltaActionCfg.pos_scale
LEAD_MAX = 0.004
FOREVER = 1 << 30
MAX_CHAIN = 32               # zero-step stage transitions allowed in one control step


@dataclass
class Stage:
  name: str
  kind: str                                  # "goto" | "servo" | "wait" | "pass"
  arm: int | None = None
  steps: int = 0                             # wait/servo length; goto's max steps
  target: Callable | None = None             # (sc) -> (n, 3) tool target, env frame
  xy_tol: float | None = None
  z_tol: float | None = None
  enter: Callable | None = None              # (sc, ids) on entry
  next: Callable | str | None = None         # name, or (sc, ids, arrived) -> stage ids
  pre: Callable | None = None                # (sc, mask) every step, before the gate
  tol: Callable | None = None                # (sc) -> (xy_tol (n,), z_tol (n,)) per env
  done: Callable | None = None               # (sc) -> (n,) bool: also counts as arrived


class StageMachine:
  """Subclasses define _init_buffers, _build, _observe (a namespace with at
  least tools (n,2,3) and ring (n,3)) and optionally _reset_extra."""

  def __init__(self, env, clip_actions: bool = True, trace: bool = False):
    self.env = env
    self.n = n = env.num_envs
    self.dev = dev = env.device
    self.clip_actions = clip_actions
    self.trace = trace
    # TRACE_EVERY=N also prints env 0's target and tools every N steps.
    self.trace_every = int(os.environ.get("TRACE_EVERY", "0"))
    self.terms = [env.action_manager.get_term(t) for t in ACTION_TERM]
    self.R = [self._base_rot(a) for a in ARMS]
    z = lambda *s, dt=torch.long: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
    self.stage, self.timer, self.ep_step = z(n), z(n), z(n)
    self.jaw_open = torch.ones(n, 2, dtype=torch.bool, device=dev)
    self.stages: list[Stage] = []
    self.idx: dict[str, int] = {}
    self._init_buffers()
    self._build()
    self._next = [self._resolve_next(s) for s in self.stages]
    self.reset()

  # --- hooks ------------------------------------------------------------------

  def _init_buffers(self):
    pass

  def _build(self):
    raise NotImplementedError

  def _observe(self):
    raise NotImplementedError

  def _reset_extra(self, ids):
    pass

  def _extra_targets(self, sc, target, arm):
    """Hook: (target (n,3), arm (n,) or -1[, freeze (n,)]) for a second arm to
    servo this step (only arms the stages leave idle may be given one); freeze
    holds the stages' own arm where it is."""
    return None

  # --- setup ------------------------------------------------------------------

  def _base_rot(self, arm):
    """World -> base rotation of the arm's Cartesian action frame (yaw only)."""
    q = self.env.scene[arm].data.root_link_quat_w[0].double()
    yaw = math.atan2(2 * float(q[0] * q[3] + q[1] * q[2]), 1 - 2 * float(q[2] ** 2 + q[3] ** 2))
    c, s = math.cos(yaw), math.sin(yaw)
    return torch.tensor([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64,
                        device=self.dev)

  def _add(self, st: Stage):
    assert st.name not in self.idx, st.name
    self.idx[st.name] = len(self.stages)
    self.stages.append(st)

  def _resolve_next(self, st: Stage):
    if callable(st.next):
      return st.next
    if st.next is None:
      return None
    i = self.idx[st.next]
    return lambda sc, ids, arrived: torch.full_like(ids, i)

  def _set_jaw(self, arm, open_):
    def f(sc, ids):
      self.jaw_open[ids, arm] = open_
    return f

  # --- per step -------------------------------------------------------------------

  def _arrived(self, st: Stage, sc, m):
    err = st.target(sc) - sc.tools[:, st.arm]
    ok = m.clone()
    if st.tol is not None:
      xt, zt = st.tol(sc)
      return ok & (torch.linalg.norm(err[:, :2], dim=-1) < xt) & (err[:, 2].abs() < zt)
    if st.xy_tol is not None:
      ok &= torch.linalg.norm(err[:, :2], dim=-1) < st.xy_tol
    if st.z_tol is not None:
      ok &= err[:, 2].abs() < st.z_tol
    return ok

  def _trace_line(self, sc) -> str:
    mm = lambda v: [round(x * 1000, 1) for x in v.tolist()]  # noqa: E731
    return f"tool1 {mm(sc.tools[0, 0])} tool2 {mm(sc.tools[0, 1])} ring {mm(sc.ring[0])}"

  def _resolve(self, sc):
    """Advance every env through the stages whose gate passes now."""
    for s in torch.unique(self.stage).tolist():
      if self.stages[s].pre is not None:
        self.stages[s].pre(sc, self.stage == s)
    for _ in range(MAX_CHAIN):
      moves = []
      for s in torch.unique(self.stage).tolist():
        st = self.stages[s]
        m = self.stage == s
        if st.kind == "pass":
          fin = arrived = m
        elif st.kind in ("wait", "servo"):
          fin = arrived = m & (self.timer >= st.steps)
        else:
          timeout = m & (self.timer >= st.steps)
          arrived = self._arrived(st, sc, m)
          if st.done is not None:
            arrived = arrived | (st.done(sc) & m)
          arrived = arrived & ~timeout
          fin = arrived | timeout
        ids = fin.nonzero().flatten()
        if len(ids):
          moves.append((ids, self._next[s](sc, ids, arrived[ids])))
      if not moves:
        return
      for ids, nxt in moves:
        self.stage[ids] = nxt
        self.timer[ids] = 0
      for ids, nxt in moves:
        for ns in torch.unique(nxt).tolist():
          sub = ids[nxt == ns]
          st = self.stages[ns]
          if self.trace and bool((sub == 0).any()):
            print(f"[{int(self.ep_step[0]):5d}] {st.name:16s} {self._trace_line(sc)}", flush=True)
          if st.enter is not None:
            st.enter(sc, sub)
          if st.pre is not None:
            st.pre(sc, self.stage == ns)
    print("[stage machine] warning: stage chain did not settle within MAX_CHAIN", flush=True)

  def _lead(self, k):
    """How far arm k's integrated Cartesian target leads its actual pose (base frame)."""
    t = self.terms[k]
    q = self.env.scene[ARMS[k]].data.joint_pos[:, t._joint_ids]
    return t._ee_target_tf[:, :3, 3] - t._fk_fn(q)[:, :3, 3]

  def act(self) -> torch.Tensor:
    sc = self._observe()
    self.last_sc = sc                 # the state this step's action was computed from
    self._resolve(sc)
    target = torch.zeros(self.n, 3, device=self.dev)
    arm = torch.full((self.n,), -1, dtype=torch.long, device=self.dev)
    for s in torch.unique(self.stage).tolist():
      st = self.stages[s]
      if st.kind in ("goto", "servo"):
        m = self.stage == s
        target[m] = st.target(sc)[m]
        arm[m] = st.arm
    self.last_target, self.last_arm = target, arm
    if self.trace and self.trace_every and int(self.ep_step[0]) % self.trace_every == 0:
      mm = lambda v: [round(x * 1000, 1) for x in v.tolist()]  # noqa: E731
      print(f"        {int(self.ep_step[0]):5d} {self.stages[int(self.stage[0])].name:14s} arm "
            f"{int(arm[0]) + 1} target {mm(target[0])} {self._trace_line(sc)}", flush=True)

    extra = self._extra_targets(sc, target, arm)
    if extra is not None and len(extra) == 3 and extra[2] is not None:
      fr = extra[2] & (arm >= 0)
      if bool(fr.any()):
        here = sc.tools[torch.arange(self.n, device=self.dev), arm.clamp_min(0)]
        target = torch.where(fr[:, None], here, target)
    sources = [(target, arm)]
    if extra is not None:
      t2, a2 = extra[0], extra[1]
      sources.append((t2, torch.where(a2 != arm, a2, torch.full_like(a2, -1))))

    # In float64, as the demo computes it (numpy): the jaw grazes the post on
    # some descents, and which way it is knocked depends on the last bits.
    a = torch.zeros(self.n, 8, dtype=torch.float64, device=self.dev)
    for k in range(2):
      a[:, JAW_INDEX[k]] = torch.where(self.jaw_open[:, k], 1.0, -1.0).double()
      for tg, ar in sources:
        mk = ar == k
        if bool(mk.any()):
          P = POS_SCALE
          err = (tg.double() - sc.tools[:, k].double()) @ self.R[k].T
          ld = self._lead(k).double()
          new = ld + (err / P).clamp(-1.0, 1.0) * P
          nn = torch.linalg.norm(new, dim=-1, keepdim=True)
          new = torch.where(nn > LEAD_MAX, new * (LEAD_MAX / nn.clamp_min(1e-12)), new)
          a[mk, POS_SLICE[k]] = ((new - ld) / P)[mk]
    if self.clip_actions:
      a.clamp_(-1.0, 1.0)
    self.timer += 1
    self.ep_step += 1
    return a.float()

  # --- episodes -----------------------------------------------------------------

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.stage[ids] = 0
    self.timer[ids] = 0
    self.ep_step[ids] = 0
    self.jaw_open[ids] = True
    self._reset_extra(ids)

  def stage_name(self, ids) -> list[str]:
    return [self.stages[s].name for s in self.stage[ids].tolist()]
