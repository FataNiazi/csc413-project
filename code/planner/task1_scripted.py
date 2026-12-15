"""Task 1 by script, in every env at once: a batched port of a scripted demo (not included).

Same moves, arrival gates, retries and jaw rules as the demo, so its numbers
over many random starts are the demo's numbers, and the planner that replaces
these hand-picked moves has a like-for-like baseline:

  arm 2: park out of the way (PARK2);
  arm 1: approach the thinner wall where it crosses the jaw axis, descend,
         close, lift; on a blocked descent or a slipped grasp, back off and try
         the other wall (4 tries); carry the ring's CENTRE over the goal, set it
         down, release, back off, park (PARK1);
  arm 2: the same pick off the goal, raise clear of the post, carry over the
         peg, lower by ring height onto the post, release, back off, park.

Each env runs its own copy of that script as a stage machine. A stage is one
`goto` (servo one arm's tool to a target until an xy / z gate passes, or give up
after max steps), a fixed-length `wait` / `servo` (jaw closing), or an instant
`pass`. As in the demo, a gate is checked BEFORE the step is taken, so an env
that arrives moves on to its next stage in the same control step, and step
counts match the demo's one for one.

The servo is the demo's: a P-step on the integrated Cartesian target, with the
target's lead over the actual tool capped at LEAD_MAX (the task runs without
anti-windup, like the real arm; see the demo's lead). `clip_actions` also clips
the action to [-1, 1] as the PPO actor's is; the demo itself does not.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from task1 import dual_task1 as T1
from sim import dual_arm_scene as D  # not included (see README)
from sim import ring_peg_rewards as LR  # not included (see README)
from sim import grasp_shaping as SH  # not included (see README)
from sim import scripted_teacher as T  # not included (see README)
from sim.math import quat_apply  # not included (see README)

from .stage_machine import ARMS, FOREVER, Stage, StageMachine

# Parking spots, env frame (the demo's PARK1 / PARK2).
PARK = ((0.035, 0.012, 0.100), (-0.085, 0.012, 0.100))
SETTLE_STEPS = 25          # the demo's 10-step post-reset settle + wait(15)
PICK_TRIES = 4


def _pad_geoms(env, arm: str):
  cache = getattr(env, "_planning_pad_geoms", None)
  if cache is None:
    cache = env._planning_pad_geoms = {}
  if arm not in cache:
    import mujoco

    m = env.sim.mj_model
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
    cache[arm] = tuple(
      torch.tensor([i for i, n in enumerate(names) if n.startswith(f"{arm}/{s}") and "_collision" in n],
                   device=env.device) for s in ("lg", "rg"))
  return cache[arm]


def jaw_axis(env, arm: str) -> torch.Tensor:
  """(n, 2) world-xy closing axis of this arm's jaw, per env, from its pad geoms
  NOW. Live, as the demo's jaw_axis is: dual_task1_staged._jaw_axis caches it
  when the env is built, before the arm has settled into its reset pose, and
  that value is ~12 deg off the settled one (165 vs 177 deg)."""
  lg, rg = _pad_geoms(env, arm)
  gx = env.sim.data.geom_xpos
  v = (gx[:, rg].mean(1) - gx[:, lg].mean(1))[:, :2]
  return v / torch.linalg.norm(v, dim=-1, keepdim=True)


def grip_candidates(env, ring, ring_q, arm: str):
  """(P (n,2,3), wall thickness (n,2)): the two places the ring wall crosses
  this arm's (fixed) jaw axis, at mid-wall and the teacher's grip height,
  rotated by the ring's full orientation. the demo's grasp_point, vectorised."""
  tab, bore = SH._radius_table(env)
  ax = jaw_axis(env, arm)
  jaw_ang = torch.atan2(ax[:, 1], ax[:, 0])
  q = ring_q
  yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                    1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  K = tab.shape[0]
  pts, thick = [], []
  for flip in (0.0, math.pi):
    la = jaw_ang + flip - yaw
    idx = ((la % (2 * math.pi)) / (2 * math.pi) * K).long() % K
    th = (tab[idx] - bore).clamp_min(1e-4)
    r = bore + th * T.GRIP_FRAC
    local = torch.stack([r * torch.cos(la), r * torch.sin(la),
                         torch.full_like(la, T.GRASP_LOCAL_Z)], dim=-1)
    pts.append(ring + quat_apply(q, local))
    thick.append(th)
  return torch.stack(pts, dim=1), torch.stack(thick, dim=1)


class ScriptedTask1(StageMachine):
  """The demo's Task 1 script, one stage machine per env."""

  def __init__(self, env, clip_actions: bool = False, trace: bool = False):
    super().__init__(env, clip_actions=clip_actions, trace=trace)

  def _init_buffers(self):
    n, dev = self.n, self.dev
    z = lambda *s, dt=torch.long: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
    self.park = [torch.tensor(p, device=dev).expand(n, 3) for p in PARK]
    self.k = z(n)                                   # grasp try in the current pick
    self.held = z(n, 3, dt=torch.float32)           # grasp point latched at close
    self.fix = z(n, 3, dt=torch.float32)            # fixed target latched at entry
    self.zfix = z(n, dt=torch.float32)              # carry height latched at entry
    self.z0 = z(n, dt=torch.float32)                # ring z when the lift started
    # arm 1 picked it up, ring on the goal after arm 1, arm 2 picked it up
    self.ok = z(n, 3, dt=torch.bool)
    self.retries = z(n, 2)

  def _goto_tool_z(self, sc, ids, arm, z=T.APPROACH_Z):
    self.fix[ids] = torch.cat([sc.tools[ids, arm, :2],
                               torch.full((len(ids), 1), z, device=self.dev)], -1)

  def _over(self, sc, arm, xy, z):
    """Tool target that puts the held ring's CENTRE over xy (the tool grips the
    wall, ~7 mm off centre), live."""
    return torch.cat([xy + sc.tools[:, arm, :2] - sc.ring[:, :2], z[:, None]], -1)

  def grasp(self, sc, arm):
    """The try-k grasp point: thinnest wall first, then the other one."""
    P, thick = sc.grips[arm]
    order = torch.argsort(thick, dim=1, stable=True)
    pick = order.gather(1, (self.k % 2)[:, None]).squeeze(1)
    return P[torch.arange(self.n, device=self.dev), pick]

  def _pick(self, a: int, p: str, on_ok: str, on_fail: str):
    """the demo's pick for arm a, as stages named p_*."""
    S, idx = self._add, self.idx
    tol_app = 2e-3

    def reset_k(sc, ids):
      self.k[ids] = 0

    def next_try(sc, ids, arrived):
      self.k[ids] += 1
      self.retries[ids, a] += 1
      return torch.where(self.k[ids] < PICK_TRIES, idx[f"{p}_approach"], idx[on_fail])

    def latch_held(sc, ids):
      self.jaw_open[ids, a] = False
      self.held[ids] = self.grasp(sc, a)[ids]

    def start_lift(sc, ids):
      self.z0[ids] = sc.ring[ids, 2]
      self.fix[ids] = self.held[ids] + torch.tensor([0.0, 0.0, T.LIFT_RISE], device=self.dev)

    def lifted(sc, ids, arrived):
      ok = sc.holding[ids, a] & (sc.ring[ids, 2] > self.z0[ids] + 0.5 * T.LIFT_RISE)
      self.ok[ids, 0 if a == 0 else 2] = ok
      return torch.where(ok, idx[on_ok], idx[f"{p}_reopen"])

    def reopen(sc, ids):
      self.jaw_open[ids, a] = True
      self._goto_tool_z(sc, ids, a)

    def approach_target(sc):
      g = self.grasp(sc, a)
      return torch.cat([g[:, :2], torch.full_like(g[:, 2:], T.APPROACH_Z)], -1)

    S(Stage(f"{p}_pick", "pass", enter=reset_k, next=f"{p}_approach"))
    S(Stage(f"{p}_approach", "goto", a, 500, approach_target, T.XY_TOL, tol_app,
            enter=self._set_jaw(a, True), next=f"{p}_descend"))
    S(Stage(f"{p}_descend", "goto", a, T.RETRY_STEPS, lambda sc: self.grasp(sc, a), 2.0e-3, 1.5e-3,
            next=lambda sc, ids, arr: torch.where(arr, idx[f"{p}_close"], idx[f"{p}_backup"])))
    S(Stage(f"{p}_backup", "goto", a, 500, lambda sc: self.fix, None, tol_app,
            enter=lambda sc, ids: self._goto_tool_z(sc, ids, a), next=next_try))
    S(Stage(f"{p}_close", "servo", a, T.CLOSE_STEPS, lambda sc: self.held,
            enter=latch_held, next=f"{p}_lift"))
    S(Stage(f"{p}_lift", "goto", a, 500, lambda sc: self.fix, None, T.Z_TOL,
            enter=start_lift, next=lifted))
    S(Stage(f"{p}_reopen", "goto", a, 500, lambda sc: self.fix, None, tol_app,
            enter=reopen, next=f"{p}_reopen_wait"))
    S(Stage(f"{p}_reopen_wait", "wait", steps=30, next=next_try))

  def _build(self):
    S, idx = self._add, self.idx
    S(Stage("settle", "wait", steps=SETTLE_STEPS, next="park2"))
    S(Stage("park2", "goto", 1, 600, lambda sc: self.park[1], 2e-3, 2e-3, next="a1_pick"))

    # --- arm 1: off the peg, onto the goal ---
    self._pick(0, "a1", on_ok="a1_carry", on_fail="a1_park")

    def latch_zfix(arm):
      def f(sc, ids):
        self.zfix[ids] = sc.tools[ids, arm, 2]
      return f

    S(Stage("a1_carry", "goto", 0, 800,
            lambda sc: self._over(sc, 0, sc.goal[:, :2], self.zfix), T.GOAL_XY_TOL,
            enter=latch_zfix(0), next="a1_setdown"))
    S(Stage("a1_setdown", "goto", 0, 500,
            lambda sc: self._over(sc, 0, sc.goal[:, :2], torch.full_like(self.zfix, T.PLACE_Z)),
            None, T.Z_TOL, next="a1_release"))
    S(Stage("a1_release", "wait", steps=T.RELEASE_STEPS, enter=self._set_jaw(0, True),
            next="a1_backoff"))
    S(Stage("a1_backoff", "goto", 0, 500, lambda sc: self.fix, None, 2e-3,
            enter=lambda sc, ids: self._goto_tool_z(sc, ids, 0), next="a1_park"))

    def record_on_goal(sc, ids):
      self.ok[ids, 1] = sc.on_goal[ids]

    S(Stage("a1_park", "goto", 0, 600, lambda sc: self.park[0], 2e-3, 2e-3,
            enter=record_on_goal,
            next=lambda sc, ids, arr: torch.where(self.ok[ids, 0], idx["a2_pick"], idx["a2_park"])))

    # --- arm 2: off the goal, back onto the peg ---
    self._pick(1, "a2", on_ok="a2_raise", on_fail="a2_park")

    def start_raise(sc, ids):
      lift = (LR.CLEAR_Z + 0.006 - sc.ring[ids, 2]).clamp_min(0.0)
      self.fix[ids] = sc.tools[ids, 1] + torch.stack(
        [torch.zeros_like(lift), torch.zeros_like(lift), lift], -1)

    S(Stage("a2_raise", "goto", 1, 500, lambda sc: self.fix, None, T.Z_TOL,
            enter=start_raise, next="a2_carry"))
    S(Stage("a2_carry", "goto", 1, 900,
            lambda sc: self._over(sc, 1, sc.peg[:, :2], self.zfix), 0.6e-3,
            enter=latch_zfix(1), next="a2_lower"))
    # Live in xy (bore centred on the post), by RING height in z.
    S(Stage("a2_lower", "goto", 1, 900,
            lambda sc: self._over(sc, 1, sc.peg[:, :2],
                                  sc.tools[:, 1, 2] - (sc.ring[:, 2] - LR.Z_REST)),
            None, 0.8e-3, next="a2_release"))
    S(Stage("a2_release", "wait", steps=T.RELEASE_STEPS, enter=self._set_jaw(1, True),
            next="a2_backoff"))
    S(Stage("a2_backoff", "goto", 1, 500, lambda sc: self.fix, None, 2e-3,
            enter=lambda sc, ids: self._goto_tool_z(sc, ids, 1), next="a2_park"))
    S(Stage("a2_park", "goto", 1, 300, lambda sc: self.park[1], 3e-3, 3e-3, next="end_wait"))
    S(Stage("end_wait", "wait", steps=40, next="done"))
    S(Stage("done", "wait", steps=FOREVER))

  # --- per step -------------------------------------------------------------

  def _observe(self):
    env = self.env
    o = env.scene.env_origins
    blk = env.scene["block"]
    ring = blk.data.root_link_pos_w - o
    ring_q = blk.data.root_link_quat_w
    return SimpleNamespace(
      tools=torch.stack([D.tool_pos(env, asset_name=a) for a in ARMS], dim=1),
      ring=ring, ring_q=ring_q,
      goal=env.scene["goal"].data.root_link_pos_w - o,
      peg=env.scene["peg"].data.root_link_pos_w - o,
      holding=T1._holding(env),
      on_goal=LR.block_at_goal(env),
      grips=[grip_candidates(env, ring, ring_q, a) for a in ARMS],
    )

  # --- episodes -----------------------------------------------------------------

  def _reset_extra(self, ids):
    self.k[ids] = 0
    self.held[ids] = 0.0
    self.fix[ids] = 0.0
    self.zfix[ids] = 0.0
    self.z0[ids] = 0.0
    self.ok[ids] = False
    self.retries[ids] = 0

  def snapshot(self, ids: list[int]) -> list[dict]:
    """Where each env's script is (call before reset())."""
    st = self.stage[ids].tolist()
    ok = self.ok[ids].tolist()
    rt = self.retries[ids].tolist()
    return [{"stage": self.stages[s].name, "arm1_picked": o[0], "ring_on_goal": o[1],
             "arm2_picked": o[2], "retries": r} for s, o, r in zip(st, ok, rt)]
