"""Task 1 by planner, no RL: the demo's task skeleton and fixed jaw rules, with
every move and every task point computed from the scene instead of hand-picked.

What is planned (per env, batched on the GPU):

  grasp side   of the two places the ring wall crosses the (fixed) jaw axis,
               the one whose open fingers clear the post best on the way down
               (the demo takes the thinner wall and lands a finger on the post
               about half the time); the thinner wall breaks ties
  pre-grasp    the lowest point above the grasp from which the open jaw clears
               the ring, post and plate (the demo always starts at 71 mm)
  lift         straight up until the ring's underside clears the post top
  moves        between task points: the fastest of ~64 candidate polylines
               whose jaws/wrist clear the post, plate, floor and ring, whose
               carried ring clears the post, plate and floor, and whose whole
               arm keeps ARM_MARGIN from the other arm (paths.plan_move,
               arm_geometry.ArmDistanceModel)
  standby      where the idle arm waits: the cheapest spot whose whole arm
               keeps ARM_MARGIN from everything the working arm will sweep
               (its predicted path for both grasp sides) and from the ring it
               carries (the demo parks at fixed PARK1 / PARK2)

Coordination here is sequential, as in the demo: the idle arm goes to its
standby first, then the working arm runs its whole phase. If a move of the
working arm cannot keep ARM_MARGIN from the idle arm where it stands, the idle
arm first makes way (a new standby against that move). A safety layer runs
every step: where the two arms are closer than SAFE, the idle arm backs off.
(Overlapping the two arms' phases is the next step.)

Fixed rules, as in the demo: close the jaw at the grasp point and hold it
CLOSE_STEPS; lift and check both pads hold a risen ring, else reopen and try
the next grasp candidate (4 tries); open the jaw once the ring is down (on the
goal by ring height, on the post by ring height) and hold RELEASE_STEPS. New
rules: an insertion that stalls above the post backs up 4 mm and re-centres
(3 times); a seated ring is centred on the post before letting go (the success
test allows 3.89 mm off-axis, and a ring pushed against the post sits 3.8-3.9
mm off it); live set-down / insertion corrections stay within LIVE_REACH of
where the carry ended, and a ring dropped on the way is let go, not chased.
"""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import torch

from task1 import dual_task1 as T1
from sim import dual_arm_scene as D  # not included (see README)
from sim import ring_peg_rewards as LR  # not included (see README)
from sim import scripted_teacher as T  # not included (see README)

from . import arm_geometry as AG
from . import obstacles as OB
from . import paths as PA
from .arm_geometry import segment_distance
from .grasp import GraspPlanner
from .stage_machine import ARMS, FOREVER, Stage, StageMachine
from .task1_scripted import jaw_axis

STATIC_MARGIN = 0.002        # jaws / wrist vs post, plate, floor, ring
RING_MARGIN = 0.002          # carried ring vs post, plate, floor
ARM_MARGIN = 0.005           # arm vs arm (the model errs by < 0.8 mm; tracking adds some)
RING_ARM_MARGIN = 0.003      # carried ring vs the other arm
PASS_TOL = 0.0015            # pass-through tolerance at a path's corners
RING_LIFT = OB.POST_TOP + 0.003       # ring underside when it is clear of the post
GOAL_HOVER = 0.003           # ring underside above the goal before setting it down
SET_RING_Z = 0.0005          # ring underside when set down
RING_OFF_GOAL = 0.004        # arm 2 lifts the ring this far off the goal before carrying
SETTLE_STEPS = 10
PICK_TRIES = 4
UNJAMS = 3
STANDBY_EXTRA = 0.003        # standbys are chosen against PREDICTED paths: extra margin
MAX_YIELDS = 4               # times per episode the idle arm may be asked to make way
REPICKS = 2                  # times arm 1 picks the ring up again if it is not on the goal
# Overlap (step 4): the idle arm moves while the working arm works, kept out of
# the space the working arm will still sweep (a reservation, so no timing is
# assumed). PLAN_OVERLAP=0 gives the sequential version back.
OVERLAP = os.environ.get("PLAN_OVERLAP", "1") == "1"
# Robustness test: PLAN_RING_NOISE="pos_mm,yaw_deg" makes the planner see a
# noisy ring pose, like a camera estimate: each episode it is off by a fixed
# random offset (calibration error, Gaussian with that sigma in x, y, z and
# yaw), and each step it wobbles by the same sigma again (frame noise). Only the
# planner's view changes; the physics, the contact flags and the scoring use
# the true pose. Drawn from its own generator, so the env's random starts are
# the same as without noise.
RING_NOISE = tuple(float(x) for x in os.environ.get("PLAN_RING_NOISE", "0,0").split(","))
GATE_EVERY = 5               # steps between re-checks of how far a held-back arm may go
GATE_S = 20                  # samples per path segment for that check
SWEEP_PTS = 160              # points kept of an arm's reserved sweep
RING_PTS = 96
BIG = 1 << 20
GATE_EXTRA = 0.001           # a held-back arm keeps this much more than ARM_MARGIN (tracking lag)
SAFE = 0.003                 # clearance (actual positions) below which the safety layer acts
NUDGE = 0.003                # how far ahead the backing-off target is set
SETDOWN_SPREAD = 0.003       # set-down / insertion is corrected live: predict it +- this in xy
LIVE_REACH = 0.005           # live set-down / insertion corrections stay this close to the carry's end
CENTER_TOL = 0.0015          # seated ring centred on the post to this before letting go
CENTER_LIFT = 0.0015         # ...lifted this far off its seat while centring
_DIRS = torch.tensor([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                      if (i, j, k) != (0, 0, 0)], dtype=torch.float32)
_DIRS = _DIRS / torch.linalg.norm(_DIRS, dim=-1, keepdim=True)
_SPREAD = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 1, 0], [1, -1, 0],
                        [-1, 1, 0], [-1, -1, 0]], dtype=torch.float32)
STALL_STEPS = 50
STALL_PROGRESS = 0.0003
RING_SPHERE = math.hypot(OB.RING_OUT_R, 0.5 * OB.RING_H)
# Standby candidates per arm (env frame, m): a 10 mm grid over its side, above 30 mm.
STANDBY_BOX = {0: ((-0.06, 0.06), (-0.02, 0.055), (0.03, 0.105)),
               1: ((-0.10, 0.02), (-0.02, 0.055), (0.03, 0.105))}
STANDBY_STEP = 0.010


def _grid(box, step, device):
  axes = [torch.arange(b[0], b[1] + 1e-9, step, device=device) for b in box]
  return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


class PlannedTask1(StageMachine):

  def __init__(self, env, clip_actions: bool = True, trace: bool = False,
               arm_margin: float = ARM_MARGIN):
    self.arm_margin = arm_margin
    self.model = AG.ArmDistanceModel(env)
    self.body = OB.ToolBody(self.model.geo, env.device)
    self.grasps = GraspPlanner(env, self.model.geo, self.body)
    self.cands = [_grid(STANDBY_BOX[k], STANDBY_STEP, env.device) for k in range(2)]
    super().__init__(env, clip_actions=clip_actions, trace=trace)

  # --- buffers --------------------------------------------------------------------

  def _init_buffers(self):
    n, dev = self.n, self.dev
    z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
    self.path = z(2, n, 4, 3)
    self.wi = z(2, n, dt=torch.long)
    self.k = z(n, dt=torch.long)
    self.rank = z(n, self.grasps.M, dt=torch.long)   # grasp candidates, best first
    self.side = z(n, dt=torch.long)                  # the candidate being tried
    self.held = z(n, 3)
    self.zpre = z(n)
    self.fix = z(n, 3)
    self.z0 = z(n)
    self.standby = z(2, n, 3)
    # arm 1 picked it up, ring on the goal after arm 1, arm 2 picked it up
    self.ok = z(n, 3, dt=torch.bool)
    self.retries = z(n, 2, dt=torch.long)
    self.unjams = z(n, dt=torch.long)
    self.plan_fail = z(n, dt=torch.long)        # moves / standbys with no candidate meeting the margins
    self.zmark = z(n)
    self.tmark = z(n, dt=torch.long)
    self.stall = z(n, dt=torch.bool)
    self.need_yield = z(n, dt=torch.bool)
    self.last_fail = z(n, dt=torch.bool)
    self.repicks = z(n, dt=torch.long)
    self.nudges = z(n, dt=torch.long)            # steps the idle arm spent backing off
    self.carry_end = z(n, 3)                     # where the carry ended (live corrections stay near)
    self.ring_off = z(n, 3)                      # ring-to-post-axis distance (m): seated, released, escaped
    self.ring_b = z(n, 4)                        # when arm 1 has let go: ring-goal xy (m), z (m), tilt (deg), touching
    self.yields = z(n, dt=torch.long)
    # Reservations: what each arm will still sweep in its phase, and its ring.
    self.sweep = z(2, n, SWEEP_PTS, 3)
    self.ring_sweep = z(2, n, RING_PTS, 3)
    # Background motion of the idle arm: a polyline, its corner, on/off, and
    # whether it has priority (leaving: not held back; the working arm is held
    # back by what it still has to sweep instead).
    self.bg_path = z(2, n, 4, 3)
    self.bg_wi = z(2, n, dt=torch.long)
    self.bg_on = z(2, n, dt=torch.bool)
    self.bg_prio = z(2, n, dt=torch.bool)
    self.lim = torch.full((2, n), BIG, dtype=torch.long, device=dev)   # gated sample index per arm
    self.held_steps = z(2, n, dt=torch.long)     # steps an arm was held back by a reservation
    self.freezes = z(n, dt=torch.long)           # steps the working arm froze for a leaving arm
    self.first = z(n, 2, 3)                      # per arm, first try: candidate, wall mm, lifted
    self.noise_pos, self.noise_yaw = RING_NOISE[0] / 1000.0, math.radians(RING_NOISE[1])
    self.noise_gen = torch.Generator(device=dev).manual_seed(12345)
    self.bias_pos = z(n, 3)                      # per-episode ring-pose error (noise test)
    self.bias_yaw = z(n)

  def _reset_extra(self, ids):
    for b in (self.k, self.rank, self.side, self.retries, self.unjams, self.plan_fail,
              self.tmark, self.yields, self.nudges, self.repicks):
      b[ids] = 0
    self.need_yield[ids] = False
    self.ring_off[ids] = -1.0
    self.ring_b[ids] = -1.0
    self.wi[:, ids] = 0
    self.ok[ids] = False
    self.stall[ids] = False
    self.bg_on[:, ids] = False
    self.bg_prio[:, ids] = False
    self.bg_wi[:, ids] = 0
    self.lim[:, ids] = BIG
    self.held_steps[:, ids] = 0
    self.freezes[ids] = 0
    self.first[ids] = -1.0
    if self.noise_pos > 0 or self.noise_yaw > 0:
      m = self.bias_pos[ids].shape[0]
      self.bias_pos[ids] = self.noise_pos * torch.randn(m, 3, device=self.dev, generator=self.noise_gen)
      self.bias_yaw[ids] = self.noise_yaw * torch.randn(m, device=self.dev, generator=self.noise_gen)
    self.sweep[:, ids] = torch.tensor([0.0, 0.0, 1.0], device=self.dev)
    self.ring_sweep[:, ids] = torch.tensor([0.0, 0.0, 1.0], device=self.dev)

  # --- scene ---------------------------------------------------------------------------

  def _observe(self):
    env = self.env
    o = env.scene.env_origins
    blk = env.scene["block"]
    ring = blk.data.root_link_pos_w - o
    ring_q = blk.data.root_link_quat_w
    if self.noise_pos > 0 or self.noise_yaw > 0:
      n = self.n
      ring = ring + self.bias_pos + self.noise_pos * torch.randn(n, 3, device=self.dev, generator=self.noise_gen)
      dyaw = self.bias_yaw + self.noise_yaw * torch.randn(n, device=self.dev, generator=self.noise_gen)
      c, s_ = torch.cos(0.5 * dyaw), torch.sin(0.5 * dyaw)
      w, x, y, zq = ring_q.unbind(-1)            # (cos, 0, 0, sin) x q: a turn about world z
      ring_q = torch.stack([c * w - s_ * zq, c * x - s_ * y, c * y + s_ * x, c * zq + s_ * w], -1)
    sc = SimpleNamespace(
      tools=torch.stack([D.tool_pos(env, asset_name=a) for a in ARMS], dim=1),
      ring=ring, ring_q=ring_q, drop=OB.ring_drop(ring_q),
      goal=env.scene["goal"].data.root_link_pos_w - o,
      peg=env.scene["peg"].data.root_link_pos_w - o,
      holding=T1._holding(env),
      on_goal=LR.block_at_goal(env),
      axis=[jaw_axis(env, a) for a in ARMS],
    )
    sc.grips = [self.grasps.candidates(sc, a, sc.axis[a])[0] for a in range(2)]
    return sc

  # --- clearance terms (each returns metres, already minus its margin) ---------

  def _static(self, sc, g, a, X, jaw_open, ring_on):
    return OB.tool_clearance(self.body, a, X, jaw_open, sc.peg[g], sc.ring[g], ring_on) - STATIC_MARGIN

  def _arm_vs_static(self, a, X, Q):
    Qb = Q.reshape(Q.shape[0], *([1] * (X.dim() - 2)), 3).expand_as(X)
    d, _, _ = self.model.distance(X, Qb) if a == 0 else self.model.distance(Qb, X)
    return d - self.arm_margin

  def _held(self, sc, g, X, ring_off):
    return OB.held_ring_clearance(X, ring_off, sc.drop[g], sc.peg[g]) - RING_MARGIN

  def _ring_vs_arm(self, other, X, ring_off, Q):
    """A ring carried at ring_off from tool points X vs the other arm standing at Q."""
    ends, _ = self.model.capsules(other, Q)
    c = X.shape[0]
    E = ends.reshape(c, *([1] * (X.dim() - 2)), *ends.shape[1:])
    rc = X + OB._bcast(ring_off, X) + torch.tensor([0.0, 0.0, 0.5 * OB.RING_H], device=X.device)
    d = segment_distance(rc[..., None, :], rc[..., None, :], E[..., 0, :], E[..., 1, :])
    return (d - self.model.radii[other] - RING_SPHERE).amin(-1) - RING_ARM_MARGIN

  # --- task geometry -------------------------------------------------------------------

  def _grasp(self, sc, a, cand):
    """Grasp point of candidate `cand` (n,) (grasp.GraspPlanner), live."""
    return sc.grips[a][torch.arange(self.n, device=self.dev), cand]

  def _rank(self, sc, a, ids):
    """Grasp candidates for arm a, best first, checked against where this
    phase will set the ring down."""
    _, to_ring, lower = self._phase(a, sc, ids)
    return self.grasps.rank(sc, a, sc.axis[a], ids, place=(to_ring[:, :2], to_ring[:, 2], lower))[0]

  def _pre_z(self, sc, a, ids, grasp):
    """Lowest height above the grasp point where the open jaw clears the ring,
    post, plate and floor by STATIC_MARGIN."""
    zs = torch.arange(0.008, 0.075, 0.001, device=self.dev)
    m = len(ids)
    X = torch.cat([grasp[:, None, :2].expand(m, len(zs), 2), zs[None, :, None].expand(m, -1, 1)], -1)
    on = torch.ones(m, dtype=torch.bool, device=self.dev)
    cl = self._static(sc, ids, a, X, True, on)
    ok = (cl >= 0) & (zs[None] > grasp[:, 2:3] + 0.003)
    first = torch.where(ok, zs[None].expand(m, -1), torch.full_like(X[..., 0], 1.0)).amin(1)
    return torch.where(first < 1.0, first, torch.full_like(first, 0.075))

  def _plan(self, a, A, B, clear_fn, ids, bg=False, prio=True):
    W, ok, cl, t = PA.plan_move(A, B, clear_fn, 0.0)
    if bg:
      self._start_bg(a, ids, W, prio)
    else:
      self.path[a, ids] = W
      self.wi[a, ids] = 0
    self.plan_fail[ids] += (~ok).long()
    self.last_fail[ids] = ~ok
    if self.trace and bool((ids == 0).any()):
      i = int((ids == 0).nonzero()[0])
      if not bool(ok[i]):
        mm = lambda v: [round(x * 1000, 1) for x in v.tolist()]  # noqa: E731
        print(f"        [plan] arm {a + 1}: no candidate meets the margins; best is "
              f"{float(cl[i]) * 1000:.2f} mm short, {mm(A[i])} -> {mm(B[i])}", flush=True)
    return W

  # --- phase predictions (what the working arm will sweep) --------------------

  def _predict(self, sc, ids, a, side, approach_to, carry_to_ring, lower_to_ring):
    """Key points of arm a's phase for one grasp side, from where it is now:
    approach polyline, grasp, lift, carry polyline, set-down point; and the
    ring's path while carried. carry_to_ring (m,3): where the ring's origin
    should end the carry; lower_to_ring (m,): ring height after lowering."""
    m = len(ids)
    g = self._grasp(sc, a, side)[ids]
    pre = torch.cat([g[:, :2], self._pre_z(sc, a, ids, g)[:, None]], -1)
    tool = sc.tools[ids, a]
    on = torch.ones(m, dtype=torch.bool, device=self.dev)
    W1, _, _, _ = PA.plan_move(tool, pre, lambda X, s: self._static(sc, ids[s], a, X, True, on[s]), 0.0)
    ring = sc.ring[ids]
    off = ring - g                                       # ring origin - tool, once gripped
    rise = approach_to(ring)                             # ring height the lift goes to
    L = torch.cat([g[:, :2], (g[:, 2] + rise - ring[:, 2])[:, None]], -1)
    C = carry_to_ring - off
    W2, _, _, _ = PA.plan_move(
      L, C, lambda X, s: torch.minimum(self._held(sc, ids[s], X, off[s]),
                                       self._static(sc, ids[s], a, X, False, ~on[s])), 0.0)
    down = torch.cat([C[:, :2], (C[:, 2] - (carry_to_ring[:, 2] - lower_to_ring))[:, None]], -1)
    keys = torch.cat([W1, g[:, None], L[:, None], W2, down[:, None]], 1)
    ring_keys = torch.cat([L[:, None], W2, down[:, None]], 1) + off[:, None]
    spread = self._spread(down)
    up = torch.tensor([0.0, 0.0, 0.5 * OB.RING_H], device=self.dev)
    return (torch.cat([PA.densify(keys), spread], 1),
            torch.cat([PA.densify(ring_keys), spread + off[:, None]], 1) + up)

  def _spread(self, p):
    """(m,3) -> (m,8,3): p shifted by SETDOWN_SPREAD around it in xy."""
    return p[:, None] + SETDOWN_SPREAD * _SPREAD.to(self.dev)[None]

  def _choose_standby(self, sc, ids, k, arm_paths, ring_paths, nxt, ring_on):
    """Idle arm k's standby: clear of the other arm's predicted paths (m,T,3),
    the carried ring's (m,Tr,3) and the scene."""
    other = 1 - k
    P = torch.cat(arm_paths, 1)
    Rp = torch.cat(ring_paths, 1)

    def clear(X, s):
      g = ids[s]
      c, Q = X.shape[:2]
      T_ = P.shape[1]
      Xb = X[:, :, None, :].expand(c, Q, T_, 3)
      Pb = P[s][:, None, :, :].expand(c, Q, T_, 3)
      d, _, _ = self.model.distance(Pb, Xb) if k == 1 else self.model.distance(Xb, Pb)
      arm = d.amin(-1) - self.arm_margin - STANDBY_EXTRA
      ends, _ = self.model.capsules(k, X)                              # (c,Q,4,2,3)
      rc = Rp[s][:, None, :, None, :]                                  # (c,1,Tr,1,3)
      E = ends[:, :, None]                                             # (c,Q,1,4,2,3)
      dr = segment_distance(rc, rc, E[..., 0, :], E[..., 1, :])        # (c,Q,Tr,4)
      ring = (dr - self.model.radii[k] - RING_SPHERE).amin(-1).amin(-1) - RING_ARM_MARGIN - STANDBY_EXTRA
      st = self._static(sc, g, k, X, True, ring_on[s])
      return torch.minimum(torch.minimum(arm, ring), st)

    spot, ok, _ = PA.choose_standby(self.cands[k], sc.tools[ids, k], nxt, clear, 0.0, chunk=8)
    self.standby[k, ids] = spot
    self.plan_fail[ids] += (~ok).long()
    return spot

  # --- stage helpers ---------------------------------------------------------------------

  def _follow(self, name, a, xy, z, steps, next):
    """Follow path[a] corner by corner; the last corner is gated at xy / z.
    While the other arm is leaving (background motion with priority), this
    arm only goes as far along its path as stays clear of what that arm still
    has to sweep."""
    def corner(sc):
      return self.path[a][torch.arange(self.n, device=self.dev), self.wi[a]]

    def target(sc):
      return self._gated_target(sc, a, self.path[a], self.wi[a], corner(sc))

    def pre(sc, m):
      for _ in range(3):
        tgt = corner(sc)
        near = torch.linalg.norm(tgt - sc.tools[:, a], dim=-1) < PASS_TOL
        self.wi[a] = torch.where(m & near & (self.wi[a] < 3), self.wi[a] + 1, self.wi[a])
      other = 1 - a
      gm = m & self.bg_on[other] & self.bg_prio[other]
      self.lim[a] = torch.where(m & ~gm, BIG, self.lim[a])
      due = gm & (self.ep_step % GATE_EVERY == 0)
      if bool(due.any()):
        ids = due.nonzero().flatten()
        self.lim[a, ids] = self._gate(sc, a, self.path[a, ids], self.wi[a, ids], ids)

    def tol(sc):
      last = self.wi[a] == 3
      return (torch.where(last, xy, 0.0), torch.where(last, z, 0.0))

    return Stage(name, "goto", a, steps, target, enter=None, next=next, pre=pre, tol=tol)

  def _planned(self, name, a, plan_fn, follow, predict_fn, ring_free):
    """Stage `name` plans arm a's next move (plan_fn(sc, ids) fills path[a] and
    returns the carried ring's offset from the tool, or None). If no candidate
    keeps the margin from the idle arm where it stands, the idle arm first makes
    way: it moves to a standby clear of predict_fn(sc, ids) -> (arm path, ring
    path), and the move is planned again. ring_free(sc, ids): the ring is a
    static obstacle for the idle arm."""
    S, idx = self._add, self.idx
    other = 1 - a

    def enter(sc, ids):
      off = plan_fn(sc, ids)
      X = PA.sample(self.path[a, ids])
      Q = self._other_pos(sc, ids, other)
      cl = self._arm_vs_static(a, X, Q).amin(-1)
      if off is not None:
        cl = torch.minimum(cl, self._ring_vs_arm(other, X, off, Q).amin(-1))
      self.need_yield[ids] = (cl < 0) & (self.yields[ids] < MAX_YIELDS)
      # Not a failure if the idle arm makes way and the move is planned again.
      self.plan_fail[ids] -= (self.need_yield[ids] & self.last_fail[ids]).long()

    def give_way(sc, ids):
      self.yields[ids] += 1
      self.bg_on[other, ids] = False
      P, Rp = predict_fn(sc, ids)
      on = ring_free(sc, ids)
      spot = self._choose_standby(sc, ids, other, [P], [Rp], sc.tools[ids, other], on)
      Qw = sc.tools[ids, a]
      self._plan(other, sc.tools[ids, other], spot, lambda X, s: torch.minimum(
        self._static(sc, ids[s], other, X, True, on[s]), self._arm_vs_static(other, X, Qw[s])), ids)

    S(Stage(name, "pass", enter=enter,
            next=lambda sc, ids, arr: torch.where(self.need_yield[ids], idx[f"{name}_yield"], idx[follow])))
    S(Stage(f"{name}_yield", "pass", enter=give_way, next=f"{name}_idle"))
    S(self._follow(f"{name}_idle", other, 0.003, 0.003, 600, name))

  def _phase(self, a, sc, ids):
    """(lift_to(ring) -> ring height, carry_to_ring (m,3), lower_to_ring (m,)) for arm a's phase."""
    m = len(ids)
    if a == 0:
      goal = sc.goal[ids]
      return (lambda ring: torch.full_like(ring[:, 2], RING_LIFT),
              torch.cat([goal[:, :2], (goal[:, 2] + GOAL_HOVER)[:, None]], -1),
              goal[:, 2] + SET_RING_Z)
    peg = sc.peg[ids]
    return (lambda ring: ring[:, 2] + RING_OFF_GOAL,
            torch.cat([peg[:, :2], torch.full((m, 1), RING_LIFT, device=self.dev)], -1),
            torch.full((m,), LR.Z_REST, device=self.dev))

  def _carry_prediction(self, a, sc, ids):
    """What arm a sweeps from here while carrying: its planned carry, then the
    set-down / insertion straight below its end; and the ring's path."""
    W = self.path[a, ids]
    lower = (GOAL_HOVER - SET_RING_Z) if a == 0 else (RING_LIFT - LR.Z_REST)
    down = W[:, -1] - torch.tensor([0.0, 0.0, lower], device=self.dev)
    P = torch.cat([PA.densify(torch.cat([W, down[:, None]], 1)), self._spread(down)], 1)
    off = sc.ring[ids] - sc.tools[ids, a]
    return P, P + off[:, None] + torch.tensor([0.0, 0.0, 0.5 * OB.RING_H], device=self.dev)

  # --- overlap: reservations and held-back motion --------------------------

  @staticmethod
  def _fit(P, K):
    idx = torch.linspace(0, P.shape[1] - 1, K, device=P.device).round().long()
    return P[:, idx]

  def _set_sweep(self, a, ids, P, R=None):
    """Reserve for arm a what it will still sweep (P (m,T,3)) and its ring (R)."""
    self.sweep[a, ids] = self._fit(P, SWEEP_PTS)
    if R is None:
      self.ring_sweep[a, ids] = torch.tensor([0.0, 0.0, 1.0], device=self.dev)
    else:
      self.ring_sweep[a, ids] = self._fit(R, RING_PTS)

  def _other_pos(self, sc, ids, other):
    """Where to take the other arm to be when planning against it: the end of
    its motion if it is leaving, else where it is."""
    lv = self.bg_on[other, ids] & self.bg_prio[other, ids]
    return torch.where(lv[:, None], self.bg_path[other, ids, -1], sc.tools[ids, other])

  def _start_bg(self, k, ids, W, prio):
    self.bg_path[k, ids] = W
    self.bg_wi[k, ids] = 0
    self.bg_on[k, ids] = True
    self.bg_prio[k, ids] = prio
    self.lim[k, ids] = BIG if prio else 0

  def _bg_arrived(self, sc, k):
    end = self.bg_path[k][:, -1]
    return self.bg_on[k] & (self.bg_wi[k] == 3) & (torch.linalg.norm(sc.tools[:, k] - end, dim=-1) < 0.003)

  def _clear_vs(self, k, X, P, R):
    """Clearance (minus margins) of arm k at points X (c,S,3) from the other
    arm anywhere on P (c,T,3) and a ring anywhere on R (c,Tr,3)."""
    c, S_, T_ = X.shape[0], X.shape[1], P.shape[1]
    Xb = X[:, :, None].expand(c, S_, T_, 3)
    Pb = P[:, None].expand(c, S_, T_, 3)
    d, _, _ = self.model.distance(Xb, Pb) if k == 0 else self.model.distance(Pb, Xb)
    arm = d.amin(-1) - self.arm_margin
    ends, _ = self.model.capsules(k, X)
    rc = R[:, None, :, None, :]
    E = ends[:, :, None]
    dr = segment_distance(rc, rc, E[..., 0, :], E[..., 1, :])
    ring = (dr - self.model.radii[k] - RING_SPHERE).amin(-1).amin(-1) - RING_ARM_MARGIN
    return torch.minimum(arm, ring)

  def _gate(self, sc, k, W, wi, ids):
    """How far (sample index of sample(W, GATE_S)) arm k may go along W from
    corner wi: as far as it stays clear of what the other arm still has to
    sweep -- its reservation if it is working, the rest of its own path if it is
    leaving. An arm already too close may still move, but never closer."""
    other = 1 - k
    out = torch.zeros(len(ids), dtype=torch.long, device=self.dev)
    for s0 in range(0, len(ids), 64):
      sl = slice(s0, s0 + 64)
      g = ids[sl]
      X = PA.sample(W[sl], GATE_S)
      tool = sc.tools[g, k]
      leaving = self.bg_on[other, g] & self.bg_prio[other, g]
      # The leaving arm's remaining path: samples from where it is now.
      Xo = PA.sample(self.bg_path[other, g], GATE_S)
      no = torch.linalg.norm(Xo - sc.tools[g, other][:, None], dim=-1).argmin(1)
      io = torch.arange(Xo.shape[1], device=self.dev)[None]
      Xo = torch.where((io >= no[:, None])[..., None], Xo, sc.tools[g, other][:, None])
      P = torch.where(leaving[:, None, None], self._fit(Xo, SWEEP_PTS), self.sweep[other, g])
      far = torch.tensor([0.0, 0.0, 1.0], device=self.dev)
      R = torch.where(leaving[:, None, None], far, self.ring_sweep[other, g])
      cl = self._clear_vs(k, X, P, R) - GATE_EXTRA
      cur = self._clear_vs(k, tool[:, None], P, R)[:, 0] - GATE_EXTRA
      allowed = cl >= torch.minimum(cur, torch.zeros_like(cur))[:, None] - 1e-4
      i = torch.arange(X.shape[1], device=self.dev)[None]
      start = ((wi[sl] - 1).clamp_min(0) * GATE_S)[:, None]
      dist = torch.where(i >= start, torch.linalg.norm(X - tool[:, None], dim=-1),
                         torch.full_like(cl, 1.0))
      near = dist.argmin(1)
      allowed = allowed | (i < near[:, None])
      lim = allowed.long().cumprod(1).sum(1) - 1
      out[sl] = torch.maximum(lim, near)
    return out

  def _gated_target(self, sc, a, W, wi, corner):
    """The corner to head for, or the furthest allowed point short of it."""
    X = PA.sample(W, GATE_S)
    cidx = wi * GATE_S - 1
    held = self.lim[a] < cidx
    r = torch.arange(self.n, device=self.dev)
    pt = X[r, self.lim[a].clamp(0, X.shape[1] - 1)]
    self.held_steps[a] += held.long()
    return torch.where(held[:, None], pt, corner)

  def _extra_targets(self, sc, target, arm):
    """The idle arm's background motion (held back by the working arm's
    reservation unless it has priority), and the safety layer on top, where the
    arms are closer than SAFE right now: if the idle arm is leaving (priority),
    the working arm freezes and lets it go; otherwise the idle arm backs off
    along whichever of 26 directions gains the most clearance without bringing
    its jaws within 0.5 mm of the scene."""
    t2 = torch.zeros(self.n, 3, device=self.dev)
    a2 = torch.full((self.n,), -1, dtype=torch.long, device=self.dev)
    r = torch.arange(self.n, device=self.dev)
    for k in range(2):
      on = self.bg_on[k] & (arm != k)
      if not bool(on.any()):
        continue
      for _ in range(3):
        c = self.bg_path[k][r, self.bg_wi[k]]
        near = torch.linalg.norm(c - sc.tools[:, k], dim=-1) < PASS_TOL
        self.bg_wi[k] = torch.where(on & near & (self.bg_wi[k] < 3), self.bg_wi[k] + 1, self.bg_wi[k])
      gm = on & ~self.bg_prio[k]
      due = gm & (self.ep_step % GATE_EVERY == 0)
      if bool(due.any()):
        ids = due.nonzero().flatten()
        self.lim[k, ids] = self._gate(sc, k, self.bg_path[k, ids], self.bg_wi[k, ids], ids)
      self.lim[k] = torch.where(on & self.bg_prio[k], BIG, self.lim[k])
      corner = self.bg_path[k][r, self.bg_wi[k]]
      tk = self._gated_target(sc, k, self.bg_path[k], self.bg_wi[k], corner)
      t2 = torch.where(on[:, None], tk, t2)
      a2 = torch.where(on, torch.full_like(a2, k), a2)

    d, _, _ = self.model.distance(sc.tools[:, 0], sc.tools[:, 1])
    close = (arm >= 0) & (d < SAFE)
    idle_all = (1 - arm).clamp(0, 1)
    r_ = torch.arange(self.n, device=self.dev)
    leaving = self.bg_on[idle_all, r_] & self.bg_prio[idle_all, r_]
    freeze = close & leaving
    self.freezes += freeze.long()
    need = close & ~leaving
    if bool(need.any()):
      ids = need.nonzero().flatten()
      idle = 1 - arm[ids]
      dirs = _DIRS.to(self.dev)
      p_idle = sc.tools[ids, idle]
      p_work = sc.tools[ids, arm[ids]]
      cand = p_idle[:, None] + 0.0015 * dirs[None]                       # (m,26,3)
      pw = p_work[:, None].expand_as(cand)
      is2 = (idle == 1)[:, None, None]
      p1 = torch.where(is2, pw, cand)
      p2 = torch.where(is2, cand, pw)
      dc, _, okc = self.model.distance(p1, p2)
      st = torch.full_like(dc, 1.0)
      for k in range(2):
        mk = idle == k
        if bool(mk.any()):
          st[mk] = OB.tool_clearance(self.body, k, cand[mk], self.jaw_open[ids[mk], k],
                                     sc.peg[ids[mk]], sc.ring[ids[mk]],
                                     ~sc.holding[ids[mk]].any(-1))
      score = torch.where((st >= 0.0005) & okc, dc, torch.full_like(dc, -1.0))
      best = score.argmax(1)
      t2[ids] = p_idle + NUDGE * dirs[best]
      a2[ids] = idle
      self.nudges[ids] += 1
    if not bool((a2 >= 0).any()) and not bool(freeze.any()):
      return None
    return t2, a2, freeze

  def _enter_setdown(self, sc, ids):
    """Arm 1 starts setting the ring down: its reservation shrinks to the
    set-down (and the escape above it) and the ring around the goal."""
    self._latch_end(0)(sc, ids)
    tool = sc.tools[ids, 0]
    down = tool - torch.stack([0 * tool[:, 0], 0 * tool[:, 0],
                               sc.ring[ids, 2] - sc.goal[ids, 2] - SET_RING_Z], -1)
    up = down + torch.tensor([0.0, 0.0, 0.010], device=self.dev)
    P = torch.cat([tool[:, None], self._spread(down), up[:, None]], 1)
    rc = torch.cat([sc.goal[ids, :2], (sc.goal[ids, 2] + 0.5 * OB.RING_H)[:, None]], -1)
    self._set_sweep(0, ids, P, self._spread(rc))

  def _stage_arm2(self, sc, ids):
    """While arm 1 carries the ring over, send arm 2 towards where it will pick
    it up (the pre-grasp of its best grip with the ring on the goal centre),
    held back by arm 1's reservation."""
    goal = sc.goal[ids]
    fake = SimpleNamespace(**vars(sc))
    ring = sc.ring.clone()
    ring[ids, :2] = goal[:, :2]
    ring[ids, 2] = goal[:, 2] + 0.0004
    fake.ring = ring
    fake.grips = [sc.grips[0], self.grasps.candidates(fake, 1, sc.axis[1])[0]]
    side = torch.zeros(self.n, dtype=torch.long, device=self.dev)
    side[ids] = self._rank(fake, 1, ids)[:, 0]
    g = self._grasp(fake, 1, side)[ids]
    tgt = torch.cat([g[:, :2], self._pre_z(fake, 1, ids, g)[:, None]], -1)
    on = torch.ones(len(ids), dtype=torch.bool, device=self.dev)
    Q = sc.tools[ids, 0]
    self._plan(1, sc.tools[ids, 1], tgt, lambda X, s: torch.minimum(
      self._static(fake, ids[s], 1, X, True, on[s]), self._arm_vs_static(1, X, Q[s])), ids,
      bg=True, prio=False)

  def _latch_end(self, a):
    def f(sc, ids):
      self.carry_end[ids] = sc.tools[ids, a]
    return f

  def _near_end(self, sc, a, tgt):
    """Keep a live correction within LIVE_REACH (xy) of where the carry ended."""
    d = tgt[:, :2] - self.carry_end[:, :2]
    n = torch.linalg.norm(d, dim=-1, keepdim=True)
    xy = self.carry_end[:, :2] + d * (LIVE_REACH / n.clamp_min(LIVE_REACH))
    return torch.cat([xy, tgt[:, 2:]], -1)

  def _debug_center(self, sc, m):
    if os.environ.get("DEBUG_CENTER") != "1":
      return
    off = self._ring_peg(sc)
    for i in (m & (off > 0.0035)).nonzero().flatten().tolist()[:2]:
      if int(self.timer[i]) % 10 == 0:
        mm = lambda v: [round(x * 1000, 2) for x in v.tolist()]  # noqa: E731
        tgt = self._over(sc, 1, sc.peg[:, :2], sc.tools[:, 1, 2] - (sc.ring[:, 2] - LR.Z_REST - CENTER_LIFT))
        print(f"   [center env {i} t={int(self.timer[i])}] off {float(off[i]) * 1000:.2f} tool {mm(sc.tools[i, 1])} "
              f"tgt {mm(tgt[i])} ring {mm(sc.ring[i])} peg {mm(sc.peg[i])} lead {mm(self._lead(1)[i])} "
              f"hold {sc.holding[i].tolist()} jaw_open {self.jaw_open[i].tolist()}", flush=True)
        if int(self.timer[i]) == 20:
          import mujoco
          mdl = self.env.sim.mj_model
          dd = self.env.sim.data
          nc = int(dd.nacon[0])
          g = dd.contact.geom[:nc].cpu().numpy()
          w = dd.contact.worldid[:nc].cpu().numpy()
          dist = dd.contact.dist[:nc].cpu().numpy()
          nm = lambda j: mujoco.mj_id2name(mdl, mujoco.mjtObj.mjOBJ_GEOM, int(j)) or str(j)  # noqa: E731
          pairs = sorted({(nm(a), nm(b), round(float(x) * 1000, 2)) for (a, b), wi, x in zip(g, w, dist) if wi == i
                          and ("block" in nm(a) or "block" in nm(b) or "robot2" in nm(a) or "robot2" in nm(b))})
          print(f"   [center env {i} contacts] {pairs}", flush=True)

  def _ring_peg(self, sc):
    return torch.linalg.norm(sc.ring[:, :2] - sc.peg[:, :2], dim=-1)

  def _over(self, sc, a, xy, z):
    """Tool target that puts the held ring's CENTRE over xy, live."""
    return torch.cat([xy + sc.tools[:, a, :2] - sc.ring[:, :2], z[:, None]], -1)

  def _tool_z(self, sc, ids, a, z):
    self.fix[ids] = torch.cat([sc.tools[ids, a, :2], z[:, None] if torch.is_tensor(z) else
                               torch.full((len(ids), 1), z, device=self.dev)], -1)

  # --- the stages ----------------------------------------------------------------------------

  def _pick(self, a, p, plan_carry, on_fail, lift_to):
    """Approach, descend, close, lift for arm a (stages p_*). lift_to(sc, ids)
    -> ring height the lift aims for."""
    S, idx = self._add, self.idx
    other = 1 - a

    def reset_k(sc, ids):
      self.k[ids] = 0

    def plan_approach(sc, ids):
      # Re-ranked at every try: a failed grasp may have pushed the ring.
      self.rank[ids] = self._rank(sc, a, ids)
      self.side[ids] = self.rank[ids, self.k[ids].clamp_max(self.grasps.M - 1)]
      g = self._grasp(sc, a, self.side)[ids]
      if os.environ.get("DEBUG_GRASP") == "1":
        thick = self.grasps.candidates(sc, a, sc.axis[a])[1]
        t0 = self.k[ids] == 0
        i0 = ids[t0]
        self.first[i0, a, 0] = self.side[i0].float()
        self.first[i0, a, 1] = thick[i0, self.side[i0]] * 1000
      self.zpre[ids] = self._pre_z(sc, a, ids, g)
      pre = torch.cat([g[:, :2], self.zpre[ids, None]], -1)
      on = torch.ones(len(ids), dtype=torch.bool, device=self.dev)
      Q = self._other_pos(sc, ids, other)
      self._plan(a, sc.tools[ids, a], pre, lambda X, s: torch.minimum(
        self._static(sc, ids[s], a, X, True, on[s]), self._arm_vs_static(a, X, Q[s])), ids)
      self._set_sweep(a, ids, *self._predict(sc, ids, a, self.side, *self._phase(a, sc, ids)))
      return None

    def predict_pick(sc, ids):
      return self._predict(sc, ids, a, self.side, *self._phase(a, sc, ids))

    def ring_static(sc, ids):
      return torch.ones(len(ids), dtype=torch.bool, device=self.dev)

    def next_try(sc, ids, arrived):
      self.k[ids] += 1
      self.retries[ids, a] += 1
      return torch.where(self.k[ids] < PICK_TRIES, idx[f"{p}_plan"], idx[on_fail])

    def latch_held(sc, ids):
      self.jaw_open[ids, a] = False
      self.held[ids] = self._grasp(sc, a, self.side)[ids]

    def start_lift(sc, ids):
      self.z0[ids] = sc.ring[ids, 2]
      rise = lift_to(sc, ids) - sc.ring[ids, 2] + 0.001
      self.fix[ids] = self.held[ids] + torch.stack([0 * rise, 0 * rise, rise], -1)

    def lifted(sc, ids, arrived):
      need = 0.6 * (self.fix[ids, 2] - self.held[ids, 2])
      ok = sc.holding[ids, a] & (sc.ring[ids, 2] > self.z0[ids] + need)
      self.ok[ids, 0 if a == 0 else 2] = ok
      t0 = self.k[ids] == 0
      self.first[ids[t0], a, 2] = ok[t0].float()
      return torch.where(ok, idx[plan_carry], idx[f"{p}_reopen"])

    def reopen(sc, ids):
      self.jaw_open[ids, a] = True
      self._tool_z(sc, ids, a, self.zpre[ids])

    def descend_target(sc):
      return self._grasp(sc, a, self.side)

    S(Stage(f"{p}_pick", "pass", enter=reset_k, next=f"{p}_plan"))
    self._planned(f"{p}_plan", a, plan_approach, f"{p}_approach", predict_pick, ring_static)
    S(self._follow(f"{p}_approach", a, T.XY_TOL, 0.002, 600, f"{p}_descend"))
    S(Stage(f"{p}_descend", "goto", a, T.RETRY_STEPS, descend_target, 2.0e-3, 1.5e-3,
            next=lambda sc, ids, arr: torch.where(arr, idx[f"{p}_close"], idx[f"{p}_backup"])))
    S(Stage(f"{p}_backup", "goto", a, 300, lambda sc: self.fix, None, 0.002,
            enter=lambda sc, ids: self._tool_z(sc, ids, a, self.zpre[ids]), next=next_try))
    S(Stage(f"{p}_close", "servo", a, T.CLOSE_STEPS, lambda sc: self.held,
            enter=latch_held, next=f"{p}_lift"))
    S(Stage(f"{p}_lift", "goto", a, 400, lambda sc: self.fix, None, T.Z_TOL,
            enter=start_lift, next=lifted))
    S(Stage(f"{p}_reopen", "goto", a, 300, lambda sc: self.fix, None, 0.002,
            enter=reopen, next=f"{p}_reopen_wait"))
    S(Stage(f"{p}_reopen_wait", "wait", steps=30, next=next_try))

  def _build(self):
    S, idx = self._add, self.idx

    # --- phase A: arm 2 stands by, arm 1 takes the ring off the peg onto the goal ---
    def plan_a(sc, ids):
      m = len(ids)
      goal = sc.goal[ids]
      rk = self._rank(sc, 0, ids)
      paths, rings = [], []
      for side in (rk[:, 0], rk[:, 1]):
        full = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        full[ids] = side
        p_, r_ = self._predict(sc, ids, 0, full, *self._phase(0, sc, ids))
        paths.append(p_)
        rings.append(r_)
      nxt = torch.cat([goal[:, :2], torch.full((m, 1), 0.025, device=self.dev)], -1)
      on = torch.ones(m, dtype=torch.bool, device=self.dev)
      spot = self._choose_standby(sc, ids, 1, paths, rings, nxt, on)
      self._set_sweep(0, ids, torch.cat(paths, 1), torch.cat(rings, 1))
      Q = sc.tools[ids, 0]
      self._plan(1, sc.tools[ids, 1], spot, lambda X, s: torch.minimum(
        self._static(sc, ids[s], 1, X, True, on[s]), self._arm_vs_static(1, X, Q[s])), ids,
        bg=OVERLAP, prio=True)

    S(Stage("settle", "wait", steps=SETTLE_STEPS, next="plan_a"))
    S(Stage("plan_a", "pass", enter=plan_a, next="a1_pick" if OVERLAP else "a2_standby"))
    S(self._follow("a2_standby", 1, 0.003, 0.003, 600, "a1_pick"))

    self._pick(0, "a1", plan_carry="a1_wait_clear" if OVERLAP else "a1_plan_carry",
               on_fail="a1_giveup",
               lift_to=lambda sc, ids: torch.full((len(ids),), RING_LIFT, device=self.dev))
    # Arm 1 does not carry the ring over until arm 2 is at its standby.
    S(Stage("a1_wait_clear", "goto", 0, 400, lambda sc: self.fix, 0.0, 0.0,
            done=lambda sc: ~self.bg_on[1] | self._bg_arrived(sc, 1), next="a1_plan_carry"))

    def plan_carry_1(sc, ids):
      goal, ring, tool = sc.goal[ids], sc.ring[ids], sc.tools[ids, 0]
      off = ring - tool
      to = torch.cat([goal[:, :2] - off[:, :2], (tool[:, 2] + goal[:, 2] + GOAL_HOVER - ring[:, 2])[:, None]], -1)
      off_ = torch.zeros(len(ids), dtype=torch.bool, device=self.dev)
      Q = self._other_pos(sc, ids, 1)
      self._plan(0, tool, to, lambda X, s: torch.minimum(torch.minimum(
        self._held(sc, ids[s], X, off[s]), self._static(sc, ids[s], 0, X, False, off_[s])),
        torch.minimum(self._arm_vs_static(0, X, Q[s]), self._ring_vs_arm(1, X, off[s], Q[s]))), ids)
      P, R = self._carry_prediction(0, sc, ids)
      up = P[:, -9] + torch.tensor([0.0, 0.0, 0.010], device=self.dev)      # the escape above it
      self._set_sweep(0, ids, torch.cat([P, up[:, None]], 1), R)
      if OVERLAP:
        self._stage_arm2(sc, ids)
      return off

    ring_held = lambda sc, ids: torch.zeros(len(ids), dtype=torch.bool, device=self.dev)  # noqa: E731
    self._planned("a1_plan_carry", 0, plan_carry_1, "a1_carry",
                  lambda sc, ids: self._carry_prediction(0, sc, ids), ring_held)
    # A ring dropped on the way is not chased: let go and stand back.
    S(self._follow("a1_carry", 0, T.GOAL_XY_TOL, 0.002, 800,
                   lambda sc, ids, arr: torch.where(sc.holding[ids, 0], idx["a1_setdown"], idx["a1_release"])))
    S(Stage("a1_setdown", "goto", 0, 300,
            lambda sc: self._near_end(sc, 0, self._over(
              sc, 0, sc.goal[:, :2], sc.tools[:, 0, 2] - (sc.ring[:, 2] - sc.goal[:, 2] - SET_RING_Z))),
            None, 0.0015, enter=self._enter_setdown, next="a1_release"))
    S(Stage("a1_release", "wait", steps=T.RELEASE_STEPS, enter=self._set_jaw(0, True),
            next="a1_escape"))

    def escape_z(a):
      def f(sc, ids):
        z = sc.ring[ids, 2] + OB.RING_H - self.body.bottom[a][1] + 0.0025
        self._tool_z(sc, ids, a, torch.maximum(z, sc.tools[ids, a, 2]))
        if a == 0:
          self._set_sweep(0, ids, torch.stack([sc.tools[ids, 0], self.fix[ids]], 1))
      return f

    # Fixed rule: a ring not lying on the goal when arm 1 has let go (lost on
    # the way) is picked up again by arm 1, rather than handed on.
    def after_escape(sc, ids, arr):
      again = ~sc.on_goal[ids] & (self.repicks[ids] < REPICKS) & (sc.ring[ids, 2] > -0.001)
      self.repicks[ids] += again.long()
      return torch.where(again, idx["a1_pick"], idx["plan_b"])

    S(Stage("a1_escape", "goto", 0, 300, lambda sc: self.fix, None, 0.002,
            enter=escape_z(0), next=after_escape))
    S(Stage("a1_giveup", "goto", 0, 300, lambda sc: self.fix, None, 0.002,
            enter=lambda sc, ids: self._tool_z(sc, ids, 0, 0.06), next="done"))

    # --- phase B: arm 1 stands by, arm 2 takes the ring off the goal back onto the peg ---
    def plan_b(sc, ids):
      m = len(ids)
      self.ok[ids, 1] = sc.on_goal[ids]
      cz = (1.0 - 2.0 * (sc.ring_q[ids, 1] ** 2 + sc.ring_q[ids, 2] ** 2)).clamp(-1.0, 1.0)
      self.ring_b[ids] = torch.stack([torch.linalg.norm(sc.ring[ids, :2] - sc.goal[ids, :2], dim=-1),
                                      sc.ring[ids, 2], torch.rad2deg(torch.acos(cz)),
                                      sc.on_goal[ids].float()], -1)
      rk = self._rank(sc, 1, ids)
      paths, rings = [], []
      for side in (rk[:, 0], rk[:, 1]):
        full = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        full[ids] = side
        p_, r_ = self._predict(sc, ids, 1, full, *self._phase(1, sc, ids))
        paths.append(p_)
        rings.append(r_)
      on = torch.ones(m, dtype=torch.bool, device=self.dev)
      spot = self._choose_standby(sc, ids, 0, paths, rings, sc.tools[ids, 0], on)
      self._set_sweep(1, ids, torch.cat(paths, 1), torch.cat(rings, 1))
      self.bg_on[1, ids] = False
      Q = sc.tools[ids, 1]
      self._plan(0, sc.tools[ids, 0], spot, lambda X, s: torch.minimum(
        self._static(sc, ids[s], 0, X, True, on[s]), self._arm_vs_static(0, X, Q[s])), ids,
        bg=OVERLAP, prio=True)

    S(Stage("plan_b", "pass", enter=plan_b,
            next=(lambda sc, ids, arr: torch.where(self.ok[ids, 0], idx["a2_pick"], idx["done"]))
            if OVERLAP else "a1_standby"))
    S(self._follow("a1_standby", 0, 0.003, 0.003, 600,
                   lambda sc, ids, arr: torch.where(self.ok[ids, 0], idx["a2_pick"], idx["done"])))

    self._pick(1, "a2", plan_carry="a2_plan_carry", on_fail="a2_giveup",
               lift_to=lambda sc, ids: self.z0[ids] + RING_OFF_GOAL)

    def plan_carry_2(sc, ids):
      peg, ring, tool = sc.peg[ids], sc.ring[ids], sc.tools[ids, 1]
      off = ring - tool
      to = torch.cat([peg[:, :2] - off[:, :2], (tool[:, 2] + RING_LIFT - ring[:, 2])[:, None]], -1)
      off_ = torch.zeros(len(ids), dtype=torch.bool, device=self.dev)
      Q = self._other_pos(sc, ids, 0)
      self._plan(1, tool, to, lambda X, s: torch.minimum(torch.minimum(
        self._held(sc, ids[s], X, off[s]), self._static(sc, ids[s], 1, X, False, off_[s])),
        torch.minimum(self._arm_vs_static(1, X, Q[s]), self._ring_vs_arm(0, X, off[s], Q[s]))), ids)
      self._set_sweep(1, ids, *self._carry_prediction(1, sc, ids))
      return off

    self._planned("a2_plan_carry", 1, plan_carry_2, "a2_carry",
                  lambda sc, ids: self._carry_prediction(1, sc, ids), ring_held)
    S(self._follow("a2_carry", 1, 0.0015, 0.002, 900,
                   lambda sc, ids, arr: torch.where(sc.holding[ids, 1], idx["a2_latch"], idx["a2_release"])))
    S(Stage("a2_latch", "pass", enter=self._latch_end(1), next="a2_align"))

    def latch_z(a):
      def f(sc, ids):
        self.z0[ids] = sc.tools[ids, a, 2]
      return f

    S(Stage("a2_align", "goto", 1, 300,
            lambda sc: self._near_end(sc, 1, self._over(sc, 1, sc.peg[:, :2], self.z0)),
            0.6e-3, None, enter=latch_z(1), next="a2_insert"))

    def insert_start(sc, ids):
      self.zmark[ids] = sc.ring[ids, 2]
      self.tmark[ids] = 0
      self.stall[ids] = False

    def insert_watch(sc, m):
      due = m & (self.timer - self.tmark >= STALL_STEPS)
      if bool(due.any()):
        stuck = due & (self.zmark - sc.ring[:, 2] < STALL_PROGRESS) & (sc.ring[:, 2] > LR.Z_REST + 0.002)
        self.stall |= stuck
        # In place: buffers replaced inside inference_mode cannot be reset outside it.
        self.zmark.copy_(torch.where(due, sc.ring[:, 2], self.zmark))
        self.tmark.copy_(torch.where(due, self.timer, self.tmark))

    def after_insert(sc, ids, arrived):
      jam = self.stall[ids] & ~arrived & (self.unjams[ids] < UNJAMS)
      return torch.where(jam, idx["a2_unjam"], idx["a2_center"])

    S(Stage("a2_insert", "goto", 1, 900,
            lambda sc: self._near_end(sc, 1, self._over(
              sc, 1, sc.peg[:, :2], sc.tools[:, 1, 2] - (sc.ring[:, 2] - LR.Z_REST))),
            None, 0.8e-3, enter=insert_start, pre=insert_watch,
            done=lambda sc: self.stall, next=after_insert))

    def seated(sc, ids):
      self.ring_off[ids, 0] = self._ring_peg(sc)[ids]

    # Fixed rule: centre the seated ring on the post before letting go (the
    # success test allows 3.89 mm off-axis; the bore rests 3.8-3.9 mm off it
    # when pushed against the post).
    # Lifted CENTER_LIFT off its seat (still threaded on the 36 mm post): the
    # insertion ends with the target up to LEAD_MAX below the tool, pressing the
    # ring into the plate hard enough that friction pins it, and the servo only
    # unwinds that lead when the target is ABOVE the tool. It drops back when
    # the jaw opens.
    S(Stage("a2_center", "goto", 1, 60,
            lambda sc: self._over(sc, 1, sc.peg[:, :2],
                                  sc.tools[:, 1, 2] - (sc.ring[:, 2] - LR.Z_REST - CENTER_LIFT)),
            CENTER_TOL, None, enter=seated, next="a2_release", pre=self._debug_center))

    def unjam(sc, ids):
      self.unjams[ids] += 1
      self.stall[ids] = False
      self._tool_z(sc, ids, 1, sc.tools[ids, 1, 2] + 0.004)

    S(Stage("a2_unjam", "goto", 1, 100, lambda sc: self.fix, None, 0.001, enter=unjam, next="a2_align"))
    S(Stage("a2_release", "wait", steps=T.RELEASE_STEPS, enter=self._set_jaw(1, True),
            next="a2_escape"))

    def escape2(sc, ids):
      self.ring_off[ids, 1] = self._ring_peg(sc)[ids]
      escape_z(1)(sc, ids)

    def escaped(sc, ids):
      self.ring_off[ids, 2] = self._ring_peg(sc)[ids]

    S(Stage("a2_escape", "goto", 1, 300, lambda sc: self.fix, None, 0.002,
            enter=escape2, next="a2_done"))
    S(Stage("a2_done", "pass", enter=escaped, next="done"))
    S(Stage("a2_giveup", "goto", 1, 300, lambda sc: self.fix, None, 0.002,
            enter=lambda sc, ids: self._tool_z(sc, ids, 1, 0.06), next="done"))
    S(Stage("done", "wait", steps=FOREVER))

  # --- reporting ---------------------------------------------------------------------------

  def snapshot(self, ids: list[int]) -> list[dict]:
    st = self.stage[ids].tolist()
    ok = self.ok[ids].tolist()
    rt = self.retries[ids].tolist()
    pf = self.plan_fail[ids].tolist()
    uj = self.unjams[ids].tolist()
    yl = self.yields[ids].tolist()
    nd = self.nudges[ids].tolist()
    out = [{"stage": self.stages[s].name, "arm1_picked": o[0], "ring_on_goal": o[1],
            "arm2_picked": o[2], "retries": r, "plan_fail": f, "unjams": u, "yields": y,
            "nudge_steps": nn, "repicks": rp, "held_steps": hs, "freeze_steps": fz,
            "first_try": ft}
           for s, o, r, f, u, y, nn, rp, hs, fz, ft in zip(st, ok, rt, pf, uj, yl, nd, self.repicks[ids].tolist(),
                                                           self.held_steps[:, ids].T.tolist(),
                                                           self.freezes[ids].tolist(),
                                                           self.first[ids].tolist())]
    sc = getattr(self, "last_sc", None)
    if sc is not None:
      # The state the episode's last action was computed from (one step before it ended).
      mm = lambda v: [round(x * 1000, 1) for x in v.tolist()]  # noqa: E731
      cz = (1.0 - 2.0 * (sc.ring_q[:, 1] ** 2 + sc.ring_q[:, 2] ** 2)).clamp(-1.0, 1.0)
      tilt = torch.rad2deg(torch.acos(cz))
      d, pair, _ = self.model.distance(sc.tools[:, 0], sc.tools[:, 1])
      for e, i in zip(out, ids):
        e.update({"tool1_mm": mm(sc.tools[i, 0]), "tool2_mm": mm(sc.tools[i, 1]),
                  "ring_mm": mm(sc.ring[i]), "ring_tilt_deg": round(float(tilt[i]), 1),
                  "ring_peg_xy_mm": round(float(torch.linalg.norm(sc.ring[i, :2] - sc.peg[i, :2])) * 1000, 2),
                  "holding": sc.holding[i].tolist(),
                  "standby1_mm": mm(self.standby[0, i]), "standby2_mm": mm(self.standby[1, i]),
                  "arm_clearance_mm": round(float(d[i]) * 1000, 2),
                  "ring_post_mm_seated_released_escaped": [round(float(x) * 1000, 2)
                                                          for x in self.ring_off[i].tolist()],
                  "ring_at_handoff": {"goal_xy_mm": round(float(self.ring_b[i, 0]) * 1000, 2),
                                      "z_mm": round(float(self.ring_b[i, 1]) * 1000, 2),
                                      "tilt_deg": round(float(self.ring_b[i, 2]), 1),
                                      "touching_goal": bool(self.ring_b[i, 3] > 0.5)},
                  "arm_clearance_pair": self.model.pair_name(int(pair[i]))})
    return out
