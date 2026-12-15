"""Task 1 with a noisy ring-pose sensor, for the robustness comparison.

Same noise model as the planner's PLAN_RING_NOISE (task1_planner.py), so the
planner-only, PPO and hybrid numbers are measured against the same sensor:
T1_RING_NOISE="pos_mm,yaw_deg" makes the ring pose that the controllers see
off by a fixed random offset each episode (calibration error, Gaussian with
that sigma in x, y, z and yaw) plus fresh noise of the same sigma every step
(frame noise). Only the controllers' view changes; the physics, contact flags,
rewards, terminations and metrics use the true pose.

What is noisy in the policy's 38-D observation: the ring position and
orientation, the grip-point-minus-tool vectors (grip points come from the ring
pose), waypoint - ring and the lift fraction. The pad contacts and the strict
"held" flags stay true (touch sensing, not vision), as the planner's contact
flags do.

One reading per env step, shared by everything that asks for it (the policy's
observation and, in the hybrid, the planner), so both see the same sensor.
"""

from __future__ import annotations

import math
import os

import torch
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg

from task1 import dual_task1_staged as S
from sim import ring_peg_rewards as LR  # not included (see README)

_n = os.environ.get("T1_RING_NOISE", "0,0").split(",")
NOISE_POS = float(_n[0]) / 1000.0
NOISE_YAW = math.radians(float(_n[1]))
NOISY = NOISE_POS > 0 or NOISE_YAW > 0


class _Sensor:
  def __init__(self, n, dev):
    self.bias_pos = torch.zeros(n, 3, device=dev)
    self.bias_yaw = torch.zeros(n, device=dev)
    self.key = None
    self.ring = None
    self.ring_q = None


def _sensor(env) -> _Sensor:
  s = getattr(env, "_t1n_sensor", None)
  if s is None or s.bias_yaw.shape[0] != env.num_envs:
    s = env._t1n_sensor = _Sensor(env.num_envs, env.device)
  return s


def reset_sensor(env, env_ids: torch.Tensor | None = None) -> None:
  s = _sensor(env)
  ids = slice(None) if env_ids is None else env_ids
  m = s.bias_yaw[ids].shape[0]
  s.bias_pos[ids] = NOISE_POS * torch.randn(m, 3, device=env.device)
  s.bias_yaw[ids] = NOISE_YAW * torch.randn(m, device=env.device)
  s.key = None


def ring_reading(env) -> tuple[torch.Tensor, torch.Tensor]:
  """(ring pos (n,3) env frame, ring quat (n,4)) as the sensor reports them this step."""
  s = _sensor(env)
  key = int(getattr(env, "common_step_counter", -1))
  if s.key == key and s.ring is not None:
    return s.ring, s.ring_q
  blk = env.scene["block"]
  ring = blk.data.root_link_pos_w - env.scene.env_origins
  q = blk.data.root_link_quat_w
  if NOISY:
    n = ring.shape[0]
    ring = ring + s.bias_pos + NOISE_POS * torch.randn(n, 3, device=env.device)
    dyaw = s.bias_yaw + NOISE_YAW * torch.randn(n, device=env.device)
    c, sn = torch.cos(0.5 * dyaw), torch.sin(0.5 * dyaw)
    w, x, y, z = q.unbind(-1)                 # (cos, 0, 0, sin) x q: a turn about world z
    q = torch.stack([c * w - sn * z, c * x - sn * y, c * y + sn * x, c * z + sn * w], -1)
  s.key, s.ring, s.ring_q = key, ring, q
  return ring, q


def obs_noisy(env) -> torch.Tensor:
  """obs_staged's 38-D layout with the ring-derived entries from the sensor."""
  t = S.terms(env)                            # true state: phase, latches, contacts
  ring, q = ring_reading(env)
  tools = t["tools"]
  grip_vec = []
  for k, a in enumerate(S.ARMS):
    dv = S._grip_points(env, ring, q, a) - tools[:, k:k + 1]
    best = torch.linalg.norm(dv, dim=-1).argmin(dim=1)
    grip_vec.append(dv[torch.arange(dv.shape[0], device=env.device), best])
  lift_frac = ((ring[:, 2] - LR.Z_REST) / LR.LIFT_SPAN).clamp(0.0, 1.0)
  return torch.cat([
    tools.flatten(1), ring, q, t["goal"], t["peg"],
    torch.stack(grip_vec, 1).flatten(1), t["target"] - ring,
    t["phase1"].float()[:, None], t["held"].float(), t["contact"].float(), t["jaw"],
    lift_frac[:, None], t["cleared"].float(),
  ], dim=-1)


def add_ring_noise(cfg):
  """Make a Task 1 staged cfg's policy observe the ring through the sensor."""
  cfg.events["reset_ring_sensor"] = EventTermCfg(mode="reset", func=reset_sensor)
  cfg.observations["critic"].terms["task1"] = ObservationTermCfg(func=obs_noisy)
  return cfg


def dual_task1_noisy_env_cfg(play: bool = False):
  return add_ring_noise(S.dual_task1_staged_env_cfg(play=play))
