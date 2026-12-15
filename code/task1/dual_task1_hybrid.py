"""Task 1 hybrid: the planner drives, PPO learns a residual on top.

Every step the planner (planner.task1_planner.PlannedTask1, the
planner-only baseline) proposes an action a_plan from the scene. The policy
outputs a residual r, and the env executes

    a = clip(a_plan + ALPHA * r, -1, 1)

With T1_RING_NOISE set (dual_task1_noise.py) the policy and the planner
both see the ring through the same noisy sensor.

ALPHA (env var HYB_ALPHA) is how much the policy may move the planner:
ALPHA = 0 is the planner alone, small ALPHA lets PPO nudge it, and from
ALPHA ~ 1 the residual can also override the planner's jaw (the jaw action is
binary on its sign and the planner sends +-1). Pure PPO is the separate
DualArm-Task1-Staged task. ALPHA also scales the policy's exploration
noise, so it is the one knob for how far training strays from the plan.

Everything else is Task 1 staged unchanged (env, rewards, terminations,
metrics), so a hybrid run is directly comparable with the PPO and planner
runs. The policy additionally observes a_plan (8 more inputs).

How it is wired: the planner is created on the first real observation (after
the env's managers exist), steps once per env step inside the observation
term (cached per step, so it never steps twice), is reset per env by a reset
event, and the action manager's process_action is wrapped to add the residual
to the cached a_plan.
"""

from __future__ import annotations

import os

import torch
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg

from task1 import dual_task1_noise as N
from task1 import dual_task1_staged as S

ALPHA = float(os.environ.get("HYB_ALPHA", "0.25"))


def _planner(env):
  """The env's planner and its cached action; None before the env is built."""
  if not hasattr(env, "reward_manager"):      # managers still being built (shape probe)
    return None
  ctrl = getattr(env, "_hyb_ctrl", None)
  if ctrl is None:
    ctrl = env._hyb_ctrl = _planner_cls()(env, clip_actions=True)
    env._hyb_plan = torch.zeros(env.num_envs, 8, device=env.device)
    env._hyb_key = None
    am = env.action_manager
    process = am.process_action

    def process_with_residual(action: torch.Tensor) -> None:
      a = (env._hyb_plan + ALPHA * action.to(env._hyb_plan.device)).clamp(-1.0, 1.0)
      process(a)

    am.process_action = process_with_residual
  return ctrl


def _planner_cls():
  """PlannedTask1, or with T1_RING_NOISE set a subclass that sees the ring
  through dual_task1_noise's sensor: the same reading the policy observes."""
  from types import SimpleNamespace

  from planner import obstacles as OB
  from planner.task1_planner import ARMS, D, LR as PLR, T1, PlannedTask1, jaw_axis

  if not N.NOISY:
    return PlannedTask1

  class SensorPlanned(PlannedTask1):
    def _observe(self):
      env = self.env
      o = env.scene.env_origins
      ring, ring_q = N.ring_reading(env)
      sc = SimpleNamespace(
        tools=torch.stack([D.tool_pos(env, asset_name=a) for a in ARMS], dim=1),
        ring=ring, ring_q=ring_q, drop=OB.ring_drop(ring_q),
        goal=env.scene["goal"].data.root_link_pos_w - o,
        peg=env.scene["peg"].data.root_link_pos_w - o,
        holding=T1._holding(env),
        on_goal=PLR.block_at_goal(env),
        axis=[jaw_axis(env, a) for a in ARMS],
      )
      sc.grips = [self.grasps.candidates(sc, a, sc.axis[a])[0] for a in range(2)]
      return sc

  return SensorPlanned


def reset_planner(env, env_ids: torch.Tensor | None = None) -> None:
  ctrl = getattr(env, "_hyb_ctrl", None)
  if ctrl is not None:
    ctrl.reset(env_ids)
    env._hyb_key = None          # recompute a_plan for the reset envs


def obs_plan(env) -> torch.Tensor:
  """(n, 8) the planner's action for this step: steps the planner once per env
  step and caches the result for the action wrapper."""
  ctrl = _planner(env)
  if ctrl is None:
    return torch.zeros(env.num_envs, 8, device=env.device)
  key = int(getattr(env, "common_step_counter", -1))
  if env._hyb_key != key:
    with torch.no_grad():
      env._hyb_plan = ctrl.act().to(env.device)
    env._hyb_key = key
  return env._hyb_plan


def m_alpha(env) -> torch.Tensor:
  return torch.full((env.num_envs,), ALPHA, device=env.device)


def m_residual(env) -> torch.Tensor:
  """Mean |executed - planned| over the 8 action dims: how much PPO moves the plan."""
  plan = getattr(env, "_hyb_plan", None)
  if plan is None:
    return torch.zeros(env.num_envs, device=env.device)
  return (env.action_manager.action - plan).abs().mean(-1)


def dual_task1_hybrid_env_cfg(play: bool = False):
  cfg = S.dual_task1_staged_env_cfg(play=play)
  if N.NOISY:
    N.add_ring_noise(cfg)     # policy and planner read the same noisy ring sensor
  # After reset_task1_staged, so the planner restarts on the new scene.
  cfg.events["reset_hybrid_planner"] = EventTermCfg(mode="reset", func=reset_planner)
  cfg.observations["critic"].terms["plan"] = ObservationTermCfg(func=obs_plan)
  cfg.metrics["hyb_alpha"] = MetricsTermCfg(func=m_alpha, reduce="last")
  cfg.metrics["residual_mean"] = MetricsTermCfg(func=m_residual, reduce="mean")
  return cfg
