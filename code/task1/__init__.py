"""Registers the Task 1 environments with mjlab's task registry.

  DualArm-Task1-Naive    reward v0, for reference (dual_task1.py)
  DualArm-Task1-Staged   reward v1.1: pure PPO without noise (dual_task1_staged.py)
  DualArm-Task1-Noisy    the same, but the policy sees the ring through the noisy
                         pose sensor set by T1_RING_NOISE (dual_task1_noise.py)
  DualArm-Task1-Hybrid   planner action + HYB_ALPHA * PPO residual (dual_task1_hybrid.py);
                         HYB_ALPHA=0 is the planner alone

The PPO settings below are the ones every Task 1 run used (as logged by W&B,
project csc413-dual-psm). The on-policy runner comes from the simulator
package, which is not included (see README).
"""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.tasks.registry import register_mjlab_task

from sim.rl.runner import OnPolicyRunner  # not included (see README)

from .dual_task1 import dual_task1_env_cfg
from .dual_task1_hybrid import dual_task1_hybrid_env_cfg
from .dual_task1_noise import dual_task1_noisy_env_cfg
from .dual_task1_staged import dual_task1_staged_env_cfg

ACTOR = "task1.actor:BoundedActorMLPStdLowEnt"


def ppo_cfg(experiment_name: str, max_iterations: int, bounded_actor: bool = True):
  """rsl-rl PPO: 1024 envs x 24 steps per iteration, MLPs 256-256-128 (ELU)
  with observation normalisation for actor and critic."""
  cfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(256, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5,
                        "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(
      hidden_dims=(256, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=12,
      learning_rate=3.0e-4,
      schedule="fixed",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name=experiment_name,
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=max_iterations,
    clip_actions=1.0,
    obs_groups={"actor": ("critic",), "critic": ("critic",)},   # state-based: both see the task state
  )
  cfg.wandb_project = "csc413-dual-psm"
  if bounded_actor:
    cfg.actor.class_name = ACTOR
  return cfg


for task_id, env_fn, name, iters, bounded in (
  ("DualArm-Task1-Naive", dual_task1_env_cfg, "dual_task1_naive", 6000, False),
  ("DualArm-Task1-Staged", dual_task1_staged_env_cfg, "dual_task1_staged", 6000, True),
  ("DualArm-Task1-Noisy", dual_task1_noisy_env_cfg, "dual_task1_noisy", 6000, True),
  # Hybrid runs: 1500 iterations. (Seed 42, alpha 0.25, without noise ran 6000;
  # its checkpoint at iteration 1500 is the one evaluated.)
  ("DualArm-Task1-Hybrid", dual_task1_hybrid_env_cfg, "dual_task1_hybrid", 1500, True),
):
  register_mjlab_task(
    task_id=task_id,
    env_cfg=env_fn(),
    play_env_cfg=env_fn(play=True),
    rl_cfg=ppo_cfg(name, iters, bounded),
    runner_cls=OnPolicyRunner,
  )
