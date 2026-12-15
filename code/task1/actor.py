"""Actor network class used by every Task 1 PPO and hybrid run.

An MLP actor (256-256-128, ELU) with a soft penalty on action std above 1.0,
paired with entropy coefficient 0.005: at equilibrium
entropy_coef / sigma == 2 * BOUNDS_COEF * (sigma - 1), which puts the std at
~1.21. Without the bound, the std drifted 0.5 -> 2.8 once the naive reward went
flat (run 1xcaxun9). The base class that adds the penalty belongs to the
simulator package, which is not included (see README).
"""

from sim.rl.bounded_actor import SIGMA_SOFT_BOUND, BoundedActorMLP  # not included (see README)


class BoundedActorMLPStdLowEnt(BoundedActorMLP):
  """Bounded-std MLP actor at entropy coefficient 0.005."""

  _SIGMA_MAX = SIGMA_SOFT_BOUND
  _ENTROPY_COEF = 0.005
