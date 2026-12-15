"""Candidate-path search of the planner (planner.paths), no env needed."""

import torch

from planner import paths as PA


def _ab():
  A = torch.tensor([[0.00, 0.0, 0.03]])
  B = torch.tensor([[0.06, 0.0, 0.03]])
  return A, B


def test_candidates_include_the_straight_line_and_end_at_the_targets():
  A, B = _ab()
  W = PA.polylines(A, B)
  assert W.shape[-2:] == (4, 3)
  assert torch.allclose(W[0, :, 0], A.expand(W.shape[1], 3))
  assert torch.allclose(W[0, :, -1], B.expand(W.shape[1], 3))
  straight = (W[0, :, 1] - A[0]).norm(dim=-1).lt(1e-9) & (W[0, :, 2] - B[0]).norm(dim=-1).lt(1e-9)
  assert bool(straight.any())


def test_free_space_takes_the_straight_line():
  A, B = _ab()
  W, ok, _, t = PA.plan_move(A, B, lambda X, ids: torch.full(X.shape[:-1], 1.0), 0.0)
  assert bool(ok[0])
  assert abs(float(t[0]) - 0.06 / PA.POS_SCALE - PA.CORNER_STEPS) < 1e-3


def test_goes_over_a_wall():
  # A wall at x = 0.03 up to z = 0.05: clearance is the distance above its top
  # when over it, positive elsewhere.
  def clear(X, ids):
    over = (X[..., 0] - 0.03).abs() < 0.005
    return torch.where(over, X[..., 2] - 0.052, torch.full_like(X[..., 2], 1.0))

  A, B = _ab()
  W, ok, _, _ = PA.plan_move(A, B, clear, 0.0)
  assert bool(ok[0])
  X = PA.sample(W[0], 400)
  over = (X[:, 0] - 0.03).abs() < 0.005
  assert float(X[over, 2].min()) >= 0.052 - 2e-4      # (sampling between the checked points)


def test_path_ends_are_exempt_from_the_margin():
  # Start and end both just inside the margin; the middle is free.
  def clear(X, ids):
    near_end = ((X - torch.tensor([0.0, 0.0, 0.03])).norm(dim=-1) < 0.001) | \
               ((X - torch.tensor([0.06, 0.0, 0.03])).norm(dim=-1) < 0.001)
    return torch.where(near_end, torch.full_like(X[..., 0], -0.001), torch.full_like(X[..., 0], 1.0))

  A, B = _ab()
  _, ok, _, _ = PA.plan_move(A, B, clear, 0.0)
  assert bool(ok[0])


def test_standby_prefers_cheap_clear_spots():
  cands = torch.tensor([[0.0, 0.0, 0.05], [0.02, 0.0, 0.05], [0.10, 0.0, 0.05]])
  cur = torch.tensor([[0.0, 0.0, 0.05]])
  # The spot where the arm already is would collide; the nearest clear one wins.
  clear = lambda X, ids: torch.tensor([[-0.01, 0.02, 0.02]])  # noqa: E731
  spot, ok, _ = PA.choose_standby(cands, cur, cur, clear, 0.0)
  assert bool(ok[0]) and torch.allclose(spot[0], cands[1])
