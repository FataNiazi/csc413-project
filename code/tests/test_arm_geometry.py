"""Pure-geometry pieces of the planner's arm-distance model (no env needed)."""

import numpy as np
import torch

from planner.arm_geometry import fit_cover_capsule, segment_distance


def _brute_segment_distance(a1, b1, a2, b2, n=401):
  t = np.linspace(0.0, 1.0, n)
  p = a1 + np.outer(t, b1 - a1)
  q = a2 + np.outer(t, b2 - a2)
  return np.linalg.norm(p[:, None] - q[None], axis=-1).min()


def test_segment_distance_known_cases():
  def d(a1, b1, a2, b2):
    return float(segment_distance(*(torch.tensor(x, dtype=torch.float64) for x in (a1, b1, a2, b2))))

  # Crossing at right angles, 1 apart in z.
  assert abs(d([-1, 0, 0], [1, 0, 0], [0, -1, 1], [0, 1, 1]) - 1.0) < 1e-12
  # Parallel and overlapping: the gap between the lines.
  assert abs(d([0, 0, 0], [2, 0, 0], [1, 0.5, 0], [3, 0.5, 0]) - 0.5) < 1e-12
  # Collinear, end to end with a gap.
  assert abs(d([0, 0, 0], [1, 0, 0], [3, 0, 0], [4, 0, 0]) - 2.0) < 1e-12
  # Closest points at an endpoint of one segment.
  assert abs(d([0, 0, 0], [1, 0, 0], [2, 1, 0], [2, -1, 0]) - 1.0) < 1e-12


def test_segment_distance_matches_brute_force():
  rng = np.random.default_rng(0)
  S = rng.normal(size=(200, 4, 3))
  got = segment_distance(*(torch.tensor(S[:, i]) for i in range(4))).numpy()
  want = np.array([_brute_segment_distance(*s) for s in S])
  # Brute force only overestimates (sampled), by at most ~half a sample step.
  assert np.all(got <= want + 1e-9)
  assert np.max(want - got) < 0.02


def test_cover_capsule_contains_its_hulls():
  rng = np.random.default_rng(1)
  hulls = [(rng.normal(size=(8, 3)) * [3.0, 0.5, 0.5], 0.0) for _ in range(3)]
  hulls.append((np.array([[2.0, 0.2, 0.0], [2.5, -0.2, 0.1]]), 0.3))
  a, b, r = fit_cover_capsule(hulls)
  for pts, rad in hulls:
    ab = b - a
    t = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-18), 0.0, 1.0)
    dist = np.linalg.norm(pts - (a + t[:, None] * ab), axis=-1)
    assert np.all(dist + rad <= r + 1e-9)


def test_cover_capsule_pulls_ends_in():
  # A spindle along x, fat in the middle and pointed at the ends: the radius
  # is set by the middle, so the caps need not overhang the tips by a whole
  # radius (ends at the extreme projections would reach x = +-5.5).
  x = np.linspace(-5.0, 5.0, 101)
  y = 0.5 * (1.0 - (x / 5.0) ** 2)
  pts = np.concatenate([np.stack([x, y, 0 * x], 1), np.stack([x, -y, 0 * x], 1)])
  a, b, r = fit_cover_capsule([(pts, 0.0)])
  assert abs(r - 0.5) < 1e-9
  ext = max(abs(a[0]), abs(b[0])) + r
  assert ext < 5.0 + 1e-6
