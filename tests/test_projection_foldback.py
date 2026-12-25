"""Rays far outside the field of view must not reappear inside the image through lens distortion."""

from __future__ import annotations

import numpy as np
import pytest

from rellis3d_devkit.calibration import Calibration
from rellis3d_devkit.geometry import plumb_bob_max_radius_sq, project_points_pinhole

K = np.array([[2794.6, 0.0, 878.3], [0.0, 2786.6, 624.9], [0.0, 0.0, 1.0]])
FOLDING = np.array([-0.1206, -0.0206, 0.0003, -0.0031, 0.0])


def _fan(azimuth_deg: float) -> np.ndarray:
    a = np.radians(np.arange(0.0, 89.9, 0.05))
    b = np.radians(azimuth_deg)
    return 10.0 * np.column_stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)])


@pytest.mark.parametrize("azimuth_deg", range(0, 360, 15))
def test_rays_leaving_the_image_never_come_back(azimuth_deg: int) -> None:
    valid = project_points_pinhole(_fan(azimuth_deg), np.eye(4), K, FOLDING)[2]
    assert valid[0]
    first_outside = int(np.argmin(valid))
    assert not valid[first_outside:].any()


def test_fold_radius() -> None:
    assert plumb_bob_max_radius_sq(None) == float("inf")
    assert plumb_bob_max_radius_sq(np.zeros(5)) == float("inf")
    s = plumb_bob_max_radius_sq(FOLDING)
    assert 1.0 + 3.0 * FOLDING[0] * s + 5.0 * FOLDING[1] * s * s == pytest.approx(0.0, abs=1e-9)


def test_bundled_cameras_keep_their_whole_image() -> None:
    cal = Calibration.for_sequence("00000")
    for k, dist, w, h in (
        (cal.basler.K, cal.basler.dist, 1920, 1200),
        (cal.stereo.M1, cal.stereo.D1, 800, 592),
        (cal.stereo.M2, cal.stereo.D2, 800, 592),
    ):
        k = np.asarray(k).reshape(3, 3)
        corner = np.array([max(k[0, 2], w - k[0, 2]) / k[0, 0], max(k[1, 2], h - k[1, 2]) / k[1, 1]])
        assert plumb_bob_max_radius_sq(dist) > 1.5 * float(corner @ corner)
