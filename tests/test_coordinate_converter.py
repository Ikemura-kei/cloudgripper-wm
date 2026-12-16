"""The camera-to-robot fit: the same curve whatever scikit-learn is installed (2026-12-16: 1.9 solved LinearRegression
at rank 2 of 4 and put every object up to 7 mm off)."""
from pathlib import Path

import numpy as np
import pytest

from cloudgripper_wm.utils.coordinate_converter import CoordinateConverter

POINTS = Path(__file__).resolve().parents[1] / "cloudgripper_wm/camera_params/cam-to-robot-points"


@pytest.mark.parametrize("cell", ["cr20", "cr23"])
def test_fit_meets_its_calibration_points(cell):
    c = CoordinateConverter(str(POINTS / f"camera-to-robot-{cell}.yaml"))
    px = np.array(list(c.data_dict.keys()), float)
    xy = np.array(list(c.data_dict.values()), float)
    got = np.array([c.px_py_to_x_y(*p) for p in px])
    assert np.abs(got - xy).max() * 140 < 2.0  # mm (cell 23: 1.1); the rank-2 fit was up to 9 mm off these
    back = np.array([c.x_y_to_px_py(*q) for q in xy])
    assert np.abs(back - px).max() < 6.0  # px (cell 23: 4)


def test_full_rank_curve_on_cell_20():
    """Values of the fit as it was while the play data, the layouts and the tip model were recorded (scikit-learn 1.7.2)."""
    c = CoordinateConverter(str(POINTS / "camera-to-robot-cr20.yaml"))
    for (px, py), want in (((274, 339), (0.6298, 0.6198)), ((257.7, 337.7), (0.6269, 0.6547)), ((432, 232), (0.3935, 0.2714))):
        assert np.allclose(c.px_py_to_x_y(px, py), want, atol=2e-4)
    assert np.allclose(c.x_y_to_px_py(*c.px_py_to_x_y(242, 351)), (242, 351), atol=1.0)
