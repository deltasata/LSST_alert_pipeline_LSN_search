"""The direction of north in a postage stamp."""

from __future__ import annotations

import numpy as np
import pytest

from lenssn.stamp_sky import directions, sky_numbers

SCALE = 0.2 / 3600


def header(angle: float, **more: float) -> dict[str, float]:
    """North ``angle`` degrees from up towards the right, east to the left of north."""
    a = np.radians(angle)
    out = {"CRPIX1": 16.0, "CRPIX2": 16.0, "CRVAL1": 150.0, "CRVAL2": 2.0}
    out |= {
        "CD1_1": -SCALE * np.cos(a),
        "CD1_2": SCALE * np.sin(a),
        "CD2_1": SCALE * np.sin(a),
        "CD2_2": SCALE * np.cos(a),
    }
    return {**out, **more}


@pytest.mark.parametrize("angle", [0.0, 30.0, 126.5, -80.0])
def test_north_and_east(angle: float) -> None:
    north, east = directions(sky_numbers(header(angle)))
    assert north == pytest.approx(angle)
    assert (east - north + 90) % 360 == pytest.approx(0.0, abs=1e-9)


def test_the_matrix_may_be_written_as_pc_and_cdelt() -> None:
    whole = header(30.0)
    parts = {k: v for k, v in whole.items() if not k.startswith("CD")}
    for i in (1, 2):
        parts[f"CDELT{i}"] = SCALE
        for j in (1, 2):
            parts[f"PC{i}_{j}"] = whole[f"CD{i}_{j}"] / SCALE
    one, two = sky_numbers(parts), sky_numbers(whole)
    assert one is not None and two is not None
    assert np.allclose(one, two, rtol=1e-12, atol=0)


def test_a_header_without_them_gives_nothing() -> None:
    assert sky_numbers({}) is None
    assert sky_numbers(header(0.0, CD1_1=0.0, CD2_2=0.0)) is None
    assert sky_numbers(header(0.0, CRVAL1=float("nan"))) is None
