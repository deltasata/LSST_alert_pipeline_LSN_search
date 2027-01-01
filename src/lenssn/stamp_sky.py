"""Where north is in a postage stamp.

The stamps are cut from the images as the camera took them, so the direction of
north differs from visit to visit. The header of a stamp says how its pixels lie
on the sky; the eight numbers kept with the images as ``sky`` are::

    CRPIX1 CRPIX2 CRVAL1 CRVAL2 CD1_1 CD1_2 CD2_1 CD2_2

(FITS convention: pixel 1 is the first one, CRVAL and CD in degrees, tangent
projection).
"""

from __future__ import annotations

from typing import Any

import numpy as np

NUMBERS = ("CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2")


def sky_numbers(header: Any) -> np.ndarray | None:
    """The eight numbers of a stamp's header, or ``None`` where it has none."""
    try:
        at = [float(header[k]) for k in ("CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2")]
        if "CD1_1" in header:
            matrix = [float(header.get(k, 0.0)) for k in NUMBERS[4:]]
        else:
            matrix = [
                float(header.get(f"PC{i}_{j}", 1.0 if i == j else 0.0))
                * float(header.get(f"CDELT{i}", 1.0))
                for i in (1, 2)
                for j in (1, 2)
            ]
    except (KeyError, TypeError, ValueError):
        return None
    out = np.array(at + matrix, dtype="float64")
    turned = out[4] * out[7] - out[5] * out[6]
    return out if np.isfinite(out).all() and turned != 0 else None


def directions(sky: Any) -> tuple[float, float]:
    """The directions of north and of east in the image, in degrees from the
    second pixel axis (up, when the first row is drawn at the bottom) towards the
    first one (right)."""
    inverse = np.linalg.inv(np.asarray(sky, dtype="float64")[4:].reshape(2, 2))
    (east_x, north_x), (east_y, north_y) = inverse
    return (
        float(np.degrees(np.arctan2(north_x, north_y))),
        float(np.degrees(np.arctan2(east_x, east_y))),
    )


__all__ = ["NUMBERS", "directions", "sky_numbers"]
