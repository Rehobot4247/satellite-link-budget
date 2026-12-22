"""Terrain line of sight, for a satellite pass and for a ground-to-ground path."""
import numpy as np

from .geometry import EARTH_RADIUS_KM, LIGHT_SPEED_KM_S

EFFECTIVE_EARTH_FACTOR = 4 / 3  # standard allowance for bending in the atmosphere


def _earth_bulge_drop_m(distance_km):
    """How far the ground falls below a flat line at this distance."""
    return np.asarray(distance_km) ** 2 / (2 * EFFECTIVE_EARTH_FACTOR * EARTH_RADIUS_KM) * 1000


def terrain_mask_deg(distance_km, height_m, antenna_height_m):
    """Lowest elevation angle that clears a terrain profile seen from the antenna.

    Distances start at the antenna; heights share one datum (for example sea level).
    antenna_height_m is the antenna's own height above that datum.
    """
    distance = np.asarray(distance_km, dtype=float)
    height = np.asarray(height_m, dtype=float)
    ahead = distance > 0
    if not ahead.any():
        raise ValueError("the profile needs at least one point beyond the antenna")
    rise = height[ahead] - _earth_bulge_drop_m(distance[ahead]) - antenna_height_m
    return float(np.degrees(np.arctan2(rise, distance[ahead] * 1000)).max())


def first_fresnel_radius_m(d1_km, d2_km, frequency_hz):
    """Radius of the zone around the path that should stay mostly clear."""
    wavelength_m = LIGHT_SPEED_KM_S * 1000 / frequency_hz
    d1, d2 = np.asarray(d1_km) * 1000, np.asarray(d2_km) * 1000
    return np.sqrt(wavelength_m * d1 * d2 / (d1 + d2))


def min_clearance_ratio(distance_km, height_m, start_height_m, end_height_m, frequency_hz):
    """Worst clearance along a ground path, as a fraction of the first Fresnel radius.

    Below 0 the path is blocked. 0.6 or more is the usual target for a clear path.
    """
    distance = np.asarray(distance_km, dtype=float)
    height = np.asarray(height_m, dtype=float)
    if len(distance) < 3:
        raise ValueError("the profile needs at least one point between the two ends")
    d1 = distance[1:-1] - distance[0]
    d2 = distance[-1] - distance[1:-1]
    total = distance[-1] - distance[0]
    ray = start_height_m + (end_height_m - start_height_m) * d1 / total
    bulge = d1 * d2 / (2 * EFFECTIVE_EARTH_FACTOR * EARTH_RADIUS_KM) * 1000
    return float(((ray - height[1:-1] - bulge) / first_fresnel_radius_m(d1, d2, frequency_hz)).min())
