"""Circular-orbit geometry: distance to the satellite and Doppler over a pass."""
from dataclasses import dataclass

import numpy as np

EARTH_RADIUS_KM = 6371.0
EARTH_MU = 398600.4418  # gravitational parameter, km^3/s^2
LIGHT_SPEED_KM_S = 299792.458


def slant_range_km(altitude_km, elevation_deg):
    """Distance from station to satellite at a given elevation angle."""
    el = np.radians(elevation_deg)
    orbit = EARTH_RADIUS_KM + altitude_km
    return np.sqrt(orbit**2 - (EARTH_RADIUS_KM * np.cos(el)) ** 2) - EARTH_RADIUS_KM * np.sin(el)


def orbital_period_s(altitude_km):
    """Time for one circular orbit."""
    return 2 * np.pi * np.sqrt((EARTH_RADIUS_KM + altitude_km) ** 3 / EARTH_MU)


@dataclass(frozen=True)
class Pass:
    time_s: np.ndarray  # zero at closest approach
    elevation_deg: np.ndarray
    range_km: np.ndarray
    doppler_hz: np.ndarray


def overhead_pass(altitude_km, frequency_hz, max_elevation_deg=90.0, samples=601):
    """One pass, horizon to horizon. Earth's rotation is ignored."""
    if not 0 < max_elevation_deg <= 90:
        raise ValueError("max_elevation_deg must be above 0 and at most 90")
    orbit = EARTH_RADIUS_KM + altitude_km
    el_max = np.radians(max_elevation_deg)
    # Smallest Earth-centre angle between station and satellite during the pass.
    closest = np.arccos(EARTH_RADIUS_KM / orbit * np.cos(el_max)) - el_max
    horizon = np.arccos(EARTH_RADIUS_KM / orbit)
    half_arc = np.arccos(np.clip(np.cos(horizon) / np.cos(closest), -1, 1))
    along = np.linspace(-half_arc, half_arc, samples)

    rate = 2 * np.pi / orbital_period_s(altitude_km)
    cos_angle = np.cos(closest) * np.cos(along)
    distance = np.sqrt(orbit**2 + EARTH_RADIUS_KM**2 - 2 * orbit * EARTH_RADIUS_KM * cos_angle)
    elevation = np.degrees(np.arcsin(np.clip((orbit * cos_angle - EARTH_RADIUS_KM) / distance, -1, 1)))
    range_rate = orbit * EARTH_RADIUS_KM * np.cos(closest) * np.sin(along) * rate / distance
    return Pass(along / rate, elevation, distance, -range_rate / LIGHT_SPEED_KM_S * frequency_hz)
