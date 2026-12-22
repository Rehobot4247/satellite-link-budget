"""Where a satellite appears in the sky of a real place, with Earth's rotation."""
from dataclasses import dataclass

import numpy as np

from .geometry import EARTH_RADIUS_KM, orbital_period_s

EARTH_ROTATION_RAD_S = 7.2921159e-5
EARTH_J2 = 1.08263e-3  # effect of Earth's flattening on the orbit
EQUATOR_RADIUS_KM = 6378.137


@dataclass(frozen=True)
class Site:
    name: str
    latitude_deg: float
    longitude_deg: float


@dataclass(frozen=True)
class SkyTrack:
    time_s: np.ndarray
    azimuth_deg: np.ndarray  # clockwise from north
    elevation_deg: np.ndarray
    range_km: np.ndarray


def sky_track(site, altitude_km, inclination_deg, days=1.0, step_s=10.0, start_longitude_deg=0.0):
    """Follow a circular orbit from the site.

    The satellite starts by crossing the equator northwards at start_longitude_deg. This gives
    realistic statistics over many days, not the timetable of a real satellite.
    """
    t = np.arange(0, days * 86400, step_s)
    orbit = EARTH_RADIUS_KM + altitude_km
    rate = 2 * np.pi / orbital_period_s(altitude_km)
    inc = np.radians(inclination_deg)
    plane_drift = -1.5 * EARTH_J2 * (EQUATOR_RADIUS_KM / orbit) ** 2 * rate * np.cos(inc)

    along = rate * t
    node = np.radians(start_longitude_deg) + (plane_drift - EARTH_ROTATION_RAD_S) * t
    x = orbit * (np.cos(node) * np.cos(along) - np.sin(node) * np.sin(along) * np.cos(inc))
    y = orbit * (np.sin(node) * np.cos(along) + np.cos(node) * np.sin(along) * np.cos(inc))
    z = orbit * np.sin(along) * np.sin(inc)

    lat, lon = np.radians(site.latitude_deg), np.radians(site.longitude_deg)
    east = -np.sin(lon) * x + np.cos(lon) * y
    outward = np.cos(lon) * x + np.sin(lon) * y
    north = -np.sin(lat) * outward + np.cos(lat) * z
    up = np.cos(lat) * outward + np.sin(lat) * z - EARTH_RADIUS_KM
    distance = np.sqrt(east**2 + north**2 + up**2)
    return SkyTrack(t, np.degrees(np.arctan2(east, north)) % 360,
                    np.degrees(np.arcsin(up / distance)), distance)


def horizon_at(azimuth_deg, mask_azimuth_deg, mask_deg):
    """Terrain horizon in any direction, interpolated between measured directions."""
    return np.interp(azimuth_deg, mask_azimuth_deg, mask_deg, period=360)


def split_passes(visible):
    """Index ranges (start, stop) of each unbroken run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], visible, [False])).astype(int)))
    return list(zip(edges[::2], edges[1::2]))
