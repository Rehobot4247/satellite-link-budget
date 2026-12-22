import numpy as np
import pytest

from linkbudget import (GroundStation, Site, Transmitter, first_fresnel_radius_m,
                        free_space_loss_db, horizon_at, link_budget, min_clearance_ratio,
                        mismatch_loss_db, orbital_period_s, overhead_pass, sky_track,
                        slant_range_km, split_passes, terrain_mask_deg)

F = 137.1e6


def station(**changes):
    values = dict(antenna_gain_dbi=3, antenna_temp_k=1000, lna_gain_db=20, lna_noise_figure_db=1,
                  cable_loss_db=3, receiver_noise_figure_db=6, bandwidth_hz=40e3)
    return GroundStation(**(values | changes))


def test_path_loss_matches_physics_definition():
    expected = 20 * np.log10(4 * np.pi * 1_000_000 * F / 299792458)
    assert free_space_loss_db(1000, F) == pytest.approx(expected, abs=1e-3)


def test_range_overhead_equals_altitude():
    assert slant_range_km(870, 90) == pytest.approx(870)


def test_range_at_horizon():
    assert slant_range_km(870, 0) == pytest.approx(np.sqrt(7241**2 - 6371**2))


def test_period_matches_value_published_by_noaa():
    assert orbital_period_s(870) / 60 == pytest.approx(102.14, abs=0.2)


def test_pass_agrees_with_slant_range_formula():
    p = overhead_pass(870, F, max_elevation_deg=40)
    assert p.elevation_deg.max() == pytest.approx(40, abs=1e-6)
    assert p.elevation_deg[[0, -1]] == pytest.approx([0, 0], abs=1e-6)
    assert p.range_km == pytest.approx(slant_range_km(870, p.elevation_deg))


def test_doppler_matches_change_in_range():
    p = overhead_pass(870, F, samples=4001)
    numeric = -np.gradient(p.range_km, p.time_s) / 299792.458 * F
    assert p.doppler_hz[1:-1] == pytest.approx(numeric[1:-1], abs=0.5)
    assert p.doppler_hz[0] > 0 > p.doppler_hz[-1]


def test_noise_of_290_k_in_1_hz_is_minus_174_dbm():
    quiet = station(antenna_temp_k=290, lna_noise_figure_db=0, lna_gain_db=200, bandwidth_hz=1)
    assert quiet.noise_dbm == pytest.approx(-173.98, abs=0.01)


def test_amplifier_at_antenna_hides_cable_loss():
    penalty = lambda gain: (station(lna_gain_db=gain, cable_loss_db=6).system_temp_k
                            - station(lna_gain_db=gain, cable_loss_db=0).system_temp_k)
    assert penalty(20) == pytest.approx(penalty(0) / 100)


def test_doubling_distance_costs_six_db():
    tx = Transmitter(F, 37)
    near, far = (link_budget(tx, station(), d, 10) for d in (1000, 2000))
    assert near.margin_db - far.margin_db == pytest.approx(6.02, abs=0.01)


def test_flat_ground_gives_no_mask_above_horizon():
    assert terrain_mask_deg([0, 5, 10], [0, 0, 0], antenna_height_m=10) < 0


def test_ridge_mask_angle():
    assert terrain_mask_deg([0, 4], [200, 650], 210) == pytest.approx(np.degrees(np.arctan(439.06 / 4000)), abs=0.01)


def test_fresnel_radius_mid_path():
    assert first_fresnel_radius_m(5, 5, 300e6) == pytest.approx(49.98, abs=0.05)


def test_blocked_and_clear_ground_paths():
    d = [0, 5, 10]
    assert min_clearance_ratio(d, [0, 100, 0], 30, 30, 868e6) < 0
    assert min_clearance_ratio(d, [0, 0, 0], 60, 60, 868e6) > 0.6


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        overhead_pass(870, F, max_elevation_deg=0)
    with pytest.raises(ValueError):
        terrain_mask_deg([0], [100], 110)


def test_sky_track_agrees_with_slant_range_formula():
    track = sky_track(Site("Entoto", 9.108353, 38.807388), 870, 98.7)
    up = track.elevation_deg > 0
    assert track.range_km[up] == pytest.approx(slant_range_km(870, track.elevation_deg[up]))


def test_satellite_starts_overhead_and_leaves_to_the_north():
    track = sky_track(Site("equator", 0, 0), 870, 90, days=0.01)
    assert track.elevation_deg[0] == pytest.approx(90)
    assert min(track.azimuth_deg[5], 360 - track.azimuth_deg[5]) < 10


def test_pole_sees_every_orbit():
    track = sky_track(Site("pole", 90, 0), 870, 98.7, days=5)
    passes = split_passes(track.elevation_deg > 0)
    assert len(passes) == pytest.approx(5 * 86400 / orbital_period_s(870), abs=1)


def test_orbit_plane_follows_the_sun():
    # NOAA-19 crossed the equator at almost the same local time every day.
    from linkbudget.passes import EARTH_J2, EQUATOR_RADIUS_KM
    rate = 2 * np.pi / orbital_period_s(870)
    drift = -1.5 * EARTH_J2 * (EQUATOR_RADIUS_KM / 7241) ** 2 * rate * np.cos(np.radians(98.7))
    assert np.degrees(drift) * 86400 == pytest.approx(360 / 365.25, abs=0.03)


def test_horizon_wraps_around_north():
    assert horizon_at(355, [0, 90, 350], [2, 0, 4]) == pytest.approx(3)


def test_mismatch_loss():
    assert mismatch_loss_db(75, 75) == pytest.approx(0)
    assert mismatch_loss_db(50, 75) == pytest.approx(0.177, abs=0.001)  # VSWR 1.5
