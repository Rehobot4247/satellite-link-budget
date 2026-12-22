"""How well could a small station on Mount Entoto, Addis Ababa, receive NOAA-19?

Run from the project folder:  python examples/entoto_noaa19.py
"""
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from linkbudget import (GroundStation, Site, Transmitter, horizon_at, link_budget,
                        mismatch_loss_db, sky_track, slant_range_km, split_passes, terrain_mask_deg)

# Published values (sources in README).
ENTOTO = Site("Entoto Observatory", 9.108353, 38.807388)
GROUND_M = 3169
ALTITUDE_KM, INCLINATION_DEG = 870, 98.7
SATELLITE = Transmitter(frequency_hz=137.1e6, eirp_dbm=37)

# Station type, as in 2018: V-dipole, LNA at the antenna, 75 ohm coaxial cable.
# The numbers are typical values, NOT measurements: replace them with your own.
MAST_M = 10
CABLE_M, CABLE_LOSS_DB_PER_M = 20, 0.07  # RG-6 near 137 MHz
STATION = GroundStation(antenna_gain_dbi=2.1, antenna_temp_k=1000, lna_gain_db=20,
                        lna_noise_figure_db=1, cable_loss_db=CABLE_M * CABLE_LOSS_DB_PER_M,
                        receiver_noise_figure_db=6, bandwidth_hz=40e3)
POLARISATION_LOSS_DB = 3  # linear V-dipole receiving a circular signal
MISMATCH_LOSS_DB = mismatch_loss_db(antenna_ohm=50, cable_ohm=75)
FADING_ALLOWANCE_DB = 1
OTHER_LOSSES_DB = POLARISATION_LOSS_DB + MISMATCH_LOSS_DB + FADING_ALLOWANCE_DB
REQUIRED_CN_DB = 10   # usual rule of thumb for clean FM reception

DAYS, STEP_S = 30, 10
CITY_AZIMUTH, CITY_KM = 210, 11  # a point in Addis Ababa, south-west of Entoto


def load_terrain():
    rows = np.genfromtxt(ROOT / "data" / "entoto_terrain.csv", delimiter=",", skip_header=2)
    return rows[0, 1:], rows[1:, 0], rows[1:, 1:]


def main():
    distance_km, azimuths, heights = load_terrain()
    masks = np.array([terrain_mask_deg(distance_km, h, GROUND_M + MAST_M) for h in heights])
    worst = masks.argmax()
    print(f"{ENTOTO.name}: {ENTOTO.latitude_deg} N, {ENTOTO.longitude_deg} E, {GROUND_M} m")
    print(f"Highest terrain angle: {masks[worst]:.2f} deg, towards azimuth {azimuths[worst]:.0f}")

    # The same slope seen from the city, looking back up at Entoto.
    slope = heights[azimuths == CITY_AZIMUTH][0]
    n = int(np.flatnonzero(distance_km == CITY_KM)[0])
    back_km = CITY_KM - np.concatenate(([0], distance_km[:n + 1]))
    back_m = np.concatenate(([GROUND_M], slope[:n + 1]))
    city_antenna = slope[n] + MAST_M
    city_mask = terrain_mask_deg(back_km, back_m, city_antenna)
    print(f"From the city, looking at Entoto: {city_mask:.1f} deg")

    print(f"Cable loss: {STATION.cable_loss_db:.1f} dB, antenna to cable mismatch: {MISMATCH_LOSS_DB:.2f} dB")
    print("\nElevation  Range km  C/N dB  Margin dB")
    for el in (0, 5, 10, 20, 30, 60, 90):
        d = slant_range_km(ALTITUDE_KM, el)
        r = link_budget(SATELLITE, STATION, d, REQUIRED_CN_DB, OTHER_LOSSES_DB)
        print(f"{el:7d}   {d:8.0f}  {r.cn_db:6.1f}  {r.margin_db:9.1f}")

    no_lna = replace(STATION, lna_gain_db=0, lna_noise_figure_db=0)
    print(f"What the LNA adds: {no_lna.noise_dbm - STATION.noise_dbm:.1f} dB")

    track = sky_track(ENTOTO, ALTITUDE_KM, INCLINATION_DEG, DAYS, STEP_S)
    r = link_budget(SATELLITE, STATION, track.range_km, REQUIRED_CN_DB, OTHER_LOSSES_DB)
    horizon = np.maximum(horizon_at(track.azimuth_deg, azimuths, masks), 0)
    usable = (track.elevation_deg > horizon) & (r.margin_db > 0)
    passes = split_passes(usable)
    peaks = np.array([track.elevation_deg[a:b].max() for a, b in passes])
    print(f"\nAverage over {DAYS} simulated days")
    print(f"Passes per day: {len(passes) / DAYS:.1f}, of which {(peaks >= 30).sum() / DAYS:.1f} rise above 30 deg")
    print(f"Reception time per day: {usable.sum() * STEP_S / 60 / DAYS:.0f} min")

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    blue, red = "#1f4e79", "#b03a2e"
    fig, ax = plt.subplots(2, 1, figsize=(9, 8), layout="constrained")
    ax[0].fill_between(np.concatenate(([0], distance_km)), np.concatenate(([GROUND_M], slope)),
                       2000, color="#b9a88f", lw=0)
    ax[0].plot(0, GROUND_M + MAST_M, "^", color=blue, ms=10)
    ax[0].annotate("Entoto station: open sky", (0, GROUND_M), xytext=(14, 12),
                   textcoords="offset points", color=blue)
    ax[0].plot([CITY_KM, 0], [city_antenna, city_antenna + np.tan(np.radians(city_mask)) * CITY_KM * 1000],
               color=red, ls="--", lw=1.5)
    ax[0].plot(CITY_KM, city_antenna, "^", color=red, ms=10)
    ax[0].annotate(f"City station: Entoto hides\nthe sky below {city_mask:.0f}°", (CITY_KM, city_antenna),
                   xytext=(10, 22), textcoords="offset points", color=red)
    ax[0].set(xlim=(-0.4, 20), ylim=(2000, 3500), ylabel="Height above sea level (m)",
              xlabel="Distance from Entoto towards the south-west (km)",
              title="Real terrain from Mount Entoto across Addis Ababa")

    a, b = passes[int(np.argmin(np.abs(peaks - 60)))]
    minutes = (track.time_s[a:b] - track.time_s[a:b][track.elevation_deg[a:b].argmax()]) / 60
    ax[1].plot(minutes, r.margin_db[a:b], color=blue, lw=2)
    ax[1].axhline(0, color=red, lw=1.5, ls="--")
    ax[1].text(minutes[-1], 0.4, "minimum for a clean picture", color=red, ha="right", va="bottom")
    ax[1].set(ylim=(-2, None), xlabel="Minutes from highest point", ylabel="Link margin (dB)",
              title=f"One NOAA-19 pass over Entoto, rising to {track.elevation_deg[a:b].max():.0f}°")
    ax[1].margins(x=0)
    for one in ax:
        one.grid(alpha=0.25)
    out = ROOT / "docs" / "entoto_noaa19.png"
    fig.savefig(out, dpi=150)
    print(f"Chart saved: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
