# Satellite Link Budget

Will a ground station hear a satellite, and for how long? This small Python tool answers that by combining three things that are often checked separately:

- **Link budget:** signal strength, noise and margin
- **Pass geometry:** distance, direction, elevation and Doppler shift, with Earth's rotation
- **Terrain line of sight:** which part of the pass a hill hides, and Fresnel clearance for ground-to-ground paths

![Terrain between Entoto and Addis Ababa, and link margin for one pass](docs/entoto_noaa19.png)

## Example: a small station on Mount Entoto, Addis Ababa

The site is the Entoto Observatory (9.1084° N, 38.8074° E, ground at 3169 m), with real terrain in 24 directions and NOAA-19 weather pictures at 137.1 MHz. The station has a V-dipole antenna, a low-noise amplifier (LNA) at the antenna and 75 ohm coaxial cable, the same type as a station I worked on in 2018 with the Ethiopian Space Science and Technology Institute (ESSTI).

| Result | Value |
|---|---|
| Highest terrain around the station | 0.3° above the horizon |
| Same check from the city, looking at Entoto | 4.1° |
| Margin at the horizon | 1.2 dB |
| Margin at 30° elevation | 8.4 dB |
| What the LNA adds | 3.3 dB |
| Passes per day (30-day average) | 4.5 |
| Reception time per day | 58 min |

On Entoto the terrain hides almost nothing and the margin stays positive down to the horizon, so nearly the whole pass is usable. Without the LNA, the signal near the horizon would be too weak. In the city, Entoto itself hides the low sky to the north-east.

NOAA-19 was transmitting in 2018 and was switched off in August 2025, so you cannot receive it today. I wrote this Python model in 2026 to look at that station again with calculation. Change the values in `examples/entoto_noaa19.py` to study another satellite or site.

## Run it

```bash
pip install -e ".[dev]"
python examples/entoto_noaa19.py
pytest
```

## Use it

```python
from linkbudget import GroundStation, Transmitter, link_budget, slant_range_km

satellite = Transmitter(frequency_hz=137.1e6, eirp_dbm=37)
station = GroundStation(antenna_gain_dbi=2.1, antenna_temp_k=1000, lna_gain_db=20,
                        lna_noise_figure_db=1, cable_loss_db=1.4,
                        receiver_noise_figure_db=6, bandwidth_hz=40e3)

distance = slant_range_km(altitude_km=870, elevation_deg=30)
result = link_budget(satellite, station, distance, required_cn_db=10, other_losses_db=4.2)
print(f"{result.margin_db:.1f} dB")  # 8.4 dB
```

## Where the numbers come from

| Input | Value | Source |
|---|---|---|
| Altitude, inclination, frequency | 870 km, 98.7°, 137.1 MHz | [NOAA POES status page](https://www.ospo.noaa.gov/Operations/POES/status.html) |
| Transmitted power (used as EIRP) | 37 dBm (5 W) | [Signal Identification Wiki](https://sigidwiki.com/wiki/APT) |
| Site coordinates | 9.108353° N, 38.807388° E | [Wikipedia](https://en.wikipedia.org/wiki/Entoto_Observatory_Space_Science_Research_Center) |
| Terrain | `data/entoto_terrain.csv` | NASA SRTM 30 m, read through [Open Topo Data](https://www.opentopodata.org/) |
| Station type | V-dipole, LNA, 75 ohm cable | The station I worked on in 2018 |
| Gain, noise, cable length, losses, required C/N | see the example file | Assumed typical values, not measurements |

## How it is checked

The tests compare the code with independent results: NOAA's published orbital period (102.14 min), thermal noise at 290 K (-174 dBm/Hz), Doppler calculated a second way from the change in distance, and the orbit plane turning once a year to follow the Sun.

## Limits

- Circular orbit and round Earth. Pass numbers are averages, not a timetable; use SGP4 with real orbit data for that.
- Terrain is sampled at 12 distances up to 20 km in each direction, so a narrow peak between samples can be missed. Trees and buildings are not included.
- Antenna gain is the same in every direction. A real V-dipole is weaker near the horizon, so the lowest passes will be worse than shown.
- This is a personal project, not an official ESSTI design.
- Rain and atmospheric losses are not modelled. They are small at VHF but matter above about 10 GHz.

## Author

Rehobot Bekele Buruso, PhD · [LinkedIn](https://www.linkedin.com/in/bekeleburuso327)

MIT licence
