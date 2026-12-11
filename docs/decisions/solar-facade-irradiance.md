# Transpose global radiation onto vertical facades

The solar gain through a window in direction *i* uses the irradiance on a vertical plane facing *i*
(thesis Equation 10, "the incoming direct and diffuse solar radiation flux in direction i"). The model
computes it each hour from the KNMI global horizontal irradiance (GHI) with the models below. The gain
then follows SAP 2012 (version 9.92, section 6.1, equation 6):

    G = 0.9 × A_w × S × g × FF × Z

`A_w` is the whole window opening (`f_window + f_wall = 1` in `parameters_building_type.csv`), `S` the
facade irradiance, `g` the glazing's `g_window` per energy label, `FF` the frame factor and `Z` the
overshading factor. The time series carries `0.9 × FF × Z × S` as `P_sol_N_W_m2` ... `P_sol_NW_W_m2`,
in W per m² of window opening, and `cdm/thermodynamic.py` multiplies by `g_window` and the area, so each
factor applies once.

## What it replaces

Up to v1.1.0, `multidirectional_solar_radiation_fractions.csv` split GHI into eight shares that summed
to 1 per hour (thesis: directional radiation from an Excel model, De Bilt 1964-1965, "normalized to
calculate average fractions"). Each facade then got one eighth to one quarter of GHI, whatever its
exposure. At Hoek van Holland (KNMI 330, 2021-2025, GHI 1,177 kWh/m²/yr) a south window received
200 kWh/m²/yr, against 990 from the transposition below and 1,007 from PVGIS. The file was also on a
clock about an hour off the UT index of the KNMI data.

## Method (`cdm/solar.py`)

| Step | Model | Notes |
| --- | --- | --- |
| Time base | KNMI row labelled with the UT hour it starts at | Sun position at the centre of the hour (start + 30 min), since Q is the hour's total |
| Sun position | NOAA general solar position (Spencer 1971 series) | Within 0.6° of pvlib's SPA |
| Decomposition | Erbs, Klein and Duffie (1982), *Solar Energy* 28(4):293-302 | Clearness index against extraterrestrial radiation (Spencer 1971, 1366.1 W/m²); no beam above 87° zenith |
| Sky diffuse | Perez et al. (1990), *Solar Energy* 44(5):271-289, all-sites composite coefficients | Relative airmass after Kasten and Young (1989) |
| Ground reflected | Isotropic, ground albedo `ground_albedo` = 0.2 | Customary value for ground without snow |
| Obstruction | `solar_shading_factor` = 0.9 on all directions and hours | See below |
| Frame | `window_frame_factor` = 0.7 | SAP 2012 Table 6c, wood and PVC-U frames (metal 0.8) |
| Non-normal incidence | `solar_incidence_factor` = 0.9 | SAP 2012 equation 6: average transmittance over normal-incidence `g` |

The chain is the one pvlib runs with `erbs` and `get_total_irradiance(model="perez")`. pvlib is not a
dependency: its import needs `h5py`, which has no Python 3.15 wheel. The numpy code reproduces pvlib
0.16.1 to within 0.2% per direction on annual totals (KNMI 330, 2021-2025); single hours differ by up to
220 W/m² just below the 87° beam cut-off, where the two sun-position algorithms straddle it (RMSE
5 W/m²). `tests/test_time_series.py` pins the pvlib totals at 1%.

Unshaded annual irradiance, KNMI 330, 2021-2025, kWh/m²/yr:

| N | NE | E | SE | S | SW | W | NW |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 360 | 473 | 711 | 917 | 991 | 940 | 740 | 491 |

Cross-check: PVGIS `seriescalc` (lat 51.992, lon 4.122, slope 90°, aspect south, SARAH3 2019-2023)
gives 1,007 kWh/m²/yr on a vertical south plane.

## Obstruction factor

`solar_shading_factor = 0.9`, SAP 2012's summer solar access factor for "average or unknown"
overshading (20-60% of the sky blocked; Table 6d, p. 216). SAP applies the summer column to solar gains
for cooling and summer temperatures, and one factor to every orientation and to beam and diffuse alike.

| SAP 2012 overshading | Sky blocked | Summer factor |
| --- | --- | --- |
| Heavy | > 80% | 0.5 |
| More than average | 60-80% | 0.7 |
| Average or unknown | 20-60% | 0.9 |
| Very little | < 20% | 1.0 |

Why "average": a vertical window facing a long obstruction at elevation angle *a* has the share sin *a*
of its sky blocked. A street with height-to-width ratio 1 blocks about 71% at ground level and much less
on upper floors; a ratio of 0.5 blocks about 45%. Averaged over the storeys of The Hague's two- to
four-storey streets this lands near 40-60%, inside SAP's "average" band, and the model has no
street-level geometry to do better. It is SAP's default when overshading is unknown.

The uncertainty is the category: 0.5 (heavy) to 1.0 (unobstructed, for top floors and detached
houses). Both sensitivity analyses sweep `solar_shading_factor` over that range: the one-at-a-time
sweep in `scripts/run_sensitivity.py` and the Morris screening in `scripts/run_morris_sensitivity.py`.

The Dutch method (NTA 8800, section 17.3) computes obstruction per window from the horizon angle and
needs the surrounding geometry, which the model does not have per window. It is a candidate for later
work with the 3D BAG.

## Limitations

- The sun sits at the centre of each hour, as is usual with pvlib. Dawn and dusk hours whose centre
  falls before sunrise or after sunset then get only ground-reflected light. Against a 10-minute
  integration with GHI held constant over the hour, annual totals are 2-3% low on N, NE, E, W and NW,
  and 0.3% low on S.
- Windows sit on all four sides of each building's bounding rectangle (`cdm/geometric.py`), party walls
  of terraced houses included. The facade irradiance is now about five times what the old fractions
  gave (about three times after the shading, frame and incidence factors), so the error from windows on
  party walls grows by the same amount.

## Not included

- No movable shading (blinds, screens), as in the thesis (`g_shade` excluded).
- Station coordinates exist only for KNMI 330 (`cdm.time_series.KNMI_STATION_COORDINATES`); another
  station raises an error until its coordinates are added.
