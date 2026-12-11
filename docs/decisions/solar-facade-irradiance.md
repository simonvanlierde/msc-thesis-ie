# Transpose global radiation onto vertical facades

The solar gain through a window in direction *i* uses the irradiance on a vertical plane facing *i*
(thesis Equation 10, "the incoming direct and diffuse solar radiation flux in direction i"). The model
computes it each hour from the KNMI global horizontal irradiance (GHI) with the models below, and
multiplies it by one obstruction factor for overshading. The time series keeps the columns
`P_sol_N_W_m2` ... `P_sol_NW_W_m2`, in W/m² of window, that `cdm/thermodynamic.py` reads.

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
| Obstruction | `solar_shading_factor` = 0.7 on all directions and hours | See below |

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

`solar_shading_factor = 0.7`, the summer solar access factor for "more than average" overshading
(60-80% of the sky blocked by obstacles) in SAP 2012, version 9.92, Table 6d (Building Research
Establishment, 2013). SAP applies this factor to solar gains for cooling and summer temperatures.

| SAP 2012 overshading | Sky blocked | Summer factor |
| --- | --- | --- |
| Heavy | > 80% | 0.5 |
| More than average | 60-80% | 0.7 |
| Average or unknown | 20-60% | 0.9 |
| Very little | < 20% | 1.0 |

The model covers a dense city, so it takes "more than average" rather than SAP's default "average or
unknown". The category is a judgement, not a measurement of The Hague's street canyons. The uncertainty is the category: 0.5 to 0.9, so -29% to +29%
on the solar gain. One factor for all buildings ignores that upper floors and detached houses see more
sky than ground floors in narrow streets.

The Dutch method (NTA 8800, section 17.3) computes obstruction per window from the horizon angle and
needs the surrounding geometry, which the model does not have per window. It is a candidate for later
work with the 3D BAG.

## Not included

- No frame factor or the 0.9 correction for non-normal incidence of SAP's gain equation: the model's
  `g_window` per energy label and `f_window` stay as in the thesis.
- No movable shading (blinds, screens), as in the thesis (`g_shade` excluded).
- Station coordinates exist only for KNMI 330 (`cdm.time_series.KNMI_STATION_COORDINATES`); another
  station raises an error until its coordinates are added.
