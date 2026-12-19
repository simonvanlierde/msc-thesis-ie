# Methods and inputs

This page describes the model as the code on `main` runs it: the heat balance, the urban heat
island (UHI) term, the life-cycle impacts, every external input, and where the model now departs
from the [2024 thesis](https://repository.tudelft.nl/record/uuid:32222863-536f-464a-b8c6-6c2283a7249a).
You can follow it without the thesis. The thesis is still the place for the literature review and
the reasoning behind the archetypes.

The headline numbers in the README and on the dashboard come from the full-stock rerun of
December 2026, which includes every fix listed under
[Changes since the 2024 thesis](#changes-since-the-2024-thesis).
[How the numbers moved since v1.1.0](#how-the-numbers-moved-since-v110) gives each fix's share.

## Model chain

1. **Building stock.** BAG buildings (pands) with 2025 3D heights, joined to their BAG residences
   and EP-Online energy labels ([inputs](#inputs)). The model keeps in-use residential and office
   pands that have an energy label (`BUILDING_ROW_FILTER` in `cdm/readers.py`).
2. **Archetypes.** Each building gets one of eight building types (end use × high/low-rise ×
   old/new) and one of four energy classes ([archetypes](#archetypes)).
3. **Hourly series.** KNMI hourly temperature and radiation, scenario climate shifts, solar
   irradiance on facades in eight compass directions, presence schedules and the hourly UHI fraction
   (`cdm/time_series.py`, `cdm/uhi.py`).
4. **Heat balance.** Five heat flows per building and hour, summed and clipped at zero
   (`cdm/thermodynamic.py`).
5. **Demand metrics.** Annual cooling energy, the annual peak and the 98th-percentile cap.
6. **Impacts.** Electricity, greenhouse-gas emissions, equipment mass, abiotic depletion and
   crustal scarcity, weighted by each building type's cooling-equipment mix
   (`cdm/environmental.py`).
7. **Scenarios.** Stock growth scales the aggregated results per building type
   (`cdm/aggregation.py`).

## Heat balance

The model is a static, single-zone heat balance per building, after van Bueren et al. (2012) and
Itard (2015). It has no thermal mass: every hour stands alone. A flow is positive when heat enters
the building. Each flow is in W, so its value for one hour is also the energy in Wh. Index `b` is
the building, `h` the hour and `d` one of the eight compass directions N, NE, ..., NW.

The equations below follow the flow-by-flow functions (`calc_Q_*` in `cdm/thermodynamic.py`),
which the code still runs for hourly outputs. For the annual metrics, `_net_heat` computes the same
sum as one matrix product: per-building coefficients times an hourly basis, both built in float64
and multiplied in float32. A sweep or Morris point that sets one of eight parameters
(`_PROMOTING_PARAMETERS`) to a NumPy float64 gets a float64 product. Per building, the float32
result is within 2.9e-6 of a float64 run on the test stocks
([performance report](reports/performance.md)).

### Temperature difference

The outdoor-minus-threshold temperature drives transmission, infiltration and ventilation
(`calc_delta_T_air`):

```text
ΔT(b,h) = T_out(h) + ΔT_season(h) + UHI_max_C(b) · uhi_scale · UHI_fraction(h) − T_thresh_C
```

| Term | Unit | Source in the code |
| --- | --- | --- |
| `T_out` | °C | KNMI hourly air temperature (`T`, 0.1 °C) at station `weather_station` |
| `ΔT_season` | °C | `delta_T_winter_C`, `delta_T_spring_C`, `delta_T_summer_C`, `delta_T_autumn_C` by month (Dec–Feb, Mar–May, Jun–Aug, Sep–Nov) |
| `UHI_max_C` | °C | per building, from the Habib et al. (2025) raster ([UHI](#urban-heat-island)) |
| `uhi_scale` | – | per scenario; 1.0 in every scenario now |
| `UHI_fraction` | – | hourly share of the UHI ceiling, 0 to 1 ([UHI](#urban-heat-island)) |
| `T_thresh_C` | °C | the indoor temperature above which cooling switches on |

### Transmission

```text
Q_trans(b,h) = (U_window·A_window + U_wall·A_wall + U_roof·A_roof) · ΔT(b,h)
             + U_floor · A_floor · (T_ground(h) − T_thresh_C)
T_ground(h)  = T_sub_C + ground_temperature_amplitude_C · cos(2π (d(h) − ground_temperature_peak_day) / 365.25)
U = 1 / (1/alfa_i + Rc + 1/alfa_o)
```

`Rc_wall_m2K_W`, `Rc_roof_m2K_W` and `Rc_floor_m2K_W` (m²K/W) and `U_window_W_m2K` (W/m²K) come
from the energy class. `alfa_i` and `alfa_o` (W/m²K) are the inside and outside surface
coefficients. The roof area equals the ground floor area `floor_area_ground_m2` (m²). `d(h)` is the
day of the year of hour `h`, with the hour as a fraction of a day.

The ground under the floor follows the season. Its temperature is an annual mean plus one
sinusoid that lags the outdoor air: the periodic solution for heat conduction into the soil
(Kusuda and Achenbach, 1965), which EnergyPlus uses for undisturbed ground temperatures
(`Site:GroundTemperature:Undisturbed:KusudaAchenbach`). The annual mean is `T_sub_C`, from
11.8 °C in SQ to 13.1 °C in 2050 High; the other scenarios add the KNMI'14 annual-mean warming. The
SQ mean, the amplitude `ground_temperature_amplitude_C` = 5.1 K and the peak day
`ground_temperature_peak_day` = 232 (20 August) come from one least-squares annual sinusoid through
the 6-hourly KNMI De Bilt soil temperature at 1 m for 2018–2022 (mean 11.82 °C, amplitude 5.08 K,
peak day 232.8, residual 0.6 K; ordinary least squares on 1, cos and sin of 2πd/365.25, with
`d` the day of the year plus the hour over 24). The series came from the KNMI soil-temperature
download for station 260 (`bodemtemps_260.zip`); its last copy in the repository is
`git show 7f5fab6^:data/input/parameters/subsurface_temperature.csv`. The outdoor air at Hoek van Holland peaks on day 210 with an amplitude of 7.0 K, so at 1 m the
soil lags it by about three weeks and swings 27% less. The ground stays below every `T_thresh_C`
(at most 16.9 °C in SQ), so the floor always takes heat out of the building, but less in summer
than the constant mean did: SQ cooling demand rises 2.8% (homes 4.2%, offices 0.2%).

5.1 K is the amplitude of open-field soil, measured under grass, and the model applies it over the
whole floor area. The ground under a building swings less, so the +2.8% is an upper bound on the
effect of the season; 0 K, the old constant ground, is the lower bound.

EN ISO 13370 models the floor differently. It forces the floor with a sinusoid of the external
air temperature, not of the soil, through a periodic heat transfer coefficient that scales with the
floor's exposed perimeter, and it puts the ground's damping and lag in that coefficient and a phase
lag of about a month for a slab (EN ISO 13370:2007 as given by Pernigotto et al., 2012, equations
6–9). Its steady part also counts the ground's own thermal resistance in the floor U, which this
model leaves out. Both places in `cdm/thermodynamic.py` that hold
the floor term, `calc_Q_transmission` and `_net_heat` (one more row in the matrix product), leave
the seasonal term out when the amplitude is 0, so that case reproduces the constant-ground results
exactly.

The Morris screening (`scripts/run_morris_sensitivity.py`) varies both. On SQ cooling demand,
`T_sub_C` over 10–16 °C has μ* 2.2 kWh/m², level with `uhi_scale` over 0.5–1.5 (2.1) and about a
seventh of the shading factor (14.6). The amplitude over 0–5.1 K has μ* 0.9 kWh/m², under half of
`uhi_scale`'s.

### Envelope geometry

The facade area per direction is the building height `height_m` (m) times the side of its minimum
bounding rectangle that faces that direction. The rectangle's azimuth puts the building in one of
four orientation classes, N–S, NE–SW, E–W or NW–SE (`cdm/geometric.py`). Then:

```text
A_window(d) = facade(d) · f_window        A_wall = Σ_d facade(d) · f_wall
```

`f_window` and `f_wall` come from the building type.

### Infiltration and ventilation

```text
Q_inf(b,h)  = air_density · infiltration_ACH · volume_m3 / 3600 · air_heat_capacity · ΔT(b,h)
Q_vent(b,h) = air_density · ventilation_rate_pp_m3_h · population / 3600 · air_heat_capacity
              · presence_people(h) · ΔT(b,h)
```

`air_density` is in kg/m³, `air_heat_capacity` in J/(kg·K), `infiltration_ACH` in 1/h and
`ventilation_rate_pp_m3_h` in m³/h per person. The building population is
`number_of_residences · people_per_hh` for homes and `floor_area_total_m2 · people_density_office`
for offices. The model has no heat recovery.

### Solar gain

```text
Q_sol(b,h) = g_window · Σ_d A_window(d) · P_sol_d(h)
P_sol_d(h) = solar_incidence_factor · window_frame_factor · solar_shading_factor · S_d(h)
GHI(h)     = Q(h) · 10000 / 3600 · (1 + ΔP_season(h))
```

`Q` is the KNMI hourly global radiation on a horizontal plane in J/cm², so `GHI` is in W/m².
`ΔP_season` is `delta_P_solar_summer` in June to August and `delta_P_solar_RoY` otherwise.
`S_d` (W/m²) is the irradiance on a vertical facade facing `d`, which `cdm/solar.py` transposes from
`GHI` each hour. It places the sun at the centre of the hour (NOAA solar position), splits `GHI`
into beam and diffuse light with Erbs et al. (1982), and takes the sky diffuse light from the
Perez et al. (1990) model. Ground-reflected light uses `ground_albedo` = 0.2. The site is the
weather station; `KNMI_STATION_COORDINATES` in `cdm/time_series.py` has coordinates for station
330 only, and any other station raises an error. At station 330 in 2021–2025, an unshaded south
facade gets 991 kWh/m² a year.

The three factors come from SAP 2012 equation 6 (`0.9 · FF · Z`; Building Research
Establishment, version 9.92). `window_frame_factor` = 0.7 is the glazed share of the opening (SAP
Table 6c, wood and PVC-U frames); it applies because `f_window` is the whole window opening.
`solar_incidence_factor` = 0.9 corrects `g_window` for light that does not hit the glass at right
angles. `solar_shading_factor` = 0.9 is SAP's summer factor for "average or unknown" overshading by
nearby buildings (Table 6d). It applies to every direction and hour, and its range runs from 0.5
(heavy) to 1.0 (none). Both sensitivity analyses vary it over that range: the one-at-a-time sweep
in `scripts/run_sensitivity.py` and the Morris screening (`THERMAL_BOUNDS` in
`scripts/run_morris_sensitivity.py`). `g_window` (–) comes from the energy
class. The [decision record](decisions/solar-facade-irradiance.md) gives the sources, the check
against pvlib and PVGIS, and the choice of shading factor.

### Internal gains

```text
Q_int(b,h) = population · int_heat_gain_pp_W · presence_people(h)
           + floor_area_total_m2 · int_heat_gain_light_W_m2 · presence_lighting(h)
           + floor_area_total_m2 · int_heat_gain_appliances_W_m2 · presence_appliances(h)
```

The presence factors (–) are one day of 24 local-clock hours per end use
(`presence_load_factors.csv`). The model maps each KNMI hour, which is in UT, to its
Europe/Amsterdam hour, so the schedule follows summer time.

### Cooling demand

```text
Q_cool(b,h) = max(0, Q_trans + Q_inf + Q_vent + Q_sol + Q_int)
```

A negative net flow means the building needs no cooling in that hour. The model does not carry it
over to the next hour, and it does not model heating. Over the `N` years of the weather window,
with leap days dropped (8,760 hours a year):

| Output column | Definition | Unit |
| --- | --- | --- |
| `E_cooling_kWh` | `Σ_h Q_cool / 1000 / N` | kWh/yr |
| `P_cooling_peak_kW` | mean over years of the yearly maximum hour | kW |
| `P_cooling_peak_98th_percentile_kW` | mean over years of the yearly `peak_cooling_percentile_cap` percentile | kW |
| `E_cooling_capped_at_98th_percentile_kWh` | mean over years of `Σ_h min(Q_cool, that year's percentile)` | kWh/yr |

The 98th-percentile cap stands in for the size of the cooling equipment: a system sized to the
98th percentile leaves the hottest 2% of hours partly unmet. The impacts use the capped values.

## Urban heat island

`UHI_max_C` is the mean of the valid cells of the Habib et al. (2025) UHImax raster (5 m cells,
air temperature) in a square of ±`uhi_buffer_m` = 30 m around the building's representative point
(`scripts/gis/add_uhi_to_buildings.py`; `uhi_buffer_m` and `uhi_fallback_c` are set in
`config/sources.yaml`). The raster has values only on outdoor cells, so a point sample on the roof
would almost always miss. A building with no valid cell in its square gets `uhi_fallback_c` =
1.0 °C. The model fills any building still without a value with `uhi_fallback_C` = 1.0 °C from
`parameters.toml`.

`UHI_fraction` (`cdm/uhi.py`) turns the ceiling into an hourly value. Per calendar day, it computes
the weather term of the Theeuwes et al. (2017) diagnostic equation:

```text
kernel(day) = (S · DTR³ / U)^(1/4)
UHI_fraction(h) = clip(kernel(day) / p98(kernel), 0, 1) · (1 if Q(h) = 0 else uhi_day_fraction)
```

`S` is the day's mean radiation `Q` (J/cm² per hour), `DTR` the day's temperature range (°C) and
`U` the day's mean wind speed (m/s, at least 0.5). The kernel is normalised by its own
98th percentile over the weather window, so its units cancel. Night hours get the full share and
daylight hours (`Q` > 0) get `uhi_day_fraction` = 0.25, because the canopy UHI peaks at night. The
module docstring lists two departures from the paper: it groups by calendar day, not 08:00 to
08:00, and it screens no days for rain or fog.

## Archetypes

`determine_building_type` in `cdm/parameters.py` sets the type from three cutoffs:

| Type | End use | Height (`building_type_height_cutoff_m` = 17.5 m) | Built (`building_type_age_cutoff_yr` = 2003; old = in or before 2003) |
| --- | --- | --- | --- |
| 1, 2 | residential | high-rise (> 17.5 m) | new, old |
| 3, 4 | residential | low-rise | new, old |
| 5, 6 | office | high-rise | new, old |
| 7, 8 | office | low-rise | new, old |

The energy label sets the energy class: A–A+++++, B–C, D–E or F–G. Each scenario can move labels
to a better class in `parameters_energy_class.csv`, which stands in for renovation.

## Life-cycle impacts

For each cooling technology `i` (ASHP, GSHP, WSHP, chiller, split AC, mobile AC),
`calculate_environmental_parameters_for_cooling_technologies` derives per-kW factors. Each
building then takes the share-weighted sum over its building type's technology shares `MPR_i`
(`cooling_technology_share_*`). The shares sum to at most 1, and the rest of the stock has no
active cooling, so it adds no impact.

| Output | Equation | Unit |
| --- | --- | --- |
| `electricity_use_kWh` | `E_capped · Σ_i MPR_i / SEER_i` | kWh/yr |
| `GHG_emissions_electricity_kgCO2eq` | `E_capped · carbon_intensity_electric_grid_kgCO2eq_kWh · Σ_i MPR_i / SEER_i` | kg CO₂-eq/yr |
| `GHG_emissions_refrigerant_leaks_kgCO2eq` | `P98 · gwp_refrigerant_kgCO2eq_kg · Σ_i MPR_i · refrigerant_leakage_rate_relative_i · refrigerant_density_kg_kW_i` | kg CO₂-eq/yr |
| `GHG_emissions_production_phase_kgCO2eq` | `P98 · carbon_intensity_production_kgCO2eq_kg · Σ_i MPR_i · material_density_kg_kW_i / average_lifetime_yr_i` | kg CO₂-eq/yr |
| `GHG_emissions_EoL_phase_kgCO2eq` | as production, with `carbon_intensity_EoL_kgCO2eq_kg` | kg CO₂-eq/yr |
| `ADP_kgSbeq` | as production, with `adp_intensity_cooling_equipment_kgSbeq_kg` | kg Sb-eq/yr |
| `CSI_kgSieq` | as production, with `csi_intensity_cooling_equipment_kgSieq_kg` | kg Si-eq/yr |
| `mass_cooling_equipment_kg` | `P98 · Σ_i MPR_i · material_density_kg_kW_i` | kg |

`E_capped` is `E_cooling_capped_at_98th_percentile_kWh` and `P98` is
`P_cooling_peak_98th_percentile_kW`. The production, end-of-life, ADP and CSI intensities per kg
of equipment come from four ecoinvent ventilation-system processes, used as a proxy for cooling
equipment (thesis §3.2.3.2). The impact methods are ReCiPe Midpoint (H) for climate change
(Huijbregts et al., 2017), CML for abiotic depletion (van Oers et al., 2002; van Oers and Guinée,
2016) and the crustal scarcity indicator (Arvidsson et al., 2020).

The unmet share that the README reports is `1 − Σ E_cooling · total_MPR / Σ E_cooling`
(`scripts/paper_numbers.py`).

## Scenarios

`parameters.toml` holds the five scenarios (SQ, 2030, 2050 Low, Medium and High) and the source of
each global parameter. The scenarios are illustrative combinations of climate, comfort, grid,
refrigerant, equipment and stock assumptions, not forecasts. The climate shifts add a fixed
seasonal step to the same reference weather years. Stock growth scales the aggregated results of
new residential types (1, 3) by `1 + building_stock_growth_residential_new` and old office types
(6, 8) by `1 + building_stock_growth_office_old`.

### Parameter tables and their sources

The CSV tables cannot hold comments, so their sources are here. Global parameters carry their
source in `parameters.toml`. Full references are at the [end of this page](#references).

| File | Columns | Source |
| --- | --- | --- |
| `parameters_building_type.csv` | `f_window`, `f_wall` | Assumption: 15% glazing for homes, 25% for offices (thesis Table 54) |
| `parameters_building_type.csv` | `ventilation_rate_pp_m3_h`, `infiltration_ACH`, `int_heat_gain_appliances_W_m2` | van Bueren et al. (2012), thesis Tables 13 and 54 |
| `parameters_building_type.csv` | `cooling_technology_share_*`, SQ | Rovers et al. (2021) survey of Dutch homes; office shares scaled with CBS heat-pump statistics (CBS, 2022b, 2022c), thesis §3.2.3.1 |
| `parameters_energy_class.csv` | `Rc_*`, `U_window_W_m2K`, `g_window` | van Bueren et al. (2012), thesis Tables 11, 12, 14 and 15 |
| `parameters_energy_class.csv` | `energy_labels_included_*` per scenario | Assumption: label shifts as a proxy for renovation (thesis §3.3.2.5) |
| `parameters_cooling_technology.csv` | `SEER`, SQ | Dittmann et al. (2016), thesis Table 17 |
| `parameters_cooling_technology.csv` | `average_lifetime_yr`, `refrigerant_leakage_rate_relative`, SQ | Penman et al. (2000), thesis Table 20 |
| `parameters_cooling_technology.csv` | `material_density_kg_kW`, `refrigerant_density_kg_kW` | One proxy device per technology: mass and capacity in thesis Table 59, refrigerant charge in Table 21 |
| `presence_load_factors.csv` | all | Itard (2015) energy balance model, thesis Table 16 |

## Inputs

Every external input, its licence and how the pipeline gets it. The `id` column holds the
`sources.toml` id where one exists; `sourceledger` fetches those and checks them against their
SHA-256 pin. The [stage table](pipeline.md#stages) lists the output path of each rule.

| Input | `id` | Used for | Licence | Fetched by |
| --- | --- | --- | --- | --- |
| Habib et al. (2025) UHImax rasters, 4TU [10.4121/0159bc0e-3ab9-42b6-8b12-ad3b2294face.v1](https://doi.org/10.4121/0159bc0e-3ab9-42b6-8b12-ad3b2294face.v1) | `habib-uhi` | `UHI_max_C` per building | CC BY-SA 4.0 | `fetch_habib_archive` (~4.5 GB zip, pinned), then `fetch_uhi_habib` extracts the city |
| RIVM UHI raster, 2022 v2 (Atlas Natuurlijk Kapitaal) | `rivm-uhi` | `gis.ipynb` maps only; the model does not read it | CC BY 4.0 | `fetch_rivm_uhi_zip` (pinned), then `fetch_uhi_raster` clips it; opt-in |
| PDOK 3D Basisvoorziening height statistics, 2025 tiles | `pdok-3d-tiles-s-gravenhage`, `pdok-3d-tiles-oegstgeest`, `pdok-3d-tiles-voorschoten`, `pdok-3d-tiles-lisse`, `pdok-3d-tiles-schiermonnikoog` | Footprints, heights and volumes, one row per BAG pand | CC BY 4.0 (Kadaster) | `discover_pdok_3d_height_tiles` lists the tiles in the city bbox; `download_pdok_3d_height_tiles` downloads them and logs each tile's sha256 with `sourceledger record` |
| BAG residences (`verblijfsobject`), PDOK BAG OGC API v2 | none | Use, residence count, floor area, construction year | Public Domain Mark 1.0 (Kadaster) | `fetch_bag_residences`, at run time, no pin |
| Municipal boundary (`gemeentegebied`), PDOK Bestuurlijke gebieden | none | City clip and bbox | Public Domain Mark 1.0 (Kadaster) | `fetch_city_boundary`, at run time, no pin |
| EP-Online energy labels, full public export (RVO) | none | Energy label per residence | No open licence; not redistributed | `provide_ep_online_energy_labels`, needs `EP_ONLINE_API_KEY` (~1.5 GB) |
| KNMI hourly weather (`T`, `Q`, `FH`), station 330 Hoek van Holland | none | Temperature, radiation, wind | CC BY 4.0 (KNMI open data) | `fetch_weather` (KNMI hourly API); falls back to the committed 2018–2022 file for station 330, but only for weather windows inside 2018–2022 |
| CBS postcode-4 areas with statistics, PDOK | none | `gis.ipynb` UHI-against-income analysis | CC BY 4.0 (CBS) | `fetch_cbs_postcode4` |
| CBS wijken en buurten 2025, PDOK | none | Dashboard neighbourhood map | CC BY 4.0 (CBS) | `fetch_cbs_buurten` |
| Model parameters and schedules | none | All parameters in [Parameter tables](#parameter-tables-and-their-sources) and `parameters.toml` | GPL-3.0-or-later (this repository) | Committed in `data/input/parameters/` |

The fetches log their checksums in `data/fetches.jsonl`. The BAG, boundary, CBS and weather fetches
have no pin, so a later run can get newer data than an earlier one.

## Changes since the 2024 thesis

| Area | 2024 thesis | Now | Where |
| --- | --- | --- | --- |
| UHI | One citywide uplift: 8.3 °C by day and 2.1 °C by night, from a surface-temperature source (Klok et al., 2012) | Per-building air-temperature UHImax (Habib et al., 2025), realised hourly by the Theeuwes et al. (2017) weather term; `uhi_scale` = 1.0 in every scenario | `cdm/uhi.py`, `scripts/gis/add_uhi_to_buildings.py`. The v1.1.0 changelog gives SQ demand as 1,118 GWh/yr before this change and 527 after |
| Weather | KNMI 330, 2018–2022 | KNMI 330, 2021–2025; the ground temperature (`T_sub_C` and its seasonal swing) still comes from the 2018–2022 De Bilt soil series | `parameters.toml` |
| Grid | 0.427 kg CO₂-eq/kWh, the 2019 Dutch grid (van der Niet & Bruinsma, 2022) | 0.2622 kg CO₂-eq/kWh, the 2025 Dutch grid (Electricity Maps) | `parameters.toml`, SQ |
| Refrigerant, 2050 High | GWP 809 kg CO₂-eq/kg | GWP 150, the ceiling that Regulation (EU) 2024/573 still allows | `parameters.toml`, 2050_H |
| Building data | BAG, 3D BAG and EP-Online, 2023 | PDOK BAG and the EP-Online export at run time, PDOK 3D Basisvoorziening 2025 tiles | `scripts/gis/prepare_pdok_model_geodata.py` |
| Stock preparation (after v1.1.0) | One building per 3D roof part; a residence in two overlapping pands counted twice; every residence counted as a dwelling; heights at or below 0 kept | One building per BAG pand; overlaps counted once; mixed use split by floor area; only `woonfunctie` residences count as dwellings; non-positive heights take the LoD2.2 volume or drop out | [#127](https://github.com/simonvanlierde/msc-thesis-ie/pull/127) |
| Presence schedule clock (after v1.1.0) | Local-clock schedule applied to UT hours, 1 h late in winter and 2 h late in summer | Mapped to the Europe/Amsterdam hour | [#126](https://github.com/simonvanlierde/msc-thesis-ie/pull/126) |
| Solar gain (after v1.1.0) | Fixed direction fractions (De Bilt, 1964–1965) split horizontal radiation, so a south window got about 200 kWh/m² a year | Transposition onto vertical facades (Erbs, Perez 1990), times the SAP 2012 shading, frame and incidence factors; cooling demand rises sharply, most of all for homes | [#131](https://github.com/simonvanlierde/msc-thesis-ie/pull/131), [decision record](decisions/solar-facade-irradiance.md) |
| Heat-balance numerics (after v1.1.0) | Five flows summed hour by hour in float32 | One float32 matrix product for the annual metrics; per building within 2.9e-6 of a float64 run. The cooling-demand intermediate is GeoParquet. Not a model change | [#132](https://github.com/simonvanlierde/msc-thesis-ie/pull/132) |
| ADP intensity and SQ office density (after v1.1.0) | Table 53 gives 2.6e-5 kg Sb-eq/kg and 0.067 people/m², but the code ran 0.00026 (10 times) and 0.07 for SQ offices | The Table 53 values: every ADP result drops tenfold, and SQ office demand drops 1.3% on the test stocks | [#136](https://github.com/simonvanlierde/msc-thesis-ie/pull/136) |
| Unused inputs (after v1.1.0) | `ventilation_efficiency`, `pressure_drop_Pa`, KNMI soil-temperature download | Deleted; no change to results | [#133](https://github.com/simonvanlierde/msc-thesis-ie/pull/133) |
| EP-Online labels per residence (after v1.1.0) | A residence with several labels in the export (for example at delivery and later) counted once per label: 386 extra rows and 416,000 m² of residence floor area in The Hague | One label: the latest registered, then the latest recorded, then the best class | `scripts/gis/prepare_pdok_model_geodata.py` |

The thesis results in `data/output/` and the 2024 thesis dataset on Zenodo
([10.5281/zenodo.8344580](https://doi.org/10.5281/zenodo.8344580)) predate every row of this
table.

### How the numbers moved since v1.1.0

The rerun ran the full The Hague stock once per merged change, in merge order, on fixed inputs: the
BAG and 3D tiles fetched on 2026-12-11, the EP-Online export of 2026-12-01, KNMI 330 for 2021–2025
and the pinned UHI rasters. Each row adds one change to the row above. Status quo (SQ), whole city;
the peak is the sum of the buildings' own peaks.

| Step | Floor area (million m²) | Cooling demand (GWh) | Change | Sum of peaks (MW) | Electricity (GWh) | GHG (kt CO₂-eq) | ADP (kg Sb-eq) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1.1.0 as published | 24.27 | 527.2 | | | 59.5 | 18.4 | 28.4 |
| v1.1.0 code, new BAG and label data | 24.33 | 530.3 | +0.6% | 722 | 59.6 | 18.4 | 28.5 |
| + BLAS thread cap, partitioned cap (#124) | 24.33 | 530.3 | 0.0% | 722 | 59.6 | 18.4 | 28.5 |
| + presence schedule on the local clock (#126) | 24.33 | 531.8 | +0.3% | 794 | 59.6 | 18.4 | 28.6 |
| + one building per pand (#127) | 25.20 | 476.1 | −10.5% | 824 | 53.3 | 16.9 | 31.3 |
| + reporting fixes (#135) | 25.20 | 476.1 | 0.0% | 824 | 53.3 | 16.9 | 31.3 |
| + ADP intensity, SQ office density (#136) | 25.20 | 473.2 | −0.6% | 823 | 52.8 | 16.8 | 3.1 |
| + unused inputs removed (#133) | 25.20 | 473.2 | 0.0% | 823 | 52.8 | 16.8 | 3.1 |
| + float32 matrix heat balance (#132) | 25.20 | 473.2 | 0.0% (5e-9) | 823 | 52.8 | 16.8 | 3.1 |
| + solar gain on vertical facades (#131) | 25.20 | 807.1 | +70.6% | 1,106 | 72.5 | 23.3 | 4.4 |
| + one EP-Online label per residence | 24.99 | 793.6 | −1.7% | 1,103 | 70.8 | 22.9 | 4.4 |
| + seasonal ground temperature under the floor (open-field amplitude, an upper bound) | 24.99 | 815.7 | +2.8% | 1,122 | 71.9 | 23.2 | 4.5 |

Against v1.1.0, SQ cooling demand is 55% higher, electricity 21%, GHG 27%, and ADP 84% lower. The
city's coincident peak, the highest hour of summed demand, is 1,095 MW. The future scenarios'
demand rises by 57–65%. The new data alone (BAG and labels of December 2026) moved SQ demand by
0.6%. The clock fix moved the summed peak by 10% but the energy by 0.3%. The pand dissolve adds
3.6% floor area and lowers demand by 10.5%; a stock of roof parts gave every part its own
rectangle, so walls between parts of one pand counted as facade.

## Limitations

- **No validation.** No measured cooling demand for The Hague exists to compare with. The results
  show the model's assumptions at work; they are not measurements.
- **Stock coverage.** Only in-use residential and office pands with an energy label are modelled.
  Unlabelled buildings are left out and not scaled up, so the city totals undercount.
  `paper_numbers.json` gives the share they cover as `coverage_floor_area_share`: the modelled
  floor area over that of every home and office pand in the prepared stock.
- **Static balance.** No thermal mass, one zone per building, no humidity (latent) load and no
  heating. Hours with a heat surplus do not carry heat into the next hour.
- **Archetypes.** Eight building types and four energy classes set every envelope and use
  parameter. The label stands in for insulation and glazing.
- **Solar gain.** One shading factor stands in for the overshading of every window; the model has
  no street geometry per window. Windows sit on all four sides of the bounding rectangle, so
  terraced houses get windows, and solar gain, on their party walls. There are no blinds or screens.
- **UHI.** A building without raster cells within 30 m gets a fixed 1.0 °C, below the raster's
  Hague median of about 2.8 °C. `add_uhi_to_buildings` prints how many buildings got it, but the
  output does not mark which. `uhi_scale` is 1.0 in every scenario, so future UHI change is not
  modelled. The kernel uses calendar days, not the paper's 08:00 window.
- **Weather.** One coastal station (Hoek van Holland, 330) for the whole city, and five years.
  Voorschoten (215) is nearer the city centre (about 11 km against 16 km) and has complete
  temperature and radiation for 2021–2025; the model keeps 330 as the thesis did.
  Scenario climate is a seasonal step on those years, so heatwaves do not get longer or more
  frequent.
- **Peaks.** `P_cooling_peak_*` is each building's own peak, and `paper_numbers.json` adds them up
  as `sum_of_building_peaks_kW`. That sizes equipment. The city's simultaneous peak
  load is `coincident_peak_kW`: the highest hour of the summed demand, averaged over the years.
- **Cooling equipment.** The technology shares come from one survey of Dutch homes, scaled to
  offices. The equipment impacts use ventilation systems as a proxy.

## References

- Arvidsson, R., et al. (2020). A crustal scarcity indicator for long-term global elemental resource assessment in LCA. *Int. J. Life Cycle Assess.* [10.1007/s11367-020-01781-1](https://doi.org/10.1007/s11367-020-01781-1)
- Attema, J., et al. (2014). *KNMI'14: Climate change scenarios for the 21st century, a Netherlands perspective.* KNMI.
- Building Research Establishment. *SAP 2012: The Government's Standard Assessment Procedure for Energy Rating of Dwellings*, version 9.92.
- CBS (2022b). Cited in thesis §3.2.3.1 for heat pumps in utility buildings; source not traced.
- CBS (2022c). StatLine: Warmtepompen; aantallen, thermisch vermogen en energiestromen.
- Dittmann, F., Rivière, P., and Stabat, P. (2016). *Heat Roadmap Europe: Space cooling technology in Europe.* Centre for Energy efficient Systems.
- Electricity Maps (2026). *Electricity Grid Review 2025: The Netherlands.* <https://www.electricitymaps.com/grid-in-review-2025/the-netherlands>
- Erbs, D. G., Klein, S. A., and Duffie, J. A. (1982). Estimation of the diffuse radiation fraction for hourly, daily and monthly-average global radiation. *Solar Energy* 28(4):293–302.
- Habib, M., van Esch, M., van Ham, M., and Timmermans, W. (2025). *High-resolution datasets for heat vulnerability assessment in high-density urban areas of the Netherlands*, v1. 4TU.ResearchData. [10.4121/0159bc0e-3ab9-42b6-8b12-ad3b2294face.v1](https://doi.org/10.4121/0159bc0e-3ab9-42b6-8b12-ad3b2294face.v1)
- Hammingh, P., et al. (2021). *Klimaat- en Energieverkenning 2021.* PBL.
- Hodnebrog, Ø., et al. (2020). Updated global warming potentials and radiative efficiencies of halocarbons. *Rev. Geophys.* [10.1029/2019RG000691](https://doi.org/10.1029/2019RG000691)
- Huijbregts, M. A. J., et al. (2017). ReCiPe2016: a harmonised life cycle impact assessment method at midpoint and endpoint level. *Int. J. Life Cycle Assess.* [10.1007/s11367-016-1246-y](https://doi.org/10.1007/s11367-016-1246-y)
- Itard, L. (2015). *Energy balance model.* Unpublished Excel model.
- KNMI. Soil temperatures, De Bilt (260), 5–100 cm, 6-hourly. `bodemtemps_260.zip`, KNMI climatology downloads.
- Klok, E. J., Schaminée, S., Duyzer, J., and Steeneveld, G. J. (2012). *De stedelijke hitte-eilanden van Nederland in kaart gebracht met satellietbeelden.* TNO.
- Kusuda, T., and Achenbach, P. R. (1965). Earth temperatures and thermal diffusivity at selected stations in the United States. *ASHRAE Transactions* 71(1), 61–74.
- Manders, T., and Kool, C. (2015). *Nederland in 2030 en 2050: twee referentiescenario's.* PBL.
- den Ouden, B., et al. (2020). *Klimaatneutrale energiescenario's 2050.* Berenschot.
- Pernigotto, G., Pernigotto, G., Baratieri, M., and Gasparella, A. (2012). 3D unsteady state analysis of thermal performance of differently insulated floors in contact with the ground. *BauSIM 2012*, Berlin, 431–438. ([PDF](https://publications.ibpsa.org/proceedings/bausim/2012/papers/bausim2012_177.pdf))
- Penman, J., et al. (2000). *Good practice guidance and uncertainty management in national greenhouse gas inventories.* IPCC.
- Perez, R., Ineichen, P., Seals, R., Michalsky, J., and Stewart, R. (1990). Modeling daylight availability and irradiance components from direct and global irradiance. *Solar Energy* 44(5):271–289.
- Rovers, V., et al. (2021). *Energievraag van ruimtekoeling in woningen.* TNO.
- te Riele, S., et al. (2019). *Regionale bevolkings- en huishoudensprognose 2019–2050.* CBS and PBL.
- The Engineering Toolbox (2004). Air: density, specific weight and thermal expansion coefficient; Air: specific heat at constant pressure.
- The Hague Municipality (2023). *Maandmonitor bevolking Den Haag.*
- Theeuwes, N. E., Steeneveld, G.-J., Ronda, R. J., and Holtslag, A. A. M. (2017). A diagnostic equation for the daily maximum urban heat island effect for cities in northwestern Europe. *Int. J. Climatol.* 37:443–454. [10.1002/joc.4717](https://doi.org/10.1002/joc.4717)
- van Bueren, E., van Bohemen, H., Itard, L., and Visscher, H. (eds.) (2012). *Sustainable Urban Environments.* Springer. [10.1007/978-94-007-1294-2](https://doi.org/10.1007/978-94-007-1294-2)
- van der Niet, S., and Bruinsma, M. (2022). *Ketenemissies elektriciteit.* CE Delft.
- van Oers, L., Koning, A., Guinée, J. B., and Huppes, G. (2002). *Abiotic resource depletion in LCA.* Rijkswaterstaat.
- van Oers, L., and Guinée, J. (2016). The abiotic depletion potential: background, updates, and future. *Resources* 5(1):16. [10.3390/resources5010016](https://doi.org/10.3390/resources5010016)
