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
and multiplied in float32. A sweep or Morris point that sets one of ten parameters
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
             + A_floor · U_fg · (T_sub_C − T_indoor_annual_mean_C)
             + H_pe · θ̂_e · cos(ω (d(h) − d_max) − 2π β/12)
U = 1 / (1/alfa_i + Rc + 1/alfa_o)          (windows, walls, roof)
```

`Rc_wall_m2K_W`, `Rc_roof_m2K_W` and `Rc_floor_m2K_W` (m²K/W) and `U_window_W_m2K` (W/m²K) come
from the energy class. `alfa_i` and `alfa_o` (W/m²K) are the inside and outside surface
coefficients. The roof area equals the ground floor area `floor_area_ground_m2` (m²).

The ground floor follows EN ISO 13370:2017 for a slab on ground (`ground_floor_coefficients` in
`cdm/thermodynamic.py`). It has a steady part and an annual periodic part:

| Quantity | Formula | ISO 13370:2017 |
| --- | --- | --- |
| Exposed perimeter `P` (m) | `perimeter_exposed_m`: the footprint's outline with no other pand, of any height, up to 0.15 m in front of it | 6.7.1 |
| Characteristic dimension `B'` (m) | `A_floor` / (0.5 · `P`) | 6.7.1 |
| Equivalent thickness `d_t` (m) | `w` + λ · (R_si + R_f + R_se), R_si = 0.17, R_se = 0.04 m²K/W, R_f = `Rc_floor_m2K_W` | 6.7.2, 6.4.3 |
| Floor U `U_fg` (W/m²K) | 2λ/(πB' + d_t) · ln(πB'/d_t + 1) if `d_t` < `B'`, else λ/(0.457·B' + d_t) | 7.1 |
| Steady part (W/K) | `H_g` = `A_floor` · `U_fg`, against θ̄_e − θ̄_i = `T_sub_C` − `T_indoor_annual_mean_C` | 5.2 formula 1, Annex C |
| Periodic penetration depth δ (m) | √(λ · 3.15·10⁷ s / (π · ρ·c)) | Annex H |
| External periodic coefficient `H_pe` (W/K) | 0.37 · P · λ · ln(δ/d_t + 1) | Annex H |
| Phase lag β (months) | 1.5 − 0.42 · ln(δ/(d_t + 1)) | Annex H (applied in Annex C) |

`U_fg` includes the ground's own resistance, so it is about half the floor U the model used before
(area-weighted 0.22 against 0.62 W/m²K for homes, 0.13 against 0.38 for offices). λ =
`ground_thermal_conductivity_W_mK` = 2.0 W/(m·K) and ρ·c = `ground_heat_capacity_J_m3K` = 2.0·10⁶
J/(m³·K) are the standard's values for unknown ground (6.4.1, also its sand or gravel; clay or silt
is 1.5 and 3.0·10⁶). `w` = `wall_thickness_m` = 0.3 m is an assumption for a Dutch cavity wall. The
formulas for `U_fg`, `H_pe` and β are those of the 2007 edition as Pernigotto et al. (2012,
equations 1–4, 8 and 9) give them; the 2017 edition's changes are mostly editorial (its foreword).

The periodic part follows the annual wave of the outdoor air: θ̂_e·cos(ω(d − d_max)), ω = 2π/365.25,
the annual harmonic of the measured KNMI air temperature, fitted by least squares
(`annual_temperature_wave` in `cdm/time_series.py`; 6.5.2). At Hoek van Holland, 2021–2025, θ̂_e is
7.0 K and the air is warmest on day 210. The floor's heat loss peaks β after the coldest day of the
air and its gain β after the warmest; β is 1.4 to 2.1 months across the stock (median 1.75). Two
hourly rows, θ̂_e·cos and θ̂_e·sin, with per-building coefficients `H_pe`·cos(2πβ/12) and
`H_pe`·sin(2πβ/12), carry that per-building lag in the matrix product. The scenario's warming moves
the annual mean, `T_sub_C`; its seasonal shifts would change θ̂_e by about 0.1 K and are left out.

`T_sub_C` is the standard's annual mean external temperature θ̄_e. Its SQ value, 11.8 °C, is the
2018–2022 mean of the KNMI De Bilt soil temperature at 1 m, within 0.2 K of the 2021–2025 mean air
at Hoek van Holland (12.0 °C); the other scenarios add the KNMI'14 annual-mean warming.
`T_indoor_annual_mean_C` = 20 °C is the standard's annual mean internal temperature θ̄_i: the
NTA 8800 heating setpoint of Dutch homes (7.9.4, table 7.11), taken for offices too. Summer rooms run
warmer, so the annual mean is higher and 20 °C slightly understates the floor loss.

Each term is the ground's annual exchange evaluated hour by hour, not an hourly balance of the floor:
the steady part is the yearly mean flow, and the periodic part its seasonal swing. The air terms
above use the cooling threshold `T_thresh_C` as the indoor temperature, which holds only in the
hours that need cooling; the floor term does not depend on it. The standard's internal periodic part
(H_pi · θ̂_i) is left out, because the model has no annual indoor temperature cycle.

The stock prep computes the exposed perimeter from the footprints, in the same pass as the facades
([envelope geometry](#envelope-geometry)): the median home has 49% of its outline exposed, the median
office 75%, and 14 modelled pands none (their `B'` is then infinite and `U_fg` and `H_pe` go to 0).
A pand on the municipal boundary keeps its walls to pands outside the city.

Two simplifications, both in the code as `shortcut:` comments. Every floor is a
slab on ground, while many Dutch homes stand over a ventilated crawl space (ISO 13370 7.2, a
suspended floor) that the stock does not record. A crawl space follows the outdoor air more closely,
so the slab model probably overstates the summer floor loss of those homes and understates their
cooling demand. The wall/floor junction term `P·Ψ_wf` of formula 1 is left out.

Against the constant ground of v1.1.0 and the old floor U, the slab model with the bounding-rectangle
perimeter and θ_i at the threshold raised SQ cooling demand 8.4% (homes 11.5%, offices 2.7%). The
exposed perimeter adds 1.2%, and θ̄_i = 20 °C another 2.5%: 892.1 GWh in all, +12.4%.

The Morris screening (`scripts/run_morris_sensitivity.py`) varies `T_sub_C` over 10–16 °C and λ over
1.5–3.5 W/(m·K), the range of the standard's soil classes, at ρ·c = 2.0·10⁶ J/(m³·K). ρ·c enters only
through δ, inside a logarithm, so the clay class's 3.0·10⁶ would lower `H_pe` by about 10% at that
end. On SQ cooling demand `T_sub_C` has μ* 1.2 kWh/m², below `uhi_scale` over 0.5–1.5 (2.2) and the
summer warming (2.1), and λ has 0.4: a more conductive ground takes more heat out.

### Envelope geometry

The facades come from the footprint's own outline (`exposed_facades` in `cdm/facades.py`, run in
the stock prep). Every edge of every ring is a wall: the outer rings, the courtyards and each part of
a multi-part footprint. An edge faces its outward normal and counts towards the nearest of the eight
directions N, NE, …, NW (a tie goes clockwise). Along the edge, the wall is exposed only above the tallest other pand up to
0.15 m in front of it:

```text
exposed height(x) = clip(top_b − max(ground_b, top_n(x)), 0, height_m)     top = ground + height_m
facade(d)         = Σ over edges facing d of ∫ exposed height(x) dx
A_window(d) = facade(d) · f_window        A_wall = Σ_d facade(d) · f_wall
```

`top_n(x)` is the top of the tallest neighbouring pand at that point of the edge, and the wall's full
height counts where no pand is there. A pand beside the wall, past the corner of a party wall, does
not cover it, so a terrace house keeps its whole front and back. A pand taller than its neighbour
keeps the wall above it; a pand against a taller one has no wall on that side. The stock stores the
eight facades as `facade_exposed_<direction>_m2`. The code samples points along each edge, just in
front of the wall (`cdm/facades.py` holds the spacing and the offset). A pand whose outline lies on
the wall from the inside, nested in ours or a duplicate record, does not cover it.

A party wall is adiabatic: it adds no wall or window area and no heat flow. The neighbour is
conditioned to the same threshold `T_thresh_C`, so no heat crosses the wall, as NTA 8800 and
EN ISO 52016-1 treat walls to adjacent conditioned buildings. Every pand in the height tiles with a
height counts as a neighbour, also the ones the model leaves out (sheds, shops, unlabelled homes). A pand on the
municipal boundary keeps its walls to pands outside the city as exposed. The roof stays the whole
footprint.

In the modelled stock, the exposed facade is 52% of the full outline times the height for the median
home (62% weighted by area) and 78% for the median office (89%). `f_window` and `f_wall` come from the
building type and apply to the exposed facade only.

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
| Weather | KNMI 330, 2018–2022 | KNMI 330, 2021–2025; `T_sub_C`, the annual mean that drives the ground floor, still comes from the 2018–2022 De Bilt soil series | `parameters.toml` |
| Grid | 0.427 kg CO₂-eq/kWh, the 2019 Dutch grid (van der Niet & Bruinsma, 2022) | 0.2622 kg CO₂-eq/kWh, the 2025 Dutch grid (Electricity Maps) | `parameters.toml`, SQ |
| Refrigerant, 2050 High | GWP 809 kg CO₂-eq/kg | GWP 150, the ceiling that Regulation (EU) 2024/573 still allows | `parameters.toml`, 2050_H |
| Building data | BAG, 3D BAG and EP-Online, 2023 | PDOK BAG and the EP-Online export at run time, PDOK 3D Basisvoorziening 2025 tiles | `scripts/gis/prepare_pdok_model_geodata.py` |
| Stock preparation (after v1.1.0) | One building per 3D roof part; a residence in two overlapping pands counted twice; every residence counted as a dwelling; heights at or below 0 kept | One building per BAG pand; overlaps counted once; mixed use split by floor area; only `woonfunctie` residences count as dwellings; non-positive heights take the LoD2.2 volume or drop out | [#127](https://github.com/simonvanlierde/msc-thesis-ie/pull/127) |
| Presence schedule clock (after v1.1.0) | Local-clock schedule applied to UT hours, 1 h late in winter and 2 h late in summer | Mapped to the Europe/Amsterdam hour | [#126](https://github.com/simonvanlierde/msc-thesis-ie/pull/126) |
| Solar gain (after v1.1.0) | Fixed direction fractions (De Bilt, 1964–1965) split horizontal radiation, so a south window got about 200 kWh/m² a year | Transposition onto vertical facades (Erbs, Perez 1990), times the SAP 2012 shading, frame and incidence factors; cooling demand rises sharply, most of all for homes | [#131](https://github.com/simonvanlierde/msc-thesis-ie/pull/131), [decision record](decisions/solar-facade-irradiance.md) |
| Heat-balance numerics (after v1.1.0) | Five flows summed hour by hour in float32 | One float32 matrix product for the annual metrics; per building within 2.9e-6 of a float64 run. The cooling-demand intermediate is GeoParquet. Not a model change | [#132](https://github.com/simonvanlierde/msc-thesis-ie/pull/132) |
| ADP intensity and SQ office density (after v1.1.0) | Table 53 gives 2.6e-5 kg Sb-eq/kg and 0.067 people/m², but the code ran 0.00026 (10 times) and 0.07 for SQ offices | The Table 53 values: every ADP result drops tenfold, and SQ office demand drops 1.3% on the test stocks | [#136](https://github.com/simonvanlierde/msc-thesis-ie/pull/136) |
| Unused inputs (after v1.1.0) | `ventilation_efficiency`, `pressure_drop_Pa`, KNMI soil-temperature download | Deleted; no change to results | [#133](https://github.com/simonvanlierde/msc-thesis-ie/pull/133) |
| Facades (after v1.1.0) | Walls and windows on the four sides of the footprint's minimum bounding rectangle, party walls included | Walls and windows on the footprint's own edges in eight directions, only where no other pand stands in front; party walls are adiabatic | `cdm/facades.py`, `scripts/gis/prepare_pdok_model_geodata.py` |
| Roof height datum (after v1.1.0) | Height = roof minus ground. Right for 3D BAG's roof in m NAP, but the PDOK 2025 tiles give the roof above the ground, so the ground came off twice | `rf_h_roof_70p` read as the height above the ground; the prep stops when the LoD2.2 volumes disagree | `scripts/gis/prepare_pdok_model_geodata.py` |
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
| + EN ISO 13370 ground floor (steady U with the ground, lagged annual part) | 24.99 | 860.1 | +8.4% | 1,145 | 74.6 | 24.1 | 4.6 |
| + exposed perimeter and annual mean indoor temperature for the floor | 24.99 | 892.1 | +3.7% | 1,159 | 76.2 | 24.6 | 4.6 |
| + party walls | 24.99 | 746.8 | −16.3% | 938 | 70.3 | 22.4 | 4.1 |
| + roof heights above ground | 24.99 | 744.0 | −0.4% | 988 | 70.4 | 22.6 | 4.3 |

Against v1.1.0, SQ cooling demand is 41% higher, electricity 18%, GHG 23%, and ADP 85% lower. The
city's coincident peak, the highest hour of summed demand, is 959 MW. The future scenarios'
demand rises by 38–48%. The new data alone (BAG and labels of December 2026) moved SQ demand by
0.6%. The clock fix moved the summed peak by 10% but the energy by 0.3%. The pand dissolve adds
3.6% floor area and lowers demand by 10.5%; a stock of roof parts gave every part its own
rectangle, so walls between parts of one pand counted as facade. The party walls take 24% off the
homes' demand and 0.1% off the offices'. With the roof heights read above the ground, homes gain 8%
volume; their demand barely moves (−0.2%), but their summed peak rises 6%.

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
  no street geometry per window, so a facade across a narrow street gets the same sun as one on a
  square. Windows sit on the exposed facade only, but every pand has one height, so steps between the
  roof parts of one pand add no wall. There are no blinds or screens.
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
