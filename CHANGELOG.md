# Changelog

Changes follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- The v1.1.0 software DOI, [10.5281/zenodo.24728676](https://doi.org/10.5281/zenodo.24728676), in `CITATION.cff`, `codemeta.json` and the README, and release steps in the [development guide](docs/development.md#releasing).
- `paper_numbers.json` reports `coverage_floor_area_share`: the modelled floor area (labelled, in-use pands) over the floor area of every home and office pand in the prepared stock. The `paper_numbers` rule now also reads the full stock GeoPackage.
- `paper_numbers.json` reports `coincident_peak_kW`, the city's highest hour of summed cooling demand averaged over the weather years. The `thermodynamic_model` rule writes the city's hourly demand to `results/intermediate/city_hourly_cooling_{scenario}_{subset}.csv` for it, and `cdm.hourly.coincident_peak_kW` now takes that series.
- `add_uhi_to_buildings` prints how many buildings got the fallback UHImax.
- `workflow/cities.smk` runs every municipality listed in `config/cities.yaml`, now Oegstgeest, Voorschoten and Lisse, and a Slurm profile (`profiles/slurm`, account and partition from `CITIES_SLURM_ACCOUNT` and `CITIES_SLURM_PARTITION`). CI checks the three-city plan with `snakemake --profile profiles/slurm --dry-run`. The `downloads` target runs only the network jobs, for compute nodes without internet access. See [the multi-city guide](docs/cities.md).
- `scripts/build_bag_fixture.py` rebuilds `tests/fixtures/bag_2000.gpkg` from the prepared stock by the recipe in its README. The fixture is now a sample of the one-row-per-pand stock: 2,000 rows, none dropped. A rebuild from the same source gives the same bytes.
- `scenarios.json` carries `meta.coverage_floor_area_share`, and the README states it; the drift check (`build_scenarios.py --check`) now also reads that sentence, the link-preview text in `dashboard/index.html` and the v1.1.0 comparison on the methods page.

### Changed

- The README, dashboard data, page copy and social card come from a full-stock rerun with every fix since v1.1.0: SQ cooling demand is 744 GWh a year (was 527), electricity 70 GWh (was 59), GHG 22.6 kt CO₂-eq (was 18.4) and ADP 4.3 kg Sb-eq (was 28.4). The [methods page](docs/methods.md#how-the-numbers-moved-since-v110) attributes the change to each fix; the facade solar gain adds 71%, the party walls take off 16%, the pand dissolve 10%.
- The pipeline drops the unused `fetch_knmi_soil_zip` target, its `knmi-soil` source and the backup soil-temperature CSV, and the unused `ventilation_efficiency` (`parameters.toml`) and `pressure_drop_Pa` (`parameters_building_type.csv`) inputs. The scenario overview figure script moved from `docs/` to `scripts/`: run it with `uv run python -m scripts.make_overview_figure`.
- `paper_numbers.json` renames `peak_power_kW` and `peak_power_capped_kW` to `sum_of_building_peaks_kW` and `sum_of_building_peaks_capped_kW`. They add each building's own peak, so they size equipment but overstate the city's peak.
- `paper_numbers.py` reads the percentile cap from `parameters.toml` (and stores it as `peak_cooling_percentile_cap`), so results built with another cap no longer fail with a `KeyError` on the `_98th_percentile_` columns.
- `add_uhi_to_buildings` raises a `ValueError` when the buildings' CRS differs from the UHI raster's, instead of sampling the wrong cells. RD New with NAP heights (EPSG:7415) counts as a match.
- The multi-city workflow replaces `workflow/two_cities.smk` and `config/cities/*.yaml`, and writes under `results/cities/` and `data/raw/cities/`. To reuse inputs fetched by the two-city prototype, move `data/raw/two-cities/` to `data/raw/cities/`.
- The heat balance runs as one float32 matrix product per chunk, which takes about 1.8 times less CPU. This is a numerical change, not a model change: per-building results move by at most 7e-6 relative and stock totals by at most 2e-8. See [performance](docs/reports/performance.md#heat-balance-as-one-matrix-product).
- The cooling-demand intermediate is now `results/intermediate/buildings_with_cooling_demand_{scenario}_{subset}.parquet` (GeoParquet), so the `thermodynamic_model` and `lca` rules run again once. The published results keep their format.
- The Morris screen and the lighting sweep share the prepared building parameters and time series across their points.
- The ground floor follows EN ISO 13370:2017 for a slab on ground: a floor U that includes the ground (characteristic dimension B' from the footprint and its exposed perimeter, equivalent thickness from the floor's Rc), a steady flow from the annual mean external (`T_sub_C`) to the annual mean indoor temperature (`T_indoor_annual_mean_C`, 20 °C, the NTA 8800 heating setpoint), and an annual periodic flow from the outdoor air's annual wave through the external periodic coefficient H_pe, lagging by 1.4-2.1 months. The stock prep adds `perimeter_exposed_m`: the footprint outline less the walls shared with other pands. New parameters `ground_thermal_conductivity_W_mK` (2.0), `ground_heat_capacity_J_m3K` (2.0e6), `wall_thickness_m` (0.3) and `T_indoor_annual_mean_C` (20). SQ cooling demand rises 12.4% on the old constant-ground floor (8.4% for the slab model, 1.2% for the exposed perimeter, 2.5% for the indoor mean). `calc_Q_transmission` now also takes the time series; every floor is treated as a slab on ground.
- The Morris screen also varies `T_sub_C` (10-16 °C) and the ground's thermal conductivity (1.5-3.5 W/(m·K)).
- Walls and windows sit on the exposed facade only: walls shared with another pand are adiabatic, and a pand taller than its neighbour keeps the wall above it. The stock prep builds the facades from each footprint edge, courtyards included, facing the nearest of the eight compass directions, instead of from the sides of the minimum bounding rectangle. The stock gains eight columns `facade_exposed_<direction>_m2` (N to NW), also in the open dataset, and loses `MBR_azimuth`, `MBR_width_m` and `MBR_length_m`. In the modelled stock the exposed facade is 65% of the rectangle's (homes 63%, offices 100%); the window and wall areas and the solar gain shrink with it. `perimeter_exposed_m` comes from the same pass and is 2.1% longer in sum: the old one also took 0.15 m off the front and back walls at each party-wall corner, subtracted overlapping neighbours twice, and counted a pand behind the wall (overlapping, inside the footprint) as a neighbour; a pand whose outline lies on the wall from the inside, nested or a duplicate BAG record, does not cover it either. `exposed_facades` lives in `cdm/facades.py`, and `SOLAR_DIRECTIONS` and `FACADE_EXPOSED_COLUMNS` move from `cdm.constants` to `cdm.directions`, so the stock prep imports no model code and a heat-balance edit does not rebuild the stock. A results GeoPackage from before this change has no facade columns, so rebuild the stock before running the model.

### Fixed

- The stock prep reads the PDOK 3D Basisvoorziening roof height `rf_h_roof_70p` as height above the ground, which it is, instead of subtracting the ground (`rf_h_ground`, m NAP) from it a second time. Every pand's height was off by minus its ground level: pands on the dunes came out too low and polder pands too tall. Pands under 2 m drop from 28,940 to 4,204 (homes from 1,639 to 24), and the stock's volume rises 6.5%. The tile's `rf_volume_lod22` matches footprint times height within 10% for 148,615 of 166,019 pands this way, against 57,397 before. The roof and ground columns no longer fall back to other names, since 3DBAG's roofs are in m NAP. The prep stops when the median of `rf_volume_lod22` over part area times roof height leaves 0.9-1.1, so a release that moves the roof heights to NAP cannot add the ground level unnoticed, and it names the pands that have no ground elevation.
- The stock prep keeps one EP-Online label per residence: the latest registered, then the latest recorded, then the best class, so the export's row order never decides. 9,954 residences in the 2026-12-01 export carry more than one label with a class. In The Hague the merge repeated 316 of them, 386 extra rows and 416,000 m² of residence floor area, mostly offices: SQ demand drops 1.7%. A registration or recording date that is not YYYYMMDD now stops the prep.
- The sensitivity analysis intensities (kWh/m2, W/m2, kg/m2) are now floor-area weighted, as in `paper_numbers.json`. They were unweighted means over buildings, which let small buildings dominate: 16.4 instead of 17.5 kWh/m2 on the 200-building synthetic test stock. Its totals now also scale by `stock_weight` on a sample. Both match `paper_numbers.json` for SQ only, since the future scenarios' CSVs also scale for stock growth.
- The occupancy, lighting and appliance schedule now follows the Dutch clock. It is wall-clock time, but it was applied to the KNMI hours (UT) as they were, so it ran 1 hour late in winter and 2 hours late in summer. The morning block of homes landed at 09:00-11:00 in summer, which put the residential summer peak at 10:00. The dashboard's hour-of-day profiles by season now also use the local hour.
- The abiotic resource depletion (ADP) intensity of cooling equipment is now 2.6e-5 kg Sb-eq/kg, as in thesis Tables 53 and 59. The model has used 2.6e-4 since its first commit, so every published ADP figure (`ADP_kgSbeq`, the thesis results in `data/output/` and the v1.1.0 release) is 10 times too high. GHG, mass and CSI do not change.
- The status quo office density is now 0.067 people/m² (15 m² per person), as in thesis Table 53 and the four future scenarios. It was 0.07, so status quo offices carried 4.5% more people than the scenarios they are compared with. Office cooling demand drops by about 1.3% on the test stocks.
- Solar gain through windows now uses the irradiance on a vertical facade in each of the eight directions, transposed from KNMI global radiation (Erbs decomposition, Perez sky model, ground albedo 0.2) on the KNMI clock. The gain follows SAP 2012: a shading factor of 0.9 for overshading by nearby buildings, a frame factor of 0.7 (the window share of the model is the whole opening) and 0.9 for non-normal incidence. The old direction fractions split horizontal radiation into shares that summed to 1, so a south window got 200 kWh/m² a year instead of about 990, and the fractions ran about an hour off the KNMI hours. Cooling demand rises sharply, most of all for homes. `multidirectional_solar_radiation_fractions.csv` and the `--solar-fractions` option are gone. See [the decision record](docs/decisions/solar-facade-irradiance.md).

## [1.1.0] - 2026-12-01

To reuse raw data from an older checkout, see the archive note under Changed. The EP-Online label rule no longer depends on `uv.lock`. On an existing checkout, run `uv run snakemake --cleanup-metadata data/raw/ep_online/current/energy_labels.csv` once after the upgrade; otherwise Snakemake deletes the export, downloads it again and re-runs the model.

Known issues, to be fixed in the next release: residences inside two overlapping building footprints count in both (about 0.6% of floor area), and 857 buildings with a roof below their ground level still add cooling demand (about 1.2% of status quo demand).

### Added

- Contributor guidance, issue forms and security reporting instructions.
- A task runner and a cold-install check for the documented development setup.
- Dependency licence checks and OpenSSF Scorecard reporting.
- A dashboard accessibility statement and Content Security Policy.
- A 2,000-building regression fixture with real geometry and independent synthetic energy labels.
- An unpublished open-input dataset builder with schemas, attribution and checksums.
- A Python 3.15 runtime, a two-city (Oegstgeest, Voorschoten) pipeline prototype and a sensitivity and packaging profiling script.
- Dashboard data tables for neighbourhoods and hourly heatwave values.
- Neighbourhood search box on the dashboard map to jump to, highlight, and read any neighbourhood's value.
- The pipeline records checksums for the RIVM and Habib heat-island archives, the KNMI soil-temperature archive and the 3D height tiles. See the [pipeline input table](docs/pipeline.md#stages).
- A Morris screening target, `snakemake sensitivity_morris`, for four jointly varied inputs, written to `results/sensitivity_morris.csv`. The new `sa_morris_trajectories`, `sa_morris_seed` and `sa_step_workers` settings and the `--step-workers` and `--workers` flags control it. See the [workload notes](docs/reports/sensitivity-workload.md#morris-screening).
- A privacy section on the dashboard's accessibility page: no cookies or analytics, and map tiles come from CARTO.
- The dashboard footer and social card name the author.
- A `.zenodo.json`, so the Zenodo software record links the thesis and the 2023 dataset.

### Changed

- The pipeline checks the RIVM and Habib archives against their pinned checksums before using them.
- The archives now live at `data/raw/rivm-uhi.zip` and `data/raw/habib-uhi`, and the config keys `rivm_uhi.*` and `habib_uhi.{files_api,archive_file_name,doi,license,source_url}` are gone. To reuse archives from an older checkout without downloading 6.45 GB again, run `uv run sourceledger record habib-uhi data/raw/habib_uhi/UHI_NL.zip` and `uv run sourceledger record rivm-uhi <the zip in data/raw/rivm_uhi/>`; both check the sha256 pin. Then delete the old copies, but keep the extracted `UHImax_*.tif` files.
- The urban heat island correction cut status quo cooling demand from 1,118 to 527 GWh; the committed `data/output/` files still hold the 2023 results.
- Updated dashboard copy, social card, and READMEs to match the current model outputs (12-fold 2050 emissions spread, 64,393 buildings, Habib et al. 2025 urban heat island figures) and clarify data provenance, scenario trade-offs, and smoke-run requirements.
- The sensitivity workflow runs building chunks in parallel and reuses cooling demand across sweeps that only change impact factors. See the [workload notes](docs/reports/sensitivity-workload.md).
- The percentile-cap sweep shares one hourly heat balance across its caps, and the threshold, UHI and summer-temperature sweeps share solar and internal heat gains across their points.
- The office people-density sweep recomputes only the 638 offices at each point, which makes it 15 to 20 times faster on the full stock.
- The lighting sweep reuses transmission, infiltration, ventilation and solar heat across its points, which roughly halves its run time.
- The dashboard loads its map and charts only as you scroll to them, and opens no connection to CARTO before that.
- The pipeline container runs as a non-root user and excludes `.env` files from the build context.
- Shorter dashboard scenario and results copy, and documented shareable scenario links.
- `--scenario` on the pipeline scripts rejects unknown values.
- The pipeline stops with a clear error on blank weather hours, unreadable weather dates, a non-330 station when it falls back to the committed weather backup, missing building azimuth, height or construction year, or an empty building set.
- The README overview panel says its demand is capped at the 98th-percentile peak, and the dashboard marks hourly electricity as approximate for the same reason.

### Fixed

- A rerun no longer deletes and re-downloads the RIVM and Habib archives: the fetch rules keep their output, and sourceledger revalidates it.
- Threshold `uniform_filter` valid-pixel fractions in `add_uhi_to_buildings.py` so zero-valid-pixel windows fall back cleanly instead of dividing float64 residuals, and cap `parameters_building_type.csv` cooling-technology shares at 1.00.
- Keep the pinned paper-numbers test offline even when upstream raw caches are stale.
- Keep temporal data available when `ResizeObserver` is unavailable.
- Reject profiler output paths inside the dataset packaging directory before writing files.
- Notebooks now track their input CSVs and write under the configured results root.
- Dashboard maps retry after a data failure and ignore obsolete style responses; narrow screens no longer overflow.
- Pipeline runs now become stale after script, helper or locked dependency changes.
- Thermodynamic edits no longer rebuild unrelated building geodata.
- The percentile-cap sweep runs whole percentiles from 80 to 99. It used to run fractional caps the model truncated, so one point repeated the first and the reference ran at 97.
- Cooling-mix elasticities no longer average in the undefined first step of the sweep as zero, which biased them toward zero.
- `paper_numbers`, `paper_figures` and `scenario_overview_figure` read the configured `building_subset` instead of always the full stock. A sample run writes `paper_numbers_sample.*` and `figures_sample/`, so it no longer overwrites the full-stock outputs.
- A sample-based run reports the same building count as the full stock under growth scenarios.
- A newer `uv.lock` no longer re-plans the EP-Online label download and the whole model after it.
- Interrupted EP-Online and height-tile downloads leave no partial files, and `snakemake dashboard_data` no longer deletes the committed dashboard data when a build script fails.
- Dashboard: a view that fails to load shows a reload button instead of a blank page, slow data loads time out with a retry, and links to a section such as `#payoff` scroll there.
- Dashboard: picking Today or 2030 shows a note in the 2050 path switches, one-finger swipes over the map scroll the page on phones, and the heatwave week label names both months.
- Dashboard accessibility: selections stay visible in Windows high-contrast mode, the header no longer covers short or zoomed windows, life-cycle stage values can be read with the keyboard, and data tables take keyboard focus only when they scroll.
- The scenario and map data no longer cite the archived 2023 dataset as their source.
- The UHI sampling, wind-speed and integration tests now run in CI.

[Unreleased]: https://github.com/simonvanlierde/msc-thesis-ie/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/simonvanlierde/msc-thesis-ie/releases/tag/v1.1.0
