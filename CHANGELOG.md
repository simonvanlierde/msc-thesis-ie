# Changelog

Changes follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `workflow/cities.smk` runs every municipality listed in `config/cities.yaml`, now Oegstgeest, Voorschoten and Lisse, and a Slurm profile (`profiles/slurm`, account and partition from `CITIES_SLURM_ACCOUNT` and `CITIES_SLURM_PARTITION`). CI checks the three-city plan with `snakemake --profile profiles/slurm --dry-run`. The `downloads` target runs only the network jobs, for compute nodes without internet access. See [the multi-city guide](docs/cities.md).

### Changed

- The multi-city workflow replaces `workflow/two_cities.smk` and `config/cities/*.yaml`, and writes under `results/cities/` and `data/raw/cities/`. To reuse inputs fetched by the two-city prototype, move `data/raw/two-cities/` to `data/raw/cities/`.
- The pipeline container runs as a non-root user and excludes `.env` files from the build context.
- Shortened dashboard scenario and results copy, and documented shareable scenario links.

### Fixed

- The dashboard keeps a level-one heading available as the page scrolls and preserves captioned figure semantics.

## [1.1.0]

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

### Changed

- The pipeline checks the RIVM and Habib archives against their pinned checksums before using them.
- The archives now live at `data/raw/rivm-uhi.zip` and `data/raw/habib-uhi`, and the config keys `rivm_uhi.*` and `habib_uhi.{files_api,archive_file_name,doi,license,source_url}` are gone. To reuse archives from an older checkout without downloading 6.45 GB again, run `uv run sourceledger record habib-uhi data/raw/habib_uhi/UHI_NL.zip` and `uv run sourceledger record rivm-uhi <the zip in data/raw/rivm_uhi/>`; both check the sha256 pin. Then delete the old copies, but keep the extracted `UHImax_*.tif` files.
- The urban heat island correction cut status quo cooling demand from 1,118 to 527 GWh; the committed `data/output/` files still hold the 2023 results.
- Updated dashboard copy, social card, and READMEs to match the current model outputs (12-fold 2050 emissions spread, 64,393 buildings, Habib et al. 2025 urban heat island figures) and clarify data provenance, scenario trade-offs, and smoke-run requirements.
- The sensitivity workflow runs building chunks in parallel and reuses cooling demand across sweeps that only change impact factors. See the [workload notes](docs/sensitivity-workload.md).
- The dashboard loads its basemap as the map nears the viewport.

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

[Unreleased]: https://github.com/simonvanlierde/msc-thesis-ie/commits/HEAD
