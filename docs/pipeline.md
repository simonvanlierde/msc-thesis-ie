# Reproducible pipeline

The analysis in the notebooks is also a [Snakemake](https://snakemake.readthedocs.io/) workflow. It calls the same model code in `cdm/` and does not reimplement the science.

![Snakemake workflow DAG](pipeline_dag.svg)

```bash
uv sync --locked                                         # once
uv run snakemake --cores all                               # scenario results + overview figure
uv run snakemake --configfile config/smoke.yaml --cores all  # Schiermonnikoog end-to-end run -> results/smoke/; needs the key and the ~6 GB first download
```

Or run it in a container, so nothing depends on your own setup:

```bash
docker build -t cooling-demand .
docker run --rm -e EP_ONLINE_API_KEY -v "$PWD:/work" cooling-demand snakemake --cores all
```

The container runs as UID and GID 1000. The mounted checkout and any existing pipeline outputs
must be writable by that user. If your non-root host account uses different IDs, add
`--user "$(id -u):$(id -g)" -e USER=cooling -e HOME=/tmp` before the image name.

Scenario outputs, figures and logs go under `results/`. Change `results_dir` in
`config/sources.yaml` to use another directory. The [stage table](#stages) lists the
paths for source files and other inputs. The committed `data/output/` files are the
2024 thesis results, from before the urban heat island correction. Pipeline runs leave them
in place and produce different results.

Git ignores `results/` and the fetched inputs in `data/raw/`. Each rule writes a log under
`results/logs/`, and the model stages record their run time under `results/benchmarks/`.

## Opt-in targets

These targets are heavy, so I kept them out of the default `all` target:

```bash
# Journal-paper figures (F1, F2, F5) and the manuscript numbers (results/paper_numbers.json).
# With building_subset: sample these go to results/figures_sample/ and results/paper_numbers_sample.*.
uv run snakemake --cores all paper

# One-at-a-time sensitivity analysis of the SQ scenario (21 steps per parameter; the cap sweep runs 20 whole percentiles).
uv run snakemake --cores 4 sensitivity

# Morris screening of seven inputs varied together (results/sensitivity_morris.csv).
uv run snakemake --cores 4 sensitivity_morris

# Rebuild the dashboard data in dashboard/public/data from the scenario results.
uv run snakemake --cores all dashboard_data

# Cooling-technology-mix sensitivity. Compute cooling demand once, then evaluate impacts
# at 20 mix shares for each of the 30 ordered technology pairs.
uv run snakemake --cores all cooling_mix

# Clip the RIVM urban-heat-island raster to the city (downloads a ~1.95 GB national ZIP once).
uv run snakemake --cores all data/input/geodata/UHI_effect_TheHague.tif

# Execute the analysis notebooks headless and keep the executed copies. The GIS notebook needs
# the UHI raster above. The main notebook runs on the representative building sample.
uv run snakemake --cores all notebooks
```

The notebook targets pass `results_dir` to both notebooks and the declared weather CSV to `main.ipynb`.
Interactive notebook runs use `results/` unless you set the `RESULTS_DIR` environment variable.
`main.ipynb` keeps the thesis's May–July 2022 illustrations, so its weather window must include those dates.
It rejects other windows before modelling; use the scripted model stages for profiles such as the 2020 smoke run.

Set `sa_steps=N` in the Snakemake config for a coarser one-at-a-time sweep. The
[workload notes](reports/sensitivity-workload.md) describe the worker budget and Morris bounds.

## City and weather window

Both are declared in `config/sources.yaml`:

```yaml
city:
  name: "'s-Gravenhage" # official municipality name (fetched from PDOK)
  weather_station: 330 # nearest KNMI station
weather:
  start_year: 2021
  end_year: 2025
```

The pipeline fetches the municipal boundary and clips the buildings to it. A different city also
needs its own Habib archive member, raster output, raw-input root and results root. Changing only
the municipality name would reuse The Hague's UHI raster and overwrite its results.

The [multi-city workflow](cities.md) runs a list of municipalities (now Oegstgeest, Voorschoten
and Lisse) with separate products and city rasters, locally or through a Slurm profile for
Snellius. Its predictions need validation before use outside The Hague.

## EP-Online energy labels

`provide_ep_online_energy_labels` downloads the full public export of energy labels through the
EP-Online v5 API. Request a key at <https://www.ep-online.nl/PublicData>. Then copy the example
file and put the key in `.env` at the repo root:

```bash
cp .env.example .env    # then set EP_ONLINE_API_KEY=your-key-here
```

The rule extracts the CSV to `data/raw/ep_online/current/energy_labels.csv` (~1.5 GB
uncompressed), and skips the download when a valid file is already there. It reads the key from
the environment or from `.env`. Keep the key out of Git. The checkout bind mount makes `.env`
available at runtime, and `.dockerignore` keeps it out of the image.

The default Hague run creates this layout under `data/raw/`. The rules fetch missing inputs.

```text
data/raw/
├── ep_online/current/energy_labels.csv
├── habib-uhi
├── pdok_bag/verblijfsobject_s-gravenhage.gpkg
├── pdok_boundary/
│   ├── s-gravenhage_bbox.txt
│   └── s-gravenhage_boundary.geojson
└── pdok_3d_basisvoorziening/s-gravenhage/2025/
    ├── height_tiles/
    ├── height_tiles_manifest.json
    └── height_tiles_local_manifest.json
```

## Stages

| Rule | Existing analysis step | Main inputs | Main outputs |
| --- | --- | --- | --- |
| `fetch_city_boundary` | Municipal extent by name | PDOK Bestuurlijke gebieden OGC API `gemeentegebied` | city boundary GeoJSON + CRS84 bbox |
| `fetch_bag_residences` | Official BAG residence/use acquisition | PDOK BAG OGC API `verblijfsobject`, city bbox | `data/raw/pdok_bag/verblijfsobject_{city}.gpkg` |
| `fetch_cbs_postcode4` | Postcode areas for the UHI-vs-income analysis | PDOK CBS postcode-4 OGC API, city bbox | `data/raw/cbs/postcode4_{city}.gpkg` |
| `fetch_cbs_buurten` | Neighbourhood boundaries for the dashboard map | PDOK CBS wijken en buurten OGC API, city bbox | `data/raw/cbs/buurten_{city}.gpkg` |
| `discover_pdok_3d_height_tiles` | Height-tile discovery | PDOK 3D Basisvoorziening OGC API `hoogtestatistieken_gebouwen`, city bbox | height-tile manifest |
| `download_pdok_3d_height_tiles` | Official height geodata acquisition, logged with `sourceledger record` | PDOK 3D Basisvoorziening tile download links | local GeoPackage ZIP tiles and a manifest with each tile's sha256 |
| `provide_ep_online_energy_labels` | Credentialed energy-label source boundary | EP-Online public export | `data/raw/ep_online/current/energy_labels.csv` |
| `fetch_weather` | KNMI weather-series retrieval | KNMI hourly API (station + year window), committed backup fallback | `results/weather/knmi_{station}_{start}_{end}.csv` |
| `prepare_bag_geodata` | Scripted replacement for the BAG/geodata joins in `gis.ipynb` | PDOK BAG residences, PDOK 3D height tiles, EP-Online labels, city boundary (clip) | `results/geodata/BAG_buildings_with_residence_data_nouhi_full.gpkg` |
| `fetch_habib_archive` | Download the Habib et al. national UHImax zip with `sourceledger fetch --only habib-uhi` (sha256-pinned, ~4.5 GB one-time) | 4TU record 10.4121/0159bc0e-3ab9-42b6-8b12-ad3b2294face | `data/raw/habib-uhi` |
| `fetch_uhi_habib` | Extract the Habib et al. UHImax raster for the city | the national zip | `data/input/geodata/UHImax_habib_TheHague_5m.tif` |
| `add_uhi_to_buildings` | Vectorized per-building neighbourhood-mean UHImax join | BAG geodata (no-UHI), Habib UHImax raster | `results/geodata/BAG_buildings_with_residence_data_full.gpkg` |
| `subsample_buildings` (sample runs) | Draw the stratified building sample when `building_subset: sample` | full BAG geodata | `results/geodata/BAG_buildings_with_residence_data_sample.gpkg` |
| `thermodynamic_model` | cooling-demand model from `main.ipynb` | processed BAG geodata, `parameters.toml` (per scenario), weather CSV, load-factor inputs | `results/intermediate/buildings_with_cooling_demand_{scenario}_full.parquet` (GeoParquet), `results/intermediate/city_hourly_cooling_{scenario}_full.csv` (city demand per hour, Wh) |
| `lca` | environmental-impact and aggregation steps from `main.ipynb` | cooling-demand geodata and scenario parameters | `results/CDM_results_{scenario}_full.csv` and CDM geodata |
| `scenario_overview_figure` | README headline figure script | scenario result CSVs | `results/figures/scenario_overview.png` |
| `cooling_mix_sensitivity` (opt-in) | cooling-technology-mix sensitivity cells in `main.ipynb`, extracted to `scripts/run_cooling_mix_sensitivity.py` | processed BAG geodata, SQ parameters, weather CSV | `results/cooling_mix_elasticities_table.csv` |
| `fetch_rivm_uhi_zip` (opt-in) | Download the RIVM national UHI zip with `sourceledger fetch --only rivm-uhi` (sha256-pinned, ~1.95 GB) | RIVM / Atlas Natuurlijk Kapitaal | `data/raw/rivm-uhi.zip` |
| `fetch_uhi_raster` (opt-in) | Clip the RIVM urban-heat-island raster to the city | the national UHI ZIP, city bbox | `data/input/geodata/UHI_effect_TheHague.tif` (clipped) |
| `run_main_notebook` / `run_gis_notebook` (opt-in) | execute the analysis notebooks headless; keep the executed copy | pipeline outputs the notebook reads, `cdm/`, the notebook | `results/notebooks/{main,gis}.executed.ipynb` |

Changing a source's URL or SHA-256 pin schedules that fetch again. `data/fetches.jsonl` is the
committed provenance record. Run one pipeline per checkout. sourceledger locks `data/raw/`
during a fetch, so a second fetch exits with "another fetch is already running".

`sources.toml` lists the file-shaped downloads, their reuse terms and sha256 pins; `data/fetches.jsonl`
logs every fetch. A file that differs from its pin stops the rule (`sourceledger fetch` exits 3), so a
changed upstream file never reaches the model unnoticed. After an intended upstream revision, fetch
without the pin, review the new checksum in the log, and update `sha256` in `sources.toml`. The PDOK
OGC paging (including the 3D height tiles, whose list depends on the city) and the KNMI hourly POST
stay on their scripts, because `sourceledger` fetches one fixed URL per source.
`uv run sourceledger status` reads and checks the manifest without downloading data.

PDOK data is licensed under Public Domain Mark 1.0 (BAG, boundaries) and CC BY 4.0 (3D
Basisvoorziening, CBS postcode-4 areas and wijken en buurten). I checked the column names of the PDOK 3D height data against a 2025
`hoogtestatistieken_gebouwen` tile (`identificatie`, `status`, `oorspronkelijkbouwjaar`,
`rf_h_ground`, `rf_h_roof_70p`). The ground is in m NAP, the roof percentiles are heights above that
ground. If a later release changes these columns,
`scripts/gis/prepare_pdok_model_geodata.py` stops with an error that lists the columns it found. It
does not guess.

The tile download rule runs `sourceledger record pdok-3d-tiles-<city>` after writing the local
manifest with each tile's URL, size and sha256. Add an implemented source to `sources.toml`
before running the rule for a new city.
