# Cooling for Comfort, Warming the World

**Residential and office cooling and its environmental impacts in The Hague, the Netherlands.**

[![CI](https://github.com/simonvanlierde/msc-thesis-ie/actions/workflows/ci.yml/badge.svg)](https://github.com/simonvanlierde/msc-thesis-ie/actions/workflows/ci.yml)
[![Dashboard build](https://github.com/simonvanlierde/msc-thesis-ie/actions/workflows/dashboard.yml/badge.svg)](https://github.com/simonvanlierde/msc-thesis-ie/actions/workflows/dashboard.yml)
[![codecov](https://codecov.io/gh/simonvanlierde/msc-thesis-ie/branch/main/graph/badge.svg)](https://codecov.io/gh/simonvanlierde/msc-thesis-ie)
[![CodSpeed](https://img.shields.io/endpoint?url=https://codspeed.io/badge.json)](https://app.codspeed.io/simonvanlierde/msc-thesis-ie?utm_source=badge)
[![Dashboard](https://img.shields.io/badge/dashboard-live-brightgreen.svg)](https://simonvanlierde.com/msc-thesis-ie/)
[![Python 3.15+](https://img.shields.io/badge/python-3.15%2B-blue.svg)](https://www.python.org/)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/simonvanlierde/msc-thesis-ie)](https://github.com/simonvanlierde/msc-thesis-ie/releases/latest)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/simonvanlierde/msc-thesis-ie/badge)](https://scorecard.dev/viewer/?uri=github.com/simonvanlierde/msc-thesis-ie)
[![Software DOI](https://img.shields.io/badge/software-10.5281%2Fzenodo.24728675-blue.svg)](https://doi.org/10.5281/zenodo.24728675)
[![Data DOI](https://img.shields.io/badge/data-10.5281%2Fzenodo.8344580-blue.svg)](https://doi.org/10.5281/zenodo.8344580)
[![Thesis](https://img.shields.io/badge/thesis-TU%20Delft%20repository-blue.svg)](https://repository.tudelft.nl/record/uuid:32222863-536f-464a-b8c6-6c2283a7249a)

This is the model behind my MSc Industrial Ecology thesis (Leiden University & TU Delft). It
estimates how much cooling the buildings of The Hague need, and what that cooling costs in
electricity, greenhouse-gas emissions, and materials, today and across illustrative scenarios for
2030 and 2050.

**[Open the live dashboard →](https://simonvanlierde.com/msc-thesis-ie/)**

[![Dashboard](dashboard/docs/screenshot.png)](https://simonvanlierde.com/msc-thesis-ie/)

## Key findings

These numbers come from the current model run, and the dashboard shows the same dataset. The
current run uses 2025 building data, 2021–2025 weather with an air-temperature urban heat island
map (Habib et al., 2025), and the 2025 Dutch electricity grid (262 g CO₂-eq/kWh).
`scripts/paper_numbers.py` prints the same metrics from `results/`. The published 2024 thesis (and
the archived files in `data/output/`) used older 2018–2022 weather, an older grid, and a
surface-temperature heat-island method, so its numbers differ.

![Cooling demand and emissions across scenarios](docs/scenario_overview.png)

- The Hague needs **527 GWh** of cooling a year today. Offices make up **11%** of the floor area,
  but they account for **54%** of cooling demand and **79%** of cooling emissions.
- About **54%** of cooling demand goes unmet today because most homes (~85% in the model baseline)
  have no active cooling.
- Across the three 2050 scenarios, cooling demand shifts by **−7%** (Low, combining 26 °C adaptive
  comfort with 43% less old office floor area), **+24%** (Medium), and **+79%** (High). Emissions
  fall in 2050 Low (**−86%**) and Medium (**−73%**) as the grid cleans up, but rise **+76%** in
  2050 High. In all three 2050 scenarios, equipment material-depletion impacts reach 3.1 to 4.0
  times today's.

## How the model works

The model sorts ~64,000 buildings from the Dutch building register (BAG) into archetypes, runs an
hourly heat-balance model on each building with Royal Netherlands Meteorological Institute (KNMI)
weather and a 5 m urban heat island raster, and estimates life-cycle impacts on climate change,
abiotic resource depletion, and crustal scarcity for both operational electricity and cooling
equipment. The
[2024 thesis](https://repository.tudelft.nl/record/uuid:32222863-536f-464a-b8c6-6c2283a7249a)
documents the equations and assumptions in full.

## Quick start

To see a model result without an API key or the ~6 GB data download, run the status-quo scenario
on the committed 2,000-building sample of The Hague. It prints the cooling demand per building use.
It needs [uv](https://docs.astral.sh/uv/), [just](https://just.systems/) and a C compiler, because
one locked dependency builds from source on Python 3.15.

```bash
git clone https://github.com/simonvanlierde/msc-thesis-ie.git
cd msc-thesis-ie
uv sync --locked
just smoke
```

The sample uses real building geometry with made-up energy labels, so its totals are a check of
the model, not an estimate for the city.

The Snakemake pipeline fetches current inputs from PDOK (the Dutch public geodata service), KNMI,
4TU.ResearchData, and EP-Online (the Dutch building energy-label register). Running either the
Schiermonnikoog smoke profile or the full model requires a free `EP_ONLINE_API_KEY` in `.env` (see
[docs/pipeline.md](docs/pipeline.md)) and downloads about 6 GB once (~1.5 GB energy-label CSV and
~4.5 GB national heat-island archive, cached under `data/raw/`). The archived 2024 thesis dataset
on Zenodo ([10.5281/zenodo.8344580](https://doi.org/10.5281/zenodo.8344580)) does not match the
current pipeline inputs; an updated dataset release is not yet published.

```bash
uv run snakemake --configfile config/smoke.yaml --cores all  # pipeline smoke run on Schiermonnikoog -> results/smoke/
uv run snakemake --cores all                                 # full Hague scenarios + overview figure -> results/
uv run --with jupyterlab jupyter lab                         # open main.ipynb and gis.ipynb
```

A successful smoke run writes scenario CSVs and geodata under `results/smoke/` without touching
`results/` or `data/output/`.

- [docs/pipeline.md](docs/pipeline.md): pipeline rules, opt-in targets, Docker container, city and
  weather settings, and the EP-Online key setup.
- [docs/development.md](docs/development.md): repository layout, checks, benchmarks, and git hooks.
- [dashboard/README.md](dashboard/README.md): dashboard data builders, caveats, accessibility, and
  deploy.

## Development

To run the Python checks and test suite without installing Node, install
[uv](https://docs.astral.sh/uv/) and run from the repository root:

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ty check
uv run --locked --group dataset pytest
```

The test suite covers the heat-balance physics, UHI scaling, life-cycle calculations, and pinned
numerical checks. To run the model offline on the committed 2,000-building sample, install
[just](https://just.systems/) and run:

```sh
just smoke
```

To run the full repository suite including the dashboard and the Snakemake
dry run, also install Node.js 26 and the pnpm version listed in `dashboard/package.json`:

```sh
pnpm -C dashboard install --frozen-lockfile
just check
```

See [docs/development.md](docs/development.md) for hooks, benchmarks, and figure generation, and
[CONTRIBUTING.md](.github/CONTRIBUTING.md) for pull requests and bug reports.

## Citation

If you use this work, please cite the thesis and the dataset (see [`CITATION.cff`](CITATION.cff)).
To cite the code itself, use the software entry in `CITATION.cff` ("Cite this repository" on GitHub). Version 1.1.0 is [10.5281/zenodo.24728676](https://doi.org/10.5281/zenodo.24728676); [10.5281/zenodo.24728675](https://doi.org/10.5281/zenodo.24728675) always resolves to the latest version.

The thesis:

> van Lierde, S. (2024). *Cooling for Comfort, Warming the World: Residential and Office Cooling and
> its Environmental Implications in The Hague.* MSc thesis, Industrial Ecology, Leiden University &
> TU Delft.

Supervised by Prof. ir. Peter Luscuere and Dr. Benjamin Sprecher.

## License

This project is released under the [GNU General Public License v3.0](LICENSE).
