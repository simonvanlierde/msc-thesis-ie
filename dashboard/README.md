# Cooling for Comfort: dashboard

This dashboard shows the current cooling-demand model results for The Hague: annual cooling demand,
electricity use, and life-cycle greenhouse-gas emissions across today's baseline (status quo, SQ),
2030, and three 2050 scenarios. A map colours the city's 112 neighbourhoods (CBS _buurten_),
time-series charts show monthly demand and hourly power during the week with the highest modelled
cooling demand, and stacked bars split life-cycle climate emissions by stage.

**[Open the live dashboard →](https://simonvanlierde.com/msc-thesis-ie/)**

[Share a link to a specific scenario](../docs/interface.md).

![Map of cooling intensity in The Hague's 112 neighbourhoods in the 2050 Medium scenario](docs/screenshot.png)

## Run it locally

```bash
cd dashboard
pnpm install --frozen-lockfile
pnpm dev          # http://localhost:5183
pnpm check        # typecheck + lint + coverage + build
pnpm test         # unit tests (data transforms)
pnpm test:e2e     # accessibility and layout tests (light + dark)
pnpm og           # rebuild the social card and favicons
```

Committed JSON and GeoJSON files in `public/data/` drive the site, so the dashboard builds and
deploys without the Python model outputs. `scripts/build_og.mjs` renders the social card, favicon,
and apple-touch icon using Playwright Chromium and skips cleanly if `public/data/` files are
missing.

## Where the data comes from

Three build scripts (`scripts/*.py`) turn the pipeline outputs under `results/` into web-ready JSON
and GeoJSON:

| Script                | Output                                           | Source                                            | Notes                                                                                                                                                                                                                                                   |
| --------------------- | ------------------------------------------------ | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_scenarios.py`  | `public/data/scenarios.json` (~47 kB)            | `results/CDM_results_*.csv`                       | Per-archetype cooling and LCA totals for all 5 scenarios. Self-checks The Hague's office shares (11% area, 54% demand, 79% GHG) and every figure the page states in its text; `--check` reruns them on the committed JSON.                              |
| `build_choropleth.py` | `public/data/cooling_by_buurt.geojson` (~127 kB) | `results/geodata/` GPKGs + CBS _buurten_          | 64,393 buildings aggregated to 112 neighbourhoods by centroid, simplified, and reprojected to WGS84. Matches SQ archetype totals to 0.00%.                                                                                                              |
| `build_temporal.py`   | `public/data/temporal.json` (~33 kB)             | `results/geodata/` GPKGs + weather/parameter CSVs | Runs the hourly heat-balance model on a stratified sample of buildings per scenario over 2021–2025 weather. Scales profiles by building use to citywide totals, including projected stock changes. Exports the seven days with the most cooling energy. |

To rebuild all three files from a current pipeline run in `results/`, run Snakemake from the
repository root (which also fetches neighbourhood boundaries from CBS, Statistics Netherlands):

```bash
uv run snakemake --cores 4 dashboard_data
```

Or run the scripts from `dashboard/`. `pnpm data` runs them through `uv`, so no virtualenv needs to be active:

```bash
cd dashboard
pnpm data         # runs the three build_*.py scripts against ../results/
```

`build_scenarios.py` uses only the Python standard library; the other two scripts skip cleanly when
`results/geodata/` is absent. Each script accepts `--help` for custom input and output paths. The
archived 2024 thesis outputs in `data/output/` and inputs on Zenodo
([10.5281/zenodo.8344580](https://doi.org/10.5281/zenodo.8344580)) are separate from the current
pipeline outputs.

### Caveats

- The page opens on **2050 Medium**, so the charts and map start on that scenario. **Today (SQ)**
  is selectable in the detail section's scenario switch.
- Only in **Today (SQ)** do the per-building map polygons and the archetype totals cover the exact
  same building stock. Future scenarios scale archetype totals for residential floor-area growth
  and old-office shrinkage, while the map applies future climate and comfort assumptions to today's
  building footprints. As a result, neighbourhood sums on the map differ from citywide scenario
  totals (+5% in 2030, +18% in 2050 Low, −4% in 2050 Medium, and −18% in 2050 High), and the map
  displays a note stating this for future scenarios.
- The temporal profiles rebuild each sampled building's minimum bounding rectangle (MBR) and run
  the same hourly physics on today's building shapes, then scale each curve per building use
  (residential and office) to match the citywide totals.

## Accessibility

- All controls work with a keyboard, with a skip link and visible focus indicators.
- Every chart and the map include an accessible label and an expandable **data table** with every
  neighbourhood and every hour of the selected week. Wide tables scroll with the keyboard when
  focused.
- Charts pair colour with direct labels and tables. Both light and dark themes are checked for
  contrast.
- `@axe-core/playwright` tests the production build in **both themes** (`pnpm test:e2e`) and fails
  on any WCAG 2.2 A/AA violation, also at 320×256 px and in forced-colours mode.

## Stack and deploy

Vite, React, and TypeScript, with [nivo](https://nivo.rocks) for charts,
[MapLibre GL](https://maplibre.org) for the map, and [Biome](https://biomejs.dev) for linting and
formatting. Fonts ([Newsreader](https://fonts.google.com/specimen/Newsreader) and
[Public Sans](https://public-sans.digital.gov)) are self-hosted. The map shows neighbourhood data on
a plain background and requests the [CARTO](https://carto.com) basemap as the map nears the viewport.
CARTO and OpenStreetMap credits appear when the basemap loads.

[`.github/workflows/dashboard.yml`](../.github/workflows/dashboard.yml) deploys `dist/` to GitHub
Pages on every push to `main` that touches `dashboard/`. Pull requests run the same build and
accessibility checks without deploying.
