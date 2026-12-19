# Architecture

The Python package `cdm` calculates hourly building heat balances and life-cycle impacts.
Snakemake connects acquisition, building-stock preparation, scenario calculations and exports.
The [pipeline guide](pipeline.md) describes its targets, settings and optional inputs.
Snakemake calls the model directly rather than through a dataflow framework; [the Hamilton pilot](decisions/hamilton-pilot.md) records why.

```mermaid
flowchart LR
    sources[PDOK buildings, EP-Online labels and Habib UHI] --> gis[GIS preparation]
    weather[KNMI weather] --> model
    parameters[Scenario parameters] --> model[cdm heat balance]
    gis --> model
    model --> impacts[Cooling and life-cycle impacts]
    impacts --> results[Scenario CSV and GeoPackage outputs]
    results --> exports[Dashboard export scripts]
    exports --> dashboard[Static React dashboard]
```

`config/` selects the city and weather period; `data/input/parameters/` holds scenario assumptions.
The full run writes to `results/`. `data/output/` holds the 2024 thesis results, which are not the current model output.
[methods.md](methods.md) gives the equations, inputs and changes since the thesis.
The dashboard reads JSON and GeoJSON exports from `dashboard/public/data/`; it runs no Python in the browser.
The notebooks provide interactive analysis using the same model package.
`cdm/model.py` chains the model steps once; the Snakemake stages, the sensitivity analyses, `main.ipynb` and the tests
all run the model through it.

Unit tests cover the model and dashboard transformations. CI also runs the Snakemake dry run and an integration test
that runs the model on a committed 2,000-building sample. The pipeline smoke configuration (`config/smoke.yaml`) runs every
stage together, but only by hand, because it needs the EP-Online key and the ~6 GB download.
CodSpeed benchmarks measure the model stages and GIS reads with synthetic inputs.
