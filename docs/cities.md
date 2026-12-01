# Run the model for several municipalities

`workflow/cities.smk` runs every municipality listed in `config/cities.yaml` through the existing
acquisition, building preparation, cooling-demand and LCA rules. The list now holds Oegstgeest,
Voorschoten and Lisse. Each has a UHImax member in the Habib national archive. The list uses one
year of weather (2020, station 330) to keep the first run small.

These predictions need independent validation before use outside The Hague. The workflow does not
publish maps, change the shipped dashboard or execute the Hague-specific notebooks.

1. Install the locked environment with `uv sync --locked`.
2. Supply the private EP-Online export at `data/raw/ep_online/current/energy_labels.csv`, as described in
   [the pipeline guide](pipeline.md#ep-online-energy-labels).
3. Inspect every city DAG without fetching data:

   ```bash
   uv run snakemake --snakefile workflow/cities.smk --cores 2 --dry-run
   ```

4. Run every city:

   ```bash
   uv run snakemake --snakefile workflow/cities.smk --cores 2
   ```

The same workflow can run just one scenario in chosen municipalities:

```bash
uv run snakemake --snakefile workflow/cities.smk --cores 2 \
  results/cities/oegstgeest/CDM_results_SQ_full.csv \
  results/cities/lisse/CDM_results_SQ_full.csv
```

Each city has its own products, logs and benchmarks under `results/cities/<city>/`.
Fetched city inputs and raster outputs stay under `data/raw/cities/<city>/`.
The shared national label export has one provider rule, so the city jobs cannot download it
concurrently. One producer downloads the shared Habib archive to `data/raw/habib-uhi` through
`sourceledger`; one extraction job per city only reads that ZIP and writes the city raster.
A cold run needs about 4.5 GB for the archive, plus the building data and results.
Do not put labels or LCA outputs in a public cache.

## Add a municipality

Add an entry under `cities:` in `config/cities.yaml`. The key is the slug used in paths and rule
names. Give the official municipality name, the nearest KNMI station and the exact Habib archive
member; member names do not always match the municipality name (for example
`UHImax_Rijswijk (ZH.).tif`). Then register its height tiles as `pdok-3d-tiles-<slug>` in
`sources.toml`, where `<slug>` comes from the official name: lower case, each run of other characters
replaced by one hyphen, and leading and trailing hyphens removed (`Rijswijk (ZH.)` gives `rijswijk-zh`).

The entry point imports the main Snakefile once per city as a Snakemake module, so every rule
name gets the city prefix, such as `lisse_thermodynamic_model`. Each entry is merged over
`config/sources.yaml` and the per-city paths, so it can also override any setting for that city,
such as `building_subset` or `results_dir`. The original `uv run snakemake --cores 2` still runs
The Hague at its original paths. The Hague-only `notebooks` and `cooling_mix` targets are not imported,
so Snakemake warns that the `localrules` line names rules it cannot find; the warning is harmless.
The shared label and Habib archive jobs log to `results/cities/shared/logs/`.

## Run on a Slurm cluster

`profiles/slurm/config.yaml` submits each job through the Snakemake Slurm executor plugin and
selects `workflow/cities.smk`. It works on any Slurm cluster; a cluster with another scheduler
needs its own Snakemake executor plugin and profile. Set `CITIES_SLURM_ACCOUNT` to your project
account; without it, the plugin reuses the account of your latest Slurm job, or Slurm's default if
you have none. Set `CITIES_SLURM_PARTITION` to the CPU partition; without it, the plugin picks one
or uses the cluster's default. On Snellius:

```bash
export CITIES_SLURM_ACCOUNT=<grant account> CITIES_SLURM_PARTITION=genoa
```

Jobs get 4,000 MB and 60 minutes unless the rule asks for more: `prepare_bag_geodata` asks for
16,000 MB and `fetch_habib_archive` for 180 minutes.

Check the plan without data, a cluster or network access:

```bash
uv run snakemake --profile profiles/slurm --dry-run
```

CI runs this dry run on every push. Nothing has been submitted to Snellius yet.

Every download in the plan runs as a Slurm job, but many clusters block internet access from
compute nodes, and SURF does not say whether Snellius does. Before the first run, check from the
login node:

```bash
srun -t 00:05:00 curl -sSI https://api.pdok.nl
```

If that fails, run the downloads on the login node first, then submit the rest:

```bash
uv run snakemake --snakefile workflow/cities.smk --cores 2 downloads
uv run snakemake --profile profiles/slurm
```

`downloads` holds every rule that reaches PDOK, KNMI, EP-Online or 4TU. Snellius stops CPU-heavy
processes on login nodes after 15 minutes; if that stops a download, run the command again.

The offline tests resolve every city DAG. They check separate output roots, exact Habib members,
one national label provider, unchanged Hague paths, the Slurm profile and the `downloads` target. A synthetic archive
also checks that each extraction job writes the correct raster:

```bash
uv run pytest tests/test_cities.py
```
