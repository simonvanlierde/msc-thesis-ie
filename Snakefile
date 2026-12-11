import re
from pathlib import Path

from sourceledger.manifest import load_manifest

from cdm.constants import SCENARIOS

configfile: "config/sources.yaml"

# Target-only rules: no shell command, so never dispatch them to a cluster/executor.
localrules: all, cooling_mix, notebooks

SUBSET = config.get("building_subset", "full")
# main.ipynb's figures run on a representative sample of this many buildings (the full stock's
# hourly series do not fit in memory); only used when building_subset is "sample".
SAMPLE_SIZE = int(config.get("sample_size", 5000))
SAMPLE_SEED = int(config.get("sample_seed", 0))

PARAMETER_DIR = "data/input/parameters"
PARAMETERS_TOML = f"{PARAMETER_DIR}/parameters.toml"
PARAMETER_GROUP_FILES = [
    f"{PARAMETER_DIR}/parameters_building_type.csv",
    f"{PARAMETER_DIR}/parameters_energy_class.csv",
    f"{PARAMETER_DIR}/parameters_cooling_technology.csv",
]
RAW_DIR = config.get("raw_dir", "data/raw")

# All pipeline products go under RESULTS_DIR, leaving the committed reference
# outputs in data/output/ and docs/ untouched.
RESULTS_DIR = config.get("results_dir", "results")
RESULTS_GEODATA_DIR = f"{RESULTS_DIR}/geodata"
INTERMEDIATE_DIR = f"{RESULTS_DIR}/intermediate"
LOG_DIR = f"{RESULTS_DIR}/logs"
# Paper outputs of a sample run get their own names, so they never overwrite the full-stock ones.
SUBSET_SUFFIX = "" if SUBSET == "full" else f"_{SUBSET}"
FIGURES_DIR = f"{RESULTS_DIR}/figures{SUBSET_SUFFIX}"
PAPER_NUMBERS = f"{RESULTS_DIR}/paper_numbers{SUBSET_SUFFIX}"
BENCHMARK_DIR = f"{RESULTS_DIR}/benchmarks"
# The dashboard ships the committed data in dashboard/public/data; a profile for another
# city (config/smoke.yaml) points this elsewhere so it cannot overwrite the shipped files.
DASHBOARD_DATA_DIR = config.get("dashboard_data_dir", "dashboard/public/data")
DASHBOARD_STAGE_DIR = f"{RESULTS_DIR}/dashboard_stage"

# Active city (name -> PDOK boundary -> bbox). CITY_SLUG namespaces the raw
# fetches so switching cities never reuses another city's data.
CITY_NAME = config["city"]["name"]
CITY_SLUG = re.sub(r"[^a-z0-9]+", "-", CITY_NAME.lower()).strip("-")
WEATHER_STATION = int(config["city"]["weather_station"])
WEATHER_START = int(config["weather"]["start_year"])
WEATHER_END = int(config["weather"]["end_year"])

BOUNDARY_GEOJSON = f"{RAW_DIR}/pdok_boundary/{CITY_SLUG}_boundary.geojson"
BBOX_FILE = f"{RAW_DIR}/pdok_boundary/{CITY_SLUG}_bbox.txt"
BAG_RESIDENCES = f"{RAW_DIR}/pdok_bag/verblijfsobject_{CITY_SLUG}.gpkg"
WEATHER_CSV = f"{RESULTS_DIR}/weather/knmi_{WEATHER_STATION}_{WEATHER_START}_{WEATHER_END}.csv"

PDOK_3D_BASE_URL = config["pdok_3d_basisvoorziening"]["base_url"]
PDOK_3D_YEAR = int(config["pdok_3d_basisvoorziening"]["year"])
PDOK_3D_DIR = f"{RAW_DIR}/pdok_3d_basisvoorziening/{CITY_SLUG}/{PDOK_3D_YEAR}"
EP_ONLINE_LABELS = config["ep_online"]["energy_labels_csv"]

CBS_POSTCODE4 = f"{RAW_DIR}/cbs/postcode4_{CITY_SLUG}.gpkg"
CBS_BUURTEN = f"{RAW_DIR}/cbs/buurten_{CITY_SLUG}.gpkg"

# File-shaped national downloads go through sourceledger (sources.toml), which writes
# data/raw/<id><url extension> whatever RAW_DIR is, and logs their checksums in data/fetches.jsonl.
SOURCES_MANIFEST = "sources.toml"
RIVM_UHI_ZIP = "data/raw/rivm-uhi.zip"
HABIB_UHI_ARCHIVE = "data/raw/habib-uhi"
KNMI_SOIL_ZIP = "data/raw/knmi-soil.zip"
# gis.ipynb reads this exact path (a clip of the national raster). The rule
# materialises it, so the notebook's one external raster becomes reproducible.
UHI_RASTER = config.get("rivm_uhi_raster", "data/input/geodata/UHI_effect_TheHague.tif")

HABIB_UHI_ZIP_MEMBER = config["habib_uhi"]["uhimax_zip_member"]
HABIB_UHI_CACHE_DIR = f"{RAW_DIR}/habib_uhi"
# Per-building UHImax raster (Habib et al. 2025); Task 3 samples it, replacing the
# flawed citywide RIVM uplift above.
HABIB_UHI_RASTER = config.get("habib_uhi_raster", "data/input/geodata/UHImax_habib_TheHague_5m.tif")

# The model rules call ``cdm`` through a shell command, so Snakemake's ``code``
# rerun-trigger (which only hashes run:/script: bodies) cannot see it. Declare the
# model sources as inputs so editing the model re-runs the rules that use it.
# Every executable rule also tracks uv.lock: shell jobs do not use a Snakemake-managed
# environment, so software-env cannot detect dependency changes.
MODEL_SRC = sorted(str(path) for path in Path("cdm").glob("*.py"))

# sourceledger takes a lock on data/raw, so a second concurrent fetch would exit at once.
workflow.global_resources.setdefault("sourceledger", 1)

# Rules that hit PDOK/KNMI/EP-Online. A 5xx mid-pagination kills the whole script, which
# pdok_http's in-request Retry adapter cannot resume; re-running the job is the only recovery.
NETWORK_RETRIES = 3


rule all:
    input:
        expand(f"{RESULTS_DIR}/CDM_results_{{scenario}}_{SUBSET}.csv", scenario=SCENARIOS),
        f"{FIGURES_DIR}/scenario_overview.png",


# Journal-paper artifacts: main-text figures F1/F2/F5 and the manuscript numbers
# report. Opt-in target so `all` stays lean: `snakemake paper`.
rule paper:
    input:
        f"{FIGURES_DIR}/F2_contribution_by_type.png",
        f"{PAPER_NUMBERS}.json",


rule paper_figures:
    input:
        environment="uv.lock",
        csv=f"{RESULTS_DIR}/CDM_results_SQ_{SUBSET}.csv",
        geodata=f"{RESULTS_GEODATA_DIR}/buildings_with_CDM_results_SQ_{SUBSET}.gpkg",
        script="scripts/make_paper_figures.py",
    output:
        f"{FIGURES_DIR}/F1_pipeline_schematic.png",
        f"{FIGURES_DIR}/F2_contribution_by_type.png",
        f"{FIGURES_DIR}/F5_intensity_distribution.png",
    log:
        f"{LOG_DIR}/paper_figures{SUBSET_SUFFIX}.log",
    params:
        results_dir=RESULTS_DIR,
        subset=SUBSET,
        figures_dir=FIGURES_DIR,
    shell:
        "python scripts/make_paper_figures.py --input-dir {params.results_dir} --subset {params.subset} --figures-dir {params.figures_dir} > {log} 2>&1"


# The JSON is the artifact (unrounded); the txt is the rendered report the draft is
# re-synced against by hand.
rule paper_numbers:
    input:
        environment="uv.lock",
        csvs=expand(f"{RESULTS_DIR}/CDM_results_{{scenario}}_{SUBSET}.csv", scenario=SCENARIOS),
        # The coverage share is a property of the whole stock, so a sample run reads the full one too.
        buildings=f"{RESULTS_GEODATA_DIR}/BAG_buildings_with_residence_data_full.gpkg",
        parameters=PARAMETERS_TOML,
        script="scripts/paper_numbers.py",
    output:
        json=f"{PAPER_NUMBERS}.json",
        txt=f"{PAPER_NUMBERS}.txt",
    log:
        f"{LOG_DIR}/paper_numbers{SUBSET_SUFFIX}.log",
    params:
        results_dir=RESULTS_DIR,
        subset=SUBSET,
    shell:
        """
        python scripts/paper_numbers.py \
          --results-dir {params.results_dir} \
          --subset {params.subset} \
          --buildings {input.buildings} \
          --json-output {output.json} > {output.txt} 2> {log}
        """


# Heavy opt-in target (30 tech pairs x 20 model runs); not part of `all`.
rule cooling_mix:
    input:
        f"{RESULTS_DIR}/cooling_mix_elasticities_table.csv",


# Executed-notebook target: run both analysis notebooks headless and keep the
# executed copies (figures, maps and sensitivity analyses embedded) as artifacts.
# The notebook target also runs the curated sensitivity sweep.
rule notebooks:
    input:
        f"{RESULTS_DIR}/notebooks/main.executed.ipynb",
        f"{RESULTS_DIR}/notebooks/gis.executed.ipynb",
        f"{RESULTS_DIR}/sensitivity_summary.csv",


rule fetch_city_boundary:
    retries: NETWORK_RETRIES
    input:
        environment="uv.lock",
        script="scripts/gis/fetch_city_boundary.py",
        http="scripts/gis/pdok_http.py",
    output:
        boundary=BOUNDARY_GEOJSON,
        bbox=BBOX_FILE,
    params:
        base_url=config["pdok_boundary"]["base_url"],
        collection=config["pdok_boundary"]["collection"],
        name=CITY_NAME,
    log:
        f"{LOG_DIR}/fetch_city_boundary.log",
    shell:
        """
        python -m scripts.gis.fetch_city_boundary \
          --base-url {params.base_url} \
          --collection {params.collection} \
          --name "{params.name}" \
          --output {output.boundary} \
          --bbox-output {output.bbox} > {log} 2>&1
        """


rule fetch_bag_residences:
    retries: NETWORK_RETRIES
    input:
        environment="uv.lock",
        script="scripts/gis/fetch_ogc_features.py",
        http="scripts/gis/pdok_http.py",
        bbox=BBOX_FILE,
    output:
        BAG_RESIDENCES,
    params:
        base_url=config["pdok_bag"]["base_url"],
        collection=config["pdok_bag"]["collections"]["residences"],
    log:
        f"{LOG_DIR}/fetch_bag_residences.log",
    shell:
        """
        python -m scripts.gis.fetch_ogc_features \
          --base-url {params.base_url} \
          --collection {params.collection} \
          --bbox $(cat {input.bbox}) \
          --output {output} > {log} 2>&1
        """


rule discover_pdok_3d_height_tiles:
    retries: NETWORK_RETRIES
    input:
        environment="uv.lock",
        script="scripts/gis/discover_pdok_3d_height_tiles.py",
        http="scripts/gis/pdok_http.py",
        bbox=BBOX_FILE,
    output:
        f"{PDOK_3D_DIR}/height_tiles_manifest.json",
    params:
        base_url=PDOK_3D_BASE_URL,
        collection=config["pdok_3d_basisvoorziening"]["height_collection"],
        year=PDOK_3D_YEAR,
    log:
        f"{LOG_DIR}/discover_pdok_3d_height_tiles.log",
    shell:
        """
        python -m scripts.gis.discover_pdok_3d_height_tiles \
          --base-url {params.base_url} \
          --collection {params.collection} \
          --bbox $(cat {input.bbox}) \
          --year {params.year} \
          --output {output} > {log} 2>&1
        """


def pdok_height_source_id(wildcards):
    source_id = f"pdok-3d-tiles-{CITY_SLUG}"
    sources = load_manifest(Path(SOURCES_MANIFEST))
    if not any(source["id"] == source_id and source.get("status") == "implemented" for source in sources):
        raise WorkflowError(f"register {source_id} as an implemented source in {SOURCES_MANIFEST}")
    return source_id


rule download_pdok_3d_height_tiles:
    retries: NETWORK_RETRIES
    resources:
        sourceledger=1,
    input:
        environment="uv.lock",
        script="scripts/gis/download_manifest_files.py",
        http="scripts/gis/pdok_http.py",
        manifest=f"{PDOK_3D_DIR}/height_tiles_manifest.json",
        sources=ancient(SOURCES_MANIFEST),
    output:
        tiles=directory(f"{PDOK_3D_DIR}/height_tiles"),
        manifest=f"{PDOK_3D_DIR}/height_tiles_local_manifest.json",
    params:
        source_id=pdok_height_source_id,
        year=PDOK_3D_YEAR,
    log:
        f"{LOG_DIR}/download_pdok_3d_height_tiles.log",
    shell:
        """
        python -m scripts.gis.download_manifest_files \
          --manifest {input.manifest} \
          --output-dir {output.tiles} \
          --local-manifest {output.manifest} > {log} 2>&1
        sourceledger record {params.source_id} {output.manifest} --parameter year={params.year} >> {log} 2>&1
        """


# CBS geographic divisions for gis.ipynb. Together with the city boundary (fetch_city_boundary)
# these replace the committed GeographicDivisions GeoPackage, so gis has no un-reproducible input.
rule fetch_cbs_postcode4:
    retries: NETWORK_RETRIES
    input:
        environment="uv.lock",
        script="scripts/gis/fetch_ogc_features.py",
        http="scripts/gis/pdok_http.py",
        bbox=BBOX_FILE,
    output:
        CBS_POSTCODE4,
    params:
        base_url=config["cbs_postcode4"]["base_url"],
        collection=config["cbs_postcode4"]["collection"],
        # The postcode polygons are detailed and this collection is slow to serve: page small and
        # allow a long read timeout, or the request dies before the response completes.
        limit=200,
        timeout=300,
    log:
        f"{LOG_DIR}/fetch_cbs_postcode4.log",
    shell:
        """
        python -m scripts.gis.fetch_ogc_features \
          --base-url {params.base_url} \
          --collection {params.collection} \
          --bbox $(cat {input.bbox}) \
          --limit {params.limit} \
          --timeout {params.timeout} \
          --output {output} > {log} 2>&1
        """


rule fetch_cbs_buurten:
    retries: NETWORK_RETRIES
    input:
        environment="uv.lock",
        script="scripts/gis/fetch_ogc_features.py",
        http="scripts/gis/pdok_http.py",
        bbox=BBOX_FILE,
    output:
        CBS_BUURTEN,
    params:
        base_url=config["cbs_wijken_en_buurten"]["base_url"],
        collection=config["cbs_wijken_en_buurten"]["collection"],
    log:
        f"{LOG_DIR}/fetch_cbs_buurten.log",
    shell:
        """
        python -m scripts.gis.fetch_ogc_features \
          --base-url {params.base_url} \
          --collection {params.collection} \
          --bbox $(cat {input.bbox}) \
          --output {output} > {log} 2>&1
        """


# sourceledger fetch refuses bytes that differ from the sha256 pinned in sources.toml, so a
# changed upstream file stops the pipeline (exit code 3) instead of feeding it silently.
# The sourceledger fetch rules keep their archive across reruns: update() stops Snakemake deleting
# the old file first, so sourceledger can revalidate it (a 304 or a matching pin) instead of
# downloading GBs again, and touch marks it current. sourceledger retries transient errors itself,
# so the rules set no Snakemake retries. Only changes to a source's URL or pin invalidate its fetch.
def archive_fetch_params(source_id):
    sources = load_manifest(Path(SOURCES_MANIFEST))
    for source in sources:
        if source["id"] == source_id and source.get("status") == "implemented":
            return (source["url"], source.get("sha256"))
    raise WorkflowError(f"register {source_id} as an implemented source in {SOURCES_MANIFEST}")


rule fetch_rivm_uhi_zip:
    # Heavy: ~1.95 GB national raster, cached in data/raw.
    resources:
        sourceledger=1,
    input:
        environment="uv.lock",
        manifest=ancient(SOURCES_MANIFEST),
    output:
        update(RIVM_UHI_ZIP),
    params:
        source=lambda wildcards: archive_fetch_params("rivm-uhi"),
    log:
        f"{LOG_DIR}/fetch_rivm_uhi_zip.log",
    shell:
        "sourceledger fetch --only rivm-uhi > {log} 2>&1 && touch {output}"


rule fetch_habib_archive:
    # Heavy: 4TU serves the whole 99-municipality dataset as one ~4.5 GB national zip.
    resources:
        sourceledger=1,
        runtime=180,  # minutes; scheduler limit only, a local run ignores it
    input:
        environment="uv.lock",
        manifest=ancient(SOURCES_MANIFEST),
    output:
        update(HABIB_UHI_ARCHIVE),
    params:
        source=lambda wildcards: archive_fetch_params("habib-uhi"),
    log:
        f"{LOG_DIR}/fetch_habib_archive.log",
    shell:
        "sourceledger fetch --only habib-uhi > {log} 2>&1 && touch {output}"


rule fetch_knmi_soil_zip:
    # De Bilt soil temperatures for main.ipynb. KNMI rewrites this file daily, so it has no pin.
    resources:
        sourceledger=1,
    input:
        environment="uv.lock",
        manifest=ancient(SOURCES_MANIFEST),
    output:
        update(KNMI_SOIL_ZIP),
    params:
        source=lambda wildcards: archive_fetch_params("knmi-soil"),
    log:
        f"{LOG_DIR}/fetch_knmi_soil_zip.log",
    shell:
        "sourceledger fetch --only knmi-soil > {log} 2>&1 && touch {output}"


rule fetch_uhi_raster:
    # Only needed by run_gis_notebook, never by `all`.
    retries: NETWORK_RETRIES
    input:
        environment="uv.lock",
        script="scripts/gis/fetch_uhi_raster.py",
        archive=RIVM_UHI_ZIP,
        bbox=BBOX_FILE,
    output:
        UHI_RASTER,
    log:
        f"{LOG_DIR}/fetch_uhi_raster.log",
    shell:
        """
        python -m scripts.gis.fetch_uhi_raster \
          --zip {input.archive} \
          --bbox $(cat {input.bbox}) \
          --output {output} > {log} 2>&1
        """


rule fetch_uhi_habib:
    # Extracts the configured municipality's UHImax member from the national zip.
    retries: NETWORK_RETRIES
    input:
        environment="uv.lock",
        script="scripts/gis/fetch_uhi_habib.py",
        archive=HABIB_UHI_ARCHIVE,
    output:
        HABIB_UHI_RASTER,
    params:
        zip_member=HABIB_UHI_ZIP_MEMBER,
        cache_dir=HABIB_UHI_CACHE_DIR,
    log:
        f"{LOG_DIR}/fetch_uhi_habib.log",
    shell:
        """
        python -m scripts.gis.fetch_uhi_habib \
          --archive {input.archive} \
          --zip-member "{params.zip_member}" \
          --cache-dir {params.cache_dir} \
          --output {output} > {log} 2>&1
        """


rule provide_ep_online_energy_labels:
    retries: NETWORK_RETRIES
    # NOTE: no uv.lock or script input. Snakemake deletes an out-of-date output before the job
    # runs, so any newer input would discard the valid ~1.5 GB export and download it again.
    output:
        EP_ONLINE_LABELS,
    log:
        f"{LOG_DIR}/provide_ep_online_energy_labels.log",
    shell:
        "python scripts/gis/ensure_energy_labels.py --labels {output} > {log} 2>&1"


rule fetch_weather:
    retries: NETWORK_RETRIES
    # NOTE: no full model_src input, even though fetch_weather.py imports
    # cdm.time_series. It only calls the KNMI downloader, and listing MODEL_SRC here
    # would re-download the series on every model edit. script/time_series are listed
    # below so a code change -- or a stale pre-wind-speed CSV under --rerun-triggers
    # mtime -- still retriggers the fetch. Widen to MODEL_SRC if get_raw_weather_data
    # ever starts transforming more of the data.
    input:
        environment="uv.lock",
        script="scripts/gis/fetch_weather.py",
        backup="data/input/parameters/raw_weather_data_2018_2022_HvH.csv",
        time_series="cdm/time_series.py",
        uhi="cdm/uhi.py",
    output:
        WEATHER_CSV,
    params:
        station=WEATHER_STATION,
        start_year=WEATHER_START,
        end_year=WEATHER_END,
    log:
        f"{LOG_DIR}/fetch_weather.log",
    shell:
        """
        python scripts/gis/fetch_weather.py \
          --station {params.station} \
          --start-year {params.start_year} \
          --end-year {params.end_year} \
          --output {output} > {log} 2>&1
        """


# Always builds the full stock; the optional sample is selected downstream. Only the
# imported geometry helper is an input, so heat-balance edits do not rebuild geodata.
rule prepare_bag_geodata:
    input:
        environment="uv.lock",
        height_manifest=f"{PDOK_3D_DIR}/height_tiles_local_manifest.json",
        residences=BAG_RESIDENCES,
        energy_labels=EP_ONLINE_LABELS,
        boundary=BOUNDARY_GEOJSON,
        script="scripts/gis/prepare_pdok_model_geodata.py",
        geometric="cdm/geometric.py",
    output:
        buildings=f"{RESULTS_GEODATA_DIR}/BAG_buildings_with_residence_data_nouhi_full.gpkg",
    params:
        layer="BAG_buildings_full",
    # Reads the whole national EP-Online export (~1.5 GB CSV); an estimate, not a measured peak.
    resources:
        mem_mb=16000,
    log:
        f"{LOG_DIR}/prepare_bag_geodata.log",
    benchmark:
        f"{BENCHMARK_DIR}/prepare_bag_geodata.tsv"
    threads: 1
    shell:
        """
        python scripts/gis/prepare_pdok_model_geodata.py \
          --height-manifest {input.height_manifest} \
          --bag-residences {input.residences} \
          --energy-labels {input.energy_labels} \
          --boundary {input.boundary} \
          --output {output.buildings} \
          --layer {params.layer} > {log} 2>&1
        """


# Raster sampling is separate from the model so heat-balance edits do not repeat it.
rule add_uhi_to_buildings:
    input:
        environment="uv.lock",
        buildings=f"{RESULTS_GEODATA_DIR}/BAG_buildings_with_residence_data_nouhi_full.gpkg",
        uhi_habib=HABIB_UHI_RASTER,
        script="scripts/gis/add_uhi_to_buildings.py",
    output:
        buildings=f"{RESULTS_GEODATA_DIR}/BAG_buildings_with_residence_data_full.gpkg",
    params:
        layer="BAG_buildings_full",
        uhi_fallback_c=config.get("uhi_fallback_c", 1.0),
        uhi_buffer_m=config.get("uhi_buffer_m", 30),
    log:
        f"{LOG_DIR}/add_uhi_to_buildings.log",
    benchmark:
        f"{BENCHMARK_DIR}/add_uhi_to_buildings.tsv"
    threads: 1
    shell:
        """
        python scripts/gis/add_uhi_to_buildings.py \
          --buildings {input.buildings} \
          --buildings-layer {params.layer} \
          --uhi-raster {input.uhi_habib} \
          --uhi-fallback-c {params.uhi_fallback_c} \
          --uhi-buffer-m {params.uhi_buffer_m} \
          --output {output.buildings} \
          --layer {params.layer} > {log} 2>&1
        """


# Representative subset for faster notebook runs. Reads the full stock and
# writes a schema-identical GeoPackage, so every downstream rule treats `sample` like `full`.
rule subsample_buildings:
    input:
        environment="uv.lock",
        buildings=f"{RESULTS_GEODATA_DIR}/BAG_buildings_with_residence_data_full.gpkg",
        script="scripts/subsample_buildings.py",
        model_src=MODEL_SRC,
    output:
        buildings=f"{RESULTS_GEODATA_DIR}/BAG_buildings_with_residence_data_sample.gpkg",
    params:
        input_layer="BAG_buildings_full",
        output_layer="BAG_buildings_sample",
        sample_size=SAMPLE_SIZE,
        seed=SAMPLE_SEED,
    log:
        f"{LOG_DIR}/subsample_buildings.log",
    shell:
        """
        python scripts/subsample_buildings.py \
          --buildings {input.buildings} \
          --buildings-layer {params.input_layer} \
          --output {output.buildings} \
          --output-layer {params.output_layer} \
          --sample-size {params.sample_size} \
          --seed {params.seed} > {log} 2>&1
        """


rule thermodynamic_model:
    input:
        environment="uv.lock",
        buildings=f"{RESULTS_GEODATA_DIR}/BAG_buildings_with_residence_data_{SUBSET}.gpkg",
        parameters=[PARAMETERS_TOML, *PARAMETER_GROUP_FILES],
        weather=WEATHER_CSV,
        solar_fractions=f"{PARAMETER_DIR}/multidirectional_solar_radiation_fractions.csv",
        presence_load_factors=f"{PARAMETER_DIR}/presence_load_factors.csv",
        script="scripts/run_cdm_stage.py",
        model_src=MODEL_SRC,
    output:
        cooling_demand=f"{INTERMEDIATE_DIR}/buildings_with_cooling_demand_{{scenario}}_{SUBSET}.gpkg",
    params:
        buildings_layer=f"BAG_buildings_{SUBSET}",
        output_layer=lambda wildcards: f"buildings_with_cooling_demand_{wildcards.scenario}_{SUBSET}",
    log:
        f"{LOG_DIR}/thermodynamic_model_{{scenario}}.log",
    benchmark:
        f"{BENCHMARK_DIR}/thermodynamic_model_{{scenario}}.tsv"
    # Chunk threads: see DEFAULT_CHUNK_WORKERS in cdm/thermodynamic.py.
    threads: 4
    shell:
        """
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
          python scripts/run_cdm_stage.py cooling-demand \
          --workers {threads} \
          --scenario {wildcards.scenario} \
          --buildings {input.buildings} \
          --buildings-layer {params.buildings_layer} \
          --solar-fractions {input.solar_fractions} \
          --presence-load-factors {input.presence_load_factors} \
          --weather-csv {input.weather} \
          --output {output.cooling_demand} \
          --output-layer {params.output_layer} > {log} 2>&1
        """


rule lca:
    input:
        environment="uv.lock",
        cooling_demand=f"{INTERMEDIATE_DIR}/buildings_with_cooling_demand_{{scenario}}_{SUBSET}.gpkg",
        parameters=PARAMETERS_TOML,
        script="scripts/run_cdm_stage.py",
        model_src=MODEL_SRC,
    output:
        geodata=f"{RESULTS_GEODATA_DIR}/buildings_with_CDM_results_{{scenario}}_{SUBSET}.gpkg",
        csv=f"{RESULTS_DIR}/CDM_results_{{scenario}}_{SUBSET}.csv",
    params:
        cooling_demand_layer=lambda wildcards: f"buildings_with_cooling_demand_{wildcards.scenario}_{SUBSET}",
        geodata_output_layer=lambda wildcards: f"buildings_with_CDM_results_{wildcards.scenario}_{SUBSET}",
    log:
        f"{LOG_DIR}/lca_{{scenario}}.log",
    benchmark:
        f"{BENCHMARK_DIR}/lca_{{scenario}}.tsv"
    threads: 1
    shell:
        """
        python scripts/run_cdm_stage.py lca \
          --scenario {wildcards.scenario} \
          --cooling-demand {input.cooling_demand} \
          --cooling-demand-layer {params.cooling_demand_layer} \
          --geodata-output {output.geodata} \
          --geodata-output-layer {params.geodata_output_layer} \
          --csv-output {output.csv} > {log} 2>&1
        """


rule scenario_overview_figure:
    input:
        environment="uv.lock",
        csvs=expand(f"{RESULTS_DIR}/CDM_results_{{scenario}}_{SUBSET}.csv", scenario=SCENARIOS),
        script="docs/make_overview_figure.py",
    output:
        f"{FIGURES_DIR}/scenario_overview.png",
    # A params entry, not {SUBSET}: shell strings cannot see module globals when workflow/cities.smk imports this rule.
    params:
        subset=SUBSET,
    log:
        f"{LOG_DIR}/scenario_overview_figure{SUBSET_SUFFIX}.log",
    shell:
        # Derive the input dir from a declared input rather than the global, so provenance stays accurate.
        "python docs/make_overview_figure.py --input-dir $(dirname {input.csvs[0]}) --subset {params.subset} --output {output} > {log} 2>&1"


rule cooling_mix_sensitivity:
    input:
        environment="uv.lock",
        buildings=f"{RESULTS_GEODATA_DIR}/BAG_buildings_with_residence_data_{SUBSET}.gpkg",
        parameters=[PARAMETERS_TOML, *PARAMETER_GROUP_FILES],
        weather=WEATHER_CSV,
        solar_fractions=f"{PARAMETER_DIR}/multidirectional_solar_radiation_fractions.csv",
        presence_load_factors=f"{PARAMETER_DIR}/presence_load_factors.csv",
        script="scripts/run_cooling_mix_sensitivity.py",
        model_src=MODEL_SRC,
    output:
        table=f"{RESULTS_DIR}/cooling_mix_elasticities_table.csv",
        # The sweep writes two image files per technology pair; declare the directory so
        # Snakemake can clean and invalidate them instead of them appearing from nowhere.
        figures=directory(f"{RESULTS_DIR}/figures/SA"),
    params:
        buildings_layer=f"BAG_buildings_{SUBSET}",
    log:
        f"{LOG_DIR}/cooling_mix_sensitivity.log",
    benchmark:
        f"{BENCHMARK_DIR}/cooling_mix_sensitivity.tsv"
    threads: 1
    shell:
        """
        python scripts/run_cooling_mix_sensitivity.py \
          --scenario SQ \
          --buildings {input.buildings} \
          --buildings-layer {params.buildings_layer} \
          --solar-fractions {input.solar_fractions} \
          --presence-load-factors {input.presence_load_factors} \
          --weather-csv {input.weather} \
          --image-dir {output.figures} \
          --output {output.table} > {log} 2>&1
        """


# Curated sensitivity analysis of the configured stock. Opt-in; pulled by `notebooks`.
rule sensitivity:
    input:
        environment="uv.lock",
        buildings=f"{RESULTS_GEODATA_DIR}/BAG_buildings_with_residence_data_{SUBSET}.gpkg",
        parameters=[PARAMETERS_TOML, *PARAMETER_GROUP_FILES],
        weather=WEATHER_CSV,
        solar_fractions=f"{PARAMETER_DIR}/multidirectional_solar_radiation_fractions.csv",
        presence_load_factors=f"{PARAMETER_DIR}/presence_load_factors.csv",
        script="scripts/run_sensitivity.py",
        model_src=MODEL_SRC,
    output:
        summary=f"{RESULTS_DIR}/sensitivity_summary.csv",
        figures=directory(f"{RESULTS_DIR}/figures/SA_curated"),
    params:
        buildings_layer=f"BAG_buildings_{SUBSET}",
        steps=int(config.get("sa_steps", 21)),
    log:
        f"{LOG_DIR}/sensitivity.log",
    benchmark:
        f"{BENCHMARK_DIR}/sensitivity.tsv"
    threads: 4
    shell:
        """
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
          python -m scripts.run_sensitivity \
          --scenario SQ \
          --buildings {input.buildings} \
          --buildings-layer {params.buildings_layer} \
          --solar-fractions {input.solar_fractions} \
          --presence-load-factors {input.presence_load_factors} \
          --weather-csv {input.weather} \
          --image-dir {output.figures} \
          --steps {params.steps} \
          --workers {threads} \
          --output {output.summary} > {log} 2>&1
        """


rule sensitivity_morris:
    input:
        environment=rules.sensitivity.input.environment,
        buildings=rules.sensitivity.input.buildings,
        parameters=rules.sensitivity.input.parameters,
        weather=rules.sensitivity.input.weather,
        solar_fractions=rules.sensitivity.input.solar_fractions,
        presence_load_factors=rules.sensitivity.input.presence_load_factors,
        script="scripts/run_morris_sensitivity.py",
        runner="scripts/run_cdm_stage.py",
        model_src=MODEL_SRC,
    output:
        f"{RESULTS_DIR}/sensitivity_morris.csv",
    params:
        buildings_layer=f"BAG_buildings_{SUBSET}",
        trajectories=int(config.get("sa_morris_trajectories", 16)),
        seed=int(config.get("sa_morris_seed", 42)),
    log:
        f"{LOG_DIR}/sensitivity_morris.log",
    benchmark:
        f"{BENCHMARK_DIR}/sensitivity_morris.tsv"
    threads: 4
    shell:
        """
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
          python -m scripts.run_morris_sensitivity \
          --scenario SQ \
          --buildings {input.buildings} \
          --buildings-layer {params.buildings_layer} \
          --solar-fractions {input.solar_fractions} \
          --presence-load-factors {input.presence_load_factors} \
          --weather-csv {input.weather} \
          --trajectories {params.trajectories} \
          --seed {params.seed} \
          --workers {threads} \
          --output {output} > {log} 2>&1
        """


rule run_main_notebook:
    input:
        environment="uv.lock",
        # Use the representative sample for a faster notebook run regardless of SUBSET.
        buildings=f"{RESULTS_GEODATA_DIR}/BAG_buildings_with_residence_data_sample.gpkg",
        parameters=[PARAMETERS_TOML, *PARAMETER_GROUP_FILES],
        weather=WEATHER_CSV,
        solar_fractions=f"{PARAMETER_DIR}/multidirectional_solar_radiation_fractions.csv",
        presence_load_factors=f"{PARAMETER_DIR}/presence_load_factors.csv",
        notebook="main.ipynb",
        model_src=MODEL_SRC,
    output:
        notebook=f"{RESULTS_DIR}/notebooks/main.executed.ipynb",
        # The notebook's figures now write here (repointed off the old data/output/ fork), so
        # declare the directory to make them tracked, cleanable pipeline artifacts.
        figures=directory(f"{RESULTS_DIR}/figures/main"),
    params:
        results_dir=lambda wildcards, output: str(Path(output.notebook).parent.parent),
    log:
        f"{LOG_DIR}/run_main_notebook.log",
    shell:
        # timeout=-1: the scenario re-run legitimately takes a long time headless.
        # BUILDING_SUBSET_NAME: the notebook reads it (cell 5) to pick the buildings layer.
        # The notebook reads the fetched weather CSV itself (falling back to a live KNMI fetch
        # only when it is absent), so the declared weather input keeps it hermetic.
        """
        RESULTS_DIR={params.results_dir:q} \
        WEATHER_CSV={input.weather:q} \
        BUILDING_SUBSET_NAME=sample \
        jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=-1 \
          --output-dir "$(dirname {output.notebook:q})" --output "$(basename {output.notebook:q})" \
          {input.notebook:q} > {log:q} 2>&1
        """


# The dashboard's precomputed JSON is committed (the site deploys without a pipeline run), so
# this is opt-in and not part of `all`: `snakemake dashboard_data` builds it under
# DASHBOARD_STAGE_DIR, then copies it over the committed files, and reports it as out-of-date
# whenever the model, parameters or results move underneath it.
rule dashboard_build:
    input:
        environment="uv.lock",
        # Pinned to the full stock (not SUBSET), like run_gis_notebook: the dashboard ships the
        # whole city, and the build scripts resolve `*_full` filenames themselves.
        cdm_csvs=expand(f"{RESULTS_DIR}/CDM_results_{{scenario}}_full.csv", scenario=SCENARIOS),
        cdm_geodata=expand(
            f"{RESULTS_GEODATA_DIR}/buildings_with_CDM_results_{{scenario}}_full.gpkg",
            scenario=SCENARIOS,
        ),
        # build_choropleth aggregates the buildings to the same CBS buurten gis.ipynb uses, and
        # build_temporal re-runs the heat balance on a building sample, so it reads the parameters
        # and the model directly.
        buurten=CBS_BUURTEN,
        weather=WEATHER_CSV,
        solar_fractions=f"{PARAMETER_DIR}/multidirectional_solar_radiation_fractions.csv",
        presence_load_factors=f"{PARAMETER_DIR}/presence_load_factors.csv",
        parameters=[PARAMETERS_TOML, *PARAMETER_GROUP_FILES],
        scripts=[
            "dashboard/scripts/build_scenarios.py",
            "dashboard/scripts/build_choropleth.py",
            "dashboard/scripts/build_temporal.py",
        ],
        model_src=MODEL_SRC,
    output:
        scenarios=f"{DASHBOARD_STAGE_DIR}/scenarios.json",
        choropleth=f"{DASHBOARD_STAGE_DIR}/cooling_by_buurt.geojson",
        temporal=f"{DASHBOARD_STAGE_DIR}/temporal.json",
    params:
        city=CITY_NAME,
        results_dir=RESULTS_DIR,
        geodata_dir=RESULTS_GEODATA_DIR,
    log:
        f"{LOG_DIR}/dashboard_build.log",
    shell:
        """
        {{
          python dashboard/scripts/build_scenarios.py \
            --results-dir {params.results_dir} --out {output.scenarios}
          python dashboard/scripts/build_choropleth.py \
            --divisions {input.buurten} --city "{params.city}" \
            --geodata-dir {params.geodata_dir} --out {output.choropleth}
          python dashboard/scripts/build_temporal.py \
            --geodata-dir {params.geodata_dir} --results-dir {params.results_dir} \
            --weather-csv {input.weather} --out {output.temporal}
        }} > {log} 2>&1
        """


rule dashboard_data:
    # Snakemake deletes a failed job's declared outputs, so the committed files are not outputs:
    # a failed build or copy removes only this flag, never the shipped data. The flag also means
    # reverting the committed files by hand does not make this target out of date.
    input:
        scenarios=f"{DASHBOARD_STAGE_DIR}/scenarios.json",
        choropleth=f"{DASHBOARD_STAGE_DIR}/cooling_by_buurt.geojson",
        temporal=f"{DASHBOARD_STAGE_DIR}/temporal.json",
    output:
        touch(f"{DASHBOARD_STAGE_DIR}/published.flag"),
    params:
        data_dir=DASHBOARD_DATA_DIR,
    shell:
        "mkdir -p {params.data_dir:q} && cp {input.scenarios:q} {input.choropleth:q} {input.temporal:q} {params.data_dir:q}/"


rule run_gis_notebook:
    input:
        environment="uv.lock",
        # gis.ipynb pins SCENARIO="SQ". Every input it reads is now produced by a rule -- the UHI
        # raster, the CBS postcode areas (income) and buurten (neighbourhoods), and the municipal
        # boundary (the city outline). The committed GeographicDivisions GeoPackage is gone.
        # Pinned to the full stock (not SUBSET): the maps are spatial aggregations, not memory-bound
        # time series, so they want complete coverage. Only main.ipynb needs the sample subset.
        cdm_csv=f"{RESULTS_DIR}/CDM_results_SQ_full.csv",
        cdm_geodata=f"{RESULTS_GEODATA_DIR}/buildings_with_CDM_results_SQ_full.gpkg",
        uhi_raster=UHI_RASTER,
        postcode4=CBS_POSTCODE4,
        buurten=CBS_BUURTEN,
        boundary=BOUNDARY_GEOJSON,
        notebook="gis.ipynb",
        model_src=MODEL_SRC,
    output:
        notebook=f"{RESULTS_DIR}/notebooks/gis.executed.ipynb",
        figures=directory(f"{RESULTS_DIR}/figures/gis"),
    params:
        results_dir=lambda wildcards, output: str(Path(output.notebook).parent.parent),
    log:
        f"{LOG_DIR}/run_gis_notebook.log",
    shell:
        # BUILDING_SUBSET_NAME=full: the notebook reads it (cell 31) to pick the CDM layer, matching
        # the full-stock inputs declared above.
        """
        RESULTS_DIR={params.results_dir:q} \
        BUILDING_SUBSET_NAME=full \
        jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=-1 \
          --output-dir "$(dirname {output.notebook:q})" --output "$(basename {output.notebook:q})" \
          {input.notebook:q} > {log:q} 2>&1
        """
