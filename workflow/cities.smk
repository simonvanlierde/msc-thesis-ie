import tempfile
from pathlib import Path

import yaml
from snakemake.utils import update_config

from scripts.gis.fetch_uhi_habib import ensure_rd_new, extract_member

configfile: "config/cities.yaml"


def city_config(slug, settings):
    with open("config/sources.yaml") as stream:
        merged = yaml.safe_load(stream)
    update_config(
        merged,
        {
            "results_dir": f"results/cities/{slug}",
            "raw_dir": f"data/raw/cities/{slug}",
            "dashboard_data_dir": f"results/cities/{slug}/dashboard_data",
            "habib_uhi_raster": f"data/raw/cities/{slug}/uhi/habib.tif",
            "rivm_uhi_raster": f"data/raw/cities/{slug}/uhi/rivm.tif",
            "weather": config["weather"],
        },
    )
    update_config(merged, settings)
    return merged


CITY_CONFIGS = {slug: city_config(slug, settings) for slug, settings in config["cities"].items()}
CITIES = list(CITY_CONFIGS)
HABIB_ARCHIVE = "data/raw/habib-uhi"

wildcard_constraints:
    city="|".join(CITIES)

localrules: all, downloads


rule all:
    input:
        lambda wildcards: [path for city in CITIES for path in getattr(rules, f"{city}_all").input],


# Every network input, so the downloads can run on a login node when compute nodes cannot
# reach PDOK, KNMI, EP-Online or 4TU (docs/cities.md, "Run on a Slurm cluster").
DOWNLOAD_RULES = ("fetch_city_boundary", "fetch_bag_residences", "download_pdok_3d_height_tiles", "fetch_weather")


rule downloads:
    input:
        HABIB_ARCHIVE,
        lambda wildcards: rules.provide_ep_online_energy_labels.output,
        lambda wildcards: [
            path for city in CITIES for name in DOWNLOAD_RULES for path in getattr(rules, f"{city}_{name}").output
        ],


# Notebook and paper targets embed Hague-specific paths or interpretation. Keep them out
# of this prototype instead of presenting those outputs as validated for another city.
for city in CITIES:
    # `use rule ... from city as city_*` looks up the module in `city` and the prefix in `city_`.
    city_ = f"{city}_"

    module:
        name: city
        snakefile: "../Snakefile"
        config: CITY_CONFIGS[city]

    use rule all, fetch_city_boundary, fetch_bag_residences, discover_pdok_3d_height_tiles, download_pdok_3d_height_tiles, fetch_weather, prepare_bag_geodata, add_uhi_to_buildings, subsample_buildings, thermodynamic_model, lca, scenario_overview_figure from city as city_*


# Every city DAG consumes the same private national labels and Habib archive, so each gets one
# producer; extract_habib_member jobs only read the archive.
city = CITIES[0]

use rule provide_ep_online_energy_labels from city with:
    log:
        "results/cities/shared/logs/provide_ep_online_energy_labels.log",


use rule fetch_habib_archive from city with:
    log:
        "results/cities/shared/logs/fetch_habib_archive.log",


rule extract_habib_member:
    input:
        archive=HABIB_ARCHIVE,
        environment="uv.lock",
        script="scripts/gis/fetch_uhi_habib.py",
    output:
        "data/raw/cities/{city}/uhi/habib.tif",
    params:
        member=lambda wildcards: CITY_CONFIGS[wildcards.city]["habib_uhi"]["uhimax_zip_member"],
    run:
        with tempfile.TemporaryDirectory() as directory:
            extracted = Path(directory) / "source.tif"
            extract_member(Path(input.archive), params.member, extracted)
            ensure_rd_new(extracted, Path(output[0]))
