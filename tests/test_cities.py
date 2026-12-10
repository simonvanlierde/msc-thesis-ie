"""Resolve the production workflow once per configured city without downloading or publishing data."""

import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]


def _run(directory: Path, snakefile: str | None, *arguments: str, extra_env: dict[str, str] | None = None) -> str:
    # The Slurm profile reads these; a login node that exports them would change the plan.
    environment = {key: value for key, value in os.environ.items() if not key.startswith("CITIES_SLURM_")}
    environment |= extra_env or {}
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "snakemake",
            *(["--snakefile", snakefile] if snakefile else []),
            "--cores",
            "2",
            *arguments,
        ],
        cwd=directory,
        env={**environment, "XDG_CACHE_HOME": str(directory / ".cache")},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout + result.stderr


def _summary(directory: Path, snakefile: str) -> dict[str, str]:
    return {
        columns[0]: columns[2]
        for line in _run(directory, snakefile, "--summary").splitlines()
        if len(columns := line.split("\t")) == 6 and columns[0] != "output_file"
    }


@pytest.fixture
def workflow(tmp_path: Path) -> Path:
    for name in (
        "Snakefile",
        "sources.toml",
        "uv.lock",
        "config",
        "workflow",
        "cdm",
        "scripts",
        "docs",
        "data/input/parameters",
    ):
        source = ROOT / name
        destination = tmp_path / name
        if source.is_dir():
            shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__"))
        elif source.exists():
            shutil.copy2(source, destination)
    return tmp_path


CITIES = ("oegstgeest", "voorschoten", "lisse")


def test_city_outputs_are_isolated(workflow: Path) -> None:
    products = _summary(workflow, "workflow/cities.smk")
    for city in CITIES:
        city_products = {path for path, rule in products.items() if rule.startswith(f"{city}_")}
        assert city_products
        assert all(
            path.startswith((f"results/cities/{city}/", f"data/raw/cities/{city}/")) for path in city_products
        ), city_products
        assert f"results/cities/{city}/CDM_results_SQ_full.csv" in city_products
        assert products[f"data/raw/cities/{city}/uhi/habib.tif"] == "extract_habib_member"
    assert not any("TheHague" in path or path.startswith("dashboard/") for path in products)
    assert list(products.values()).count("provide_ep_online_energy_labels") == 1
    assert products["data/raw/habib-uhi"] == "fetch_habib_archive"
    assert list(products.values()).count("fetch_habib_archive") == 1


def test_default_hague_outputs_remain_unchanged(workflow: Path) -> None:
    products = _summary(workflow, "Snakefile")
    assert "results/CDM_results_SQ_full.csv" in products
    assert "data/input/geodata/UHImax_habib_TheHague_5m.tif" in products
    assert not any(path.startswith("results/cities/") for path in products)


def test_each_city_extracts_its_own_habib_member(workflow: Path) -> None:
    archive = workflow / "data/raw/habib-uhi"
    archive.parent.mkdir(parents=True)
    targets = []
    cities = yaml.safe_load((workflow / "config/cities.yaml").read_text())["cities"]
    with zipfile.ZipFile(archive, "w") as zipped:
        for slug, value in zip(CITIES, (2, 4, 6), strict=True):
            source = workflow / f"{slug}.tif"
            with rasterio.open(
                source,
                "w",
                driver="GTiff",
                width=2,
                height=2,
                count=1,
                dtype="float32",
                crs="EPSG:28992",
                transform=from_origin(90000, 460000, 5, 5),
            ) as raster:
                raster.write(np.full((2, 2), value, dtype="float32"), 1)
            expected_member = f"UHI_NL/0_primary_dataset/UHImax/UHImax_{slug.capitalize()}.tif"
            assert cities[slug]["habib_uhi"]["uhimax_zip_member"] == expected_member
            zipped.write(source, expected_member)
            targets.append(f"data/raw/cities/{slug}/uhi/habib.tif")
    _run(workflow, "workflow/cities.smk", *targets, "--allowed-rules", "extract_habib_member")
    for target, value in zip(targets, (2, 4, 6), strict=True):
        with rasterio.open(workflow / target) as raster:
            np.testing.assert_array_equal(raster.read(1), np.full((2, 2), value))
            assert raster.crs.to_epsg() == 28992
    assert archive.exists()


def test_aggregate_uses_each_city_subset_and_results_root(workflow: Path) -> None:
    path = workflow / "config/cities.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["cities"]["oegstgeest"] |= {"results_dir": "results/alternate-oegstgeest", "building_subset": "sample"}
    path.write_text(yaml.safe_dump(settings))
    products = _summary(workflow, "workflow/cities.smk")
    assert "results/alternate-oegstgeest/CDM_results_SQ_sample.csv" in products
    assert "results/cities/voorschoten/CDM_results_SQ_full.csv" in products
    assert not any(path.startswith("results/cities/oegstgeest/") for path in products)


@pytest.mark.parametrize(
    ("extra_env", "expected"),
    [
        ({}, []),
        (
            {"CITIES_SLURM_ACCOUNT": "proj-example", "CITIES_SLURM_PARTITION": "rome"},
            ["slurm_account=proj-example", "slurm_partition=rome"],
        ),
    ],
)
def test_slurm_profile_resolves_three_cities(workflow: Path, extra_env: dict[str, str], expected: list[str]) -> None:
    shutil.copytree(ROOT / "profiles", workflow / "profiles")
    # No --snakefile: the profile must select workflow/cities.smk itself, as docs/cities.md runs it.
    output = _run(workflow, None, "--profile", "profiles/slurm", "--dry-run", extra_env=extra_env)
    for city in CITIES:
        assert f"{city}_lca" in output
    for resource in expected:
        assert resource in output
    if not extra_env:
        assert "slurm_account" not in output
        assert "slurm_partition" not in output


def _planned_rules(output: str) -> set[str]:
    """Rule names from a dry run's job stats, without the city prefix."""
    table = output.split("Job stats:", 1)[1].split("total", 1)[0]
    names = {line.split()[0] for line in table.splitlines()[3:] if line.strip()}
    return {name.removeprefix(f"{city}_") for name in names for city in CITIES if name.startswith(f"{city}_")} | {
        name for name in names if not name.startswith(tuple(f"{city}_" for city in CITIES))
    }


def _network_rules() -> set[str]:
    """Snakefile rules that reach the network: they retry on network errors or fetch through sourceledger."""
    blocks = (ROOT / "Snakefile").read_text().split("\nrule ")[1:]
    return {block.split(":", 1)[0] for block in blocks if "NETWORK_RETRIES" in block or "sourceledger=1" in block}


def test_downloads_target_holds_every_network_rule_and_nothing_else(workflow: Path) -> None:
    network = _network_rules()
    everything = _planned_rules(_run(workflow, "workflow/cities.smk", "--dry-run"))
    downloads = _planned_rules(_run(workflow, "workflow/cities.smk", "--dry-run", "downloads")) - {"downloads"}
    assert downloads <= network, downloads - network
    assert everything & network <= downloads, (everything & network) - downloads


def test_snakefile_shell_commands_use_no_module_globals() -> None:
    """A shell string formatted with a Snakefile global breaks once workflow/cities.smk imports the rule."""
    snakefile = (ROOT / "Snakefile").read_text()
    shells = re.findall(r'shell:\s*(?:#[^\n]*\n\s*)*("""[\s\S]*?"""|"[^"\n]*")', snakefile)
    globals_used = {name for shell in shells for name in re.findall(r"(?<!\{)\{([A-Z][A-Z0-9_]*)\}(?!\})", shell)}
    assert shells
    assert not globals_used, f"pass these through params: {sorted(globals_used)}"


def test_multithreaded_rules_cap_blas_threads() -> None:
    """Snakemake exports BLAS thread counts of {threads}; with as many chunk threads that oversubscribes the cores."""
    snakefile = (ROOT / "Snakefile").read_text()
    rules = dict(re.findall(r"^rule (\w+):\n([\s\S]*?)(?=^\S|\Z)", snakefile, flags=re.MULTILINE))
    # Any value but a literal 1 counts, so `threads: workflow.cores` or a config lookup cannot slip through.
    threaded = {
        name
        for name, body in rules.items()
        if any(n.strip() != "1" for n in re.findall(r"^ +threads:(.*)", body, flags=re.MULTILINE))
    }
    uncapped = {
        name
        for name in threaded
        if "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1" not in rules[name]
    }
    assert threaded >= {"thermodynamic_model", "sensitivity", "sensitivity_morris"}
    assert not uncapped
