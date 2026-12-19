# Real BAG inputs with synthetic energy labels

`bag_2000.gpkg` contains 2,000 rows sampled from the prepared Hague building stock.
It has real BAG geometry, physical attributes and sampled Habib UHImax. It contains no EP-Online energy labels.
The integration test cycles independently through label indices 1 to 12 in BAG-ID order.
That hybrid test guards numerical changes; its total is not an estimate for the real stock.
The separate local real-stock test keeps its original reference and optional full input.

The sample includes in-use residential and office pands, selected without reading any energy-label column.
Sort the source rows by BAG ID, sample with pandas `random_state=42`, then sort the 2,000 rows by BAG ID again.
The source is `results/geodata/BAG_buildings_with_residence_data_full.gpkg`, layer `BAG_buildings_full`,
one row per BAG pand with positive heights. Rebuild it after a full pipeline run from the repository root:

```sh
uv run python -m scripts.build_bag_fixture
```

The script reads only the open dataset columns (`FIELDS` in `scripts/build_dataset_release.py`) and
rewrites `provenance.json` and the fixture's line in `SHA256SUMS`.

The script fixes the GeoPackage write timestamp, so a rebuild from the same source gives the same SHA-256.
The source hash and fixture hash are recorded in `SHA256SUMS` and `provenance.json`.

Source credit and transformations: [the dataset card](../../data/README.md#collection-and-attribution).
The combined fixture inherits CC BY-SA 4.0 from Habib UHImax; see [licence text](../../LICENSES/CC-BY-SA-4.0.txt).

`UHImax_habib_clip.tif` is a 1.7 km by 1.5 km window of the Habib UHImax raster (RD New, 5 m, nodata kept) over central The Hague.
It lets the UHI sampling tests run without the full raster. The same CC BY-SA 4.0 terms apply.
