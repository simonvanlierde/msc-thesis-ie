import { type GeoJSONSource, MapLibreMap, NavigationControl, setWorkerUrl } from "maplibre-gl";
// `?worker&url` and not `?url`: the worker imports a sibling shared chunk, and only the worker
// form makes Vite bundle that graph. With `?url` the file is copied verbatim, its import 404s,
// and the worker dies silently — no tiles are ever parsed, so the map never fires `load`.
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";
import { type KeyboardEvent, useEffect, useMemo, useRef, useState } from "react";
import "maplibre-gl/dist/maplibre-gl.css";
import { attachTooltip, firstSymbolId, loadStyle, plainStyle } from "../lib/basemap";
import {
  binIndex,
  legendRows,
  type MapMetric,
  metricValue,
  quantileBreaks,
} from "../lib/choropleth";
import { num } from "../lib/format";
import { bbox } from "../lib/geo";
import type { Palette } from "../lib/palette";
import { scenarioLabel } from "../lib/scenarioMeta";
import type { BuurtCollection, ScenarioKey } from "../lib/types";
import { useInView } from "../lib/useInView";
import { Legend } from "./Legend";
import { RetryNote } from "./RetryNote";
import { Segmented } from "./Segmented";
import { TableScroll } from "./TableScroll";
import { ValueStrip } from "./ValueStrip";

// v6 loads its worker from a separate file at runtime and bundlers cannot rewrite that URL, so
// every bundler-based app must point maplibre at it before the first map is built.
setWorkerUrl(new URL(workerUrl, document.baseURI).href);

interface Props {
  /** Null while loading or after a failed load. */
  buurten: BuurtCollection | null;
  failed: boolean;
  retrying: boolean;
  scenario: ScenarioKey;
  palette: Palette;
  onRetry: () => void;
}

const METRIC_LABEL: Record<MapMetric, string> = {
  intensity: "Cooling intensity (kWh per m² floor area)",
  total: "Total cooling demand (GWh)",
};
const METRIC_UNIT: Record<MapMetric, string> = { intensity: "kWh/m²", total: "GWh" };
const METRIC_OPTIONS: { value: MapMetric; label: string }[] = [
  { value: "intensity", label: "Intensity (per m²)" },
  { value: "total", label: "Total (GWh)" },
];
const fmt1 = (n: number) => num(n, 1);

export function MapView({ buurten, failed, retrying, scenario, palette, onRetry }: Props) {
  const [metric, setMetric] = useState<MapMetric>("intensity");
  const [query, setQuery] = useState("");
  const [selectedCode, setSelectedCode] = useState<string | null>(null);
  const [noMatch, setNoMatch] = useState(false);
  const searchInput = useRef<HTMLInputElement>(null);
  const container = useRef<HTMLDivElement>(null);
  const map = useRef<MapLibreMap | null>(null);
  const [styleVersion, setStyleVersion] = useState(0);

  const sortedBuurten = useMemo(
    () =>
      buurten
        ? [...buurten.features].sort((a, b) =>
            a.properties.buurtnaam.localeCompare(b.properties.buurtnaam, "nl"),
          )
        : [],
    [buurten],
  );
  const selectedFeature = useMemo(
    () => sortedBuurten.find((f) => f.properties.buurtcode === selectedCode) ?? null,
    [sortedBuurten, selectedCode],
  );
  const selectedValue = selectedFeature
    ? metricValue(selectedFeature.properties, scenario, metric)
    : null;

  const selectBuurt = (code: string | null) => {
    setSelectedCode(code);
    const m = map.current;
    if (!(m && buurten)) return;
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
    if (!code) {
      m.fitBounds(bbox(buurten), { padding: 20, animate: !reduced });
      return;
    }
    const target = buurten.features.find((f) => f.properties.buurtcode === code);
    if (target) {
      m.fitBounds(bbox({ ...buurten, features: [target] }), {
        padding: 80,
        maxZoom: 14,
        animate: !reduced,
      });
    }
  };

  const handleQueryChange = (value: string) => {
    setQuery(value);
    setNoMatch(false);
    const norm = value.trim().toLowerCase();
    if (!norm) {
      selectBuurt(null);
      return;
    }
    const exact = sortedBuurten.find((f) => f.properties.buurtnaam.toLowerCase() === norm);
    if (exact) selectBuurt(exact.properties.buurtcode);
  };

  const handleSearchKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key !== "Enter") return;
    const norm = query.trim().toLowerCase();
    if (!norm) return;
    const match =
      sortedBuurten.find((f) => f.properties.buurtnaam.toLowerCase() === norm) ??
      sortedBuurten.find((f) => f.properties.buurtnaam.toLowerCase().includes(norm));
    if (match) {
      setQuery(match.properties.buurtnaam);
      selectBuurt(match.properties.buurtcode);
    } else {
      selectBuurt(null);
    }
    setNoMatch(!match);
  };

  // Latest palette + basemap flag for the style.load handler, which outlives the render
  // that created it.
  const pal = useRef(palette);
  pal.current = palette;
  const hasBasemap = useRef(false);
  // The CARTO basemap is the page's only third-party request, so it waits until the map
  // section is within about a screen of the viewport. The plain local style shows until then.
  const [section, near] = useInView<HTMLElement>("100% 0px");

  // Compute per-feature value + colour + the legend for the current scenario/metric/theme.
  // Class breaks pool every scenario's values, so the colour scale holds still when the
  // scenario switches and the maps compare directly.
  const view = useMemo(() => {
    if (!buurten) return null;
    const allScenarios = buurten.metadata.scenarios as ScenarioKey[];
    const pooled = buurten.features.flatMap((f) =>
      allScenarios
        .map((s) => metricValue(f.properties, s, metric))
        .filter((v): v is number => v !== null),
    );
    const values = buurten.features
      .map((f) => metricValue(f.properties, scenario, metric))
      .filter((v): v is number => v !== null);
    const breaks = quantileBreaks(pooled, palette.sequential.length);
    const features = buurten.features.map((f) => {
      const v = metricValue(f.properties, scenario, metric);
      const color = v === null ? palette.grid : palette.sequential[binIndex(v, breaks)];
      return { ...f, properties: { ...f.properties, __v: v ?? -1, __c: color } };
    });
    const fc = { ...buurten, features } as unknown as GeoJSON.FeatureCollection;
    return { fc, values, breaks, legend: legendRows(breaks, palette.sequential, fmt1) };
  }, [buurten, scenario, metric, palette]);

  // Create the map immediately so theme changes can cancel obsolete style requests.
  useEffect(() => {
    if (!(container.current && buurten)) return;
    const m = new MapLibreMap({
      container: container.current,
      style: plainStyle(pal.current),
      // CARTO attribution becomes available when its style replaces the plain fallback.
      attributionControl: { compact: true },
      dragRotate: false,
      // One finger or a plain wheel scrolls the page; the map needs two fingers or Ctrl/Cmd.
      cooperativeGestures: true,
      // lets the WebGL canvas appear in screenshots (maplibre v5 nests this option)
      canvasContextAttributes: { preserveDrawingBuffer: true },
    });
    m.addControl(new NavigationControl({ showCompass: false }), "top-right");
    m.fitBounds(bbox(buurten), { padding: 20, animate: false });

    // Fires on first load and again after every setStyle, which drops our layers.
    m.on("style.load", () => {
      m.addSource("buurten", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });
      m.addLayer(
        {
          id: "fill",
          type: "fill",
          source: "buurten",
          // semi-transparent over a basemap so the streets underneath still read
          paint: {
            "fill-color": ["get", "__c"],
            "fill-opacity": hasBasemap.current ? 0.72 : 0.9,
          },
        },
        firstSymbolId(m), // under the place labels
      );
      m.addLayer(
        {
          id: "outline",
          type: "line",
          source: "buurten",
          paint: { "line-color": pal.current.baseline, "line-width": 0.5 },
        },
        firstSymbolId(m),
      );
      m.addLayer(
        {
          id: "selected-outline",
          type: "line",
          source: "buurten",
          filter: ["==", ["get", "buurtcode"], ""],
          paint: { "line-color": pal.current.textPrimary, "line-width": 2.5 },
        },
        firstSymbolId(m),
      );
      setStyleVersion((version) => version + 1);
    });

    attachTooltip(m, "fill", (f) => [
      String(f.properties.buurtnaam),
      Number(f.properties.__v) < 0 ? "no data" : fmt1(Number(f.properties.__v)),
    ]);

    map.current = m;

    return () => {
      map.current?.remove();
      map.current = null;
    };
  }, [buurten]);

  // One owner for initial and subsequent style requests; the current theme always wins.
  useEffect(() => {
    const m = map.current;
    if (!(m && buurten && near)) return;
    let cancelled = false;
    container.current?.removeAttribute("data-map-idle");
    loadStyle(palette).then(({ style, basemap }) => {
      if (cancelled || map.current !== m) return;
      hasBasemap.current = basemap;
      m.setStyle(style); // style.load re-adds the source and layers
      // The placeholder's idle event must not mark a pending basemap as finished.
      m.once("idle", () => {
        if (!cancelled && map.current === m) container.current?.setAttribute("data-map-idle", "");
      });
    });
    return () => {
      cancelled = true;
    };
  }, [palette, buurten, near]);

  // Every style replacement recreates the source, even if the view data stays the same.
  useEffect(() => {
    const m = map.current;
    if (!(m && view && styleVersion)) return;
    (m.getSource("buurten") as GeoJSONSource | undefined)?.setData(view.fc);
  }, [view, styleVersion]);

  useEffect(() => {
    const m = map.current;
    if (!(m && styleVersion && m.getLayer("selected-outline"))) return;
    m.setFilter("selected-outline", ["==", ["get", "buurtcode"], selectedCode ?? ""]);
  }, [selectedCode, styleVersion]);

  return (
    <section id="map" aria-labelledby="map-h" ref={section}>
      <h3 id="map-h" tabIndex={-1}>
        Where cooling is needed <span className="h-scenario">· {scenarioLabel(scenario)}</span>
      </h3>
      <p className="lede">
        Cooling demand across The Hague's {buurten && `${buurten.features.length} `}neighbourhoods.
      </p>

      <div className="viewctl viewctl--map">
        <Segmented
          name="mapmetric"
          legend="Shown on map"
          options={METRIC_OPTIONS}
          value={metric}
          onChange={setMetric}
        />
        {buurten && (
          <div className="mapsearch">
            <label htmlFor="buurt-search">Find a neighbourhood</label>
            <div className="mapsearch__row">
              <input
                id="buurt-search"
                ref={searchInput}
                type="search"
                list="buurt-options"
                placeholder="e.g. Schildersbuurt-Noord"
                value={query}
                onChange={(e) => handleQueryChange(e.target.value)}
                onKeyDown={handleSearchKeyDown}
              />
              <datalist id="buurt-options">
                {sortedBuurten.map((f) => (
                  <option key={f.properties.buurtcode} value={f.properties.buurtnaam} />
                ))}
              </datalist>
            </div>
          </div>
        )}
        <div className={selectedFeature || noMatch ? "mapsearch__result" : "visually-hidden"}>
          <span role="status">
            {selectedFeature && (
              <>
                <strong>{selectedFeature.properties.buurtnaam}:</strong>{" "}
                {selectedValue === null
                  ? "No data"
                  : `${fmt1(selectedValue)} ${METRIC_UNIT[metric]}`}
              </>
            )}
            {noMatch && "No matching neighbourhood."}
          </span>
          {selectedFeature && (
            <button
              type="button"
              className="iconbtn"
              onClick={() => {
                setQuery("");
                selectBuurt(null);
                searchInput.current?.focus();
              }}
            >
              Reset view
            </button>
          )}
        </div>
      </div>

      {buurten && scenario !== "SQ" && (
        <p className="scope-note map__scope">
          The map applies future climate and comfort assumptions to today's buildings. Citywide
          totals also account for more new homes and fewer older offices.
        </p>
      )}

      {buurten && view ? (
        <figure className="figure">
          {/* biome-ignore lint/a11y/useSemanticElements: a slippy map is not a fieldset; group labels the interactive region */}
          <div
            className="map"
            ref={container}
            role="group"
            aria-label={`${scenarioLabel(scenario)}: interactive choropleth map of ${METRIC_LABEL[metric]} across The Hague neighbourhoods. A data table of all neighbourhoods follows.`}
          />
          <Legend items={view.legend} title={METRIC_LABEL[metric]} />
          <ValueStrip
            values={view.values}
            breaks={view.breaks}
            fmt={fmt1}
            unit={METRIC_UNIT[metric]}
            scenario={scenarioLabel(scenario)}
          />
          <figcaption>
            {palette.mode === "dark" ? "Lighter" : "Darker"} shades show higher values. All
            scenarios use the same scale. Each tick marks a neighbourhood, and taller ticks mark
            colour breaks.
          </figcaption>
        </figure>
      ) : (
        <RetryNote
          loadingText="Loading neighbourhood data…"
          failed={failed}
          retrying={retrying}
          message="Could not load neighbourhood data. You can still use the charts."
          onRetry={onRetry}
          focusTarget="#map-h"
        />
      )}
      {buurten && view && <BuurtTable fc={buurten} scenario={scenario} metric={metric} />}
    </section>
  );
}

function BuurtTable({
  fc,
  scenario,
  metric,
}: {
  fc: BuurtCollection;
  scenario: ScenarioKey;
  metric: MapMetric;
}) {
  const rows = fc.features
    .map((f) => ({
      code: f.properties.buurtcode,
      name: f.properties.buurtnaam,
      v: metricValue(f.properties, scenario, metric),
    }))
    .sort((a, b) => (b.v ?? -Infinity) - (a.v ?? -Infinity));
  return (
    <details className="datatable">
      <summary>Data table: all neighbourhoods</summary>
      <TableScroll label="Neighbourhood data">
        <table>
          <caption>
            {METRIC_LABEL[metric]} · {scenarioLabel(scenario)}
          </caption>
          <thead>
            <tr>
              <th scope="col">Neighbourhood</th>
              <th scope="col">{METRIC_UNIT[metric]}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.code}>
                <td>{r.name}</td>
                <td>{r.v === null ? "No data" : num(r.v, 1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
    </details>
  );
}
