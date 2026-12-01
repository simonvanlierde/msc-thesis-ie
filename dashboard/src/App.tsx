import {
  lazy,
  type ReactNode,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Act } from "./components/Act";
import { Coda } from "./components/Coda";
import { Fork } from "./components/Fork";
import { HowItWorks } from "./components/HowItWorks";
import { NearTerm } from "./components/NearTerm";
import { PathSwitch } from "./components/PathSwitch";
import { Payoff } from "./components/Payoff";
import { TodayHero } from "./components/TodayHero";
import { ViewBoundary } from "./components/ViewBoundary";
import { type Datasets, loadDatasets } from "./lib/data";
import { getPalette } from "./lib/palette";
import { scenarioLabel } from "./lib/scenarioMeta";
import { parseScenarioParam, withScenarioParam } from "./lib/scenarioParam";
import { elecFactors } from "./lib/transform";
import type { ScenarioKey } from "./lib/types";
import { useInView } from "./lib/useInView";
import { useScrollSpy } from "./lib/useScrollSpy";
import { useTheme } from "./lib/useTheme";

// Split the heavy views (MapLibre, nivo) into their own chunks so the story and controls
// paint immediately while the maps and charts stream in. Each gets its own Suspense and
// error boundary: one shared boundary would hold the charts hostage to MapLibre's 1 MB.
const MapView = lazy(() => import("./components/MapView").then((m) => ({ default: m.MapView })));
const TemporalView = lazy(() =>
  import("./components/TemporalView").then((m) => ({ default: m.TemporalView })),
);
const LcaView = lazy(() => import("./components/LcaView").then((m) => ({ default: m.LcaView })));

function ViewFallback({ label }: { label: string }) {
  return (
    <p className="loading" role="status">
      Loading {label}…
    </p>
  );
}

/** A lazy view, fetched and mounted only once it is within about a screen of the viewport,
 *  so the page does not download MapLibre or open a WebGL context for readers who never
 *  scroll that far. */
function LazyView({ label, children }: { label: string; children: ReactNode }) {
  const [ref, near] = useInView<HTMLDivElement>("100% 0px");
  const fallback = <ViewFallback label={label} />;
  return (
    <div ref={ref}>
      <ViewBoundary label={label}>
        <Suspense fallback={fallback}>{near ? children : fallback}</Suspense>
      </ViewBoundary>
    </div>
  );
}

// Nav targets, in scroll order. Module-scoped so the id list is a stable ref for the spy.
const NAV = [
  { id: "today", label: "Now" },
  { id: "fork", label: "2050" },
  { id: "payoff", label: "Impact" },
  { id: "detail", label: "Detail" },
];
const NAV_IDS = NAV.map((n) => n.id);

/** Publish the masthead's real height as --masthead-h on the root, so sticky elements
 *  (the path switcher) clear it at any width — at phone widths the header wraps to two
 *  rows and a hard-coded offset would leave the switcher overlapping content. */
function useMastheadHeight() {
  const ref = useRef<HTMLElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const obs = new ResizeObserver(() => {
      document.documentElement.style.setProperty("--masthead-h", `${el.offsetHeight}px`);
    });
    obs.observe(el);
    return () => {
      obs.disconnect();
      document.documentElement.style.removeProperty("--masthead-h");
    };
  }, []);
  return ref;
}

/** Two-way visibility for the hero wordmark: the masthead title shows only once the
 *  wordmark has scrolled out, so the name appears to hand off into the header. */
function useHeroPassed(active: boolean) {
  const [passed, setPassed] = useState(false);
  useEffect(() => {
    if (!active || typeof IntersectionObserver === "undefined") return;
    const el = document.querySelector(".wordmark");
    if (!el) return;
    const obs = new IntersectionObserver(([e]) => setPassed(!e.isIntersecting));
    obs.observe(el);
    return () => obs.disconnect();
  }, [active]);
  return passed;
}

export function App() {
  const [data, setData] = useState<Datasets | null>(null);
  const [failed, setFailed] = useState(false);
  // Opens on the middle 2050 path so the payoff and detail land on a future, not the present —
  // the fork is pre-set, and choosing another path is the page's central interaction.
  // A shared link's ?scenario= wins over that default, so the sender's chosen path survives.
  const [scenario, setScenario] = useState<ScenarioKey>(
    () => parseScenarioParam(window.location.search) ?? "2050_M",
  );
  // Every scenario change mirrors into the URL (replaceState: no history spam), so a
  // reload or a copied link keeps the choice.
  // Announced to screen readers only after a change, never on first load.
  const [announcement, setAnnouncement] = useState("");
  const chooseScenario = useCallback((k: ScenarioKey) => {
    setScenario(k);
    setAnnouncement(`Showing ${scenarioLabel(k)}`);
    const { location, history } = window;
    history.replaceState(null, "", withScenarioParam(location.search, k) + location.hash);
  }, []);
  const [mode, toggleTheme] = useTheme();
  const palette = useMemo(() => getPalette(mode), [mode]);
  const activeSection = useScrollSpy(NAV_IDS, data !== null);
  const heroPassed = useHeroPassed(data !== null);
  const mastRef = useMastheadHeight();
  // Per-scenario: SEER and market penetration both move between the paths.
  const elec = useMemo(
    () => (data ? elecFactors(data.scenarios.scenarios[scenario].archetypes) : null),
    [data, scenario],
  );

  const ready = data !== null && !failed;
  // The sections mount only after the data arrives, so the browser's own jump to a
  // #fragment has already found nothing. Redo it once, on the first load.
  const hashScrolled = useRef(false);
  useEffect(() => {
    if (!ready || hashScrolled.current) return;
    hashScrolled.current = true;
    const raw = window.location.hash.slice(1);
    let id = raw;
    try {
      id = decodeURIComponent(raw);
    } catch {
      // A malformed escape such as a lone "%" stays as typed rather than breaking the page.
    }
    if (id) document.getElementById(id)?.scrollIntoView();
  }, [ready]);

  const load = useCallback(() => {
    setFailed(false);
    loadDatasets()
      .then(setData)
      .catch((e: unknown) => {
        // biome-ignore lint/suspicious/noConsole: the only place a load failure surfaces for debugging
        console.error("Could not load the thesis data", e);
        setFailed(true);
      });
  }, []);
  useEffect(load, [load]);

  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header ref={mastRef} className={`masthead${heroPassed ? " masthead--titled" : ""}`}>
        <div className="wrap masthead__row">
          <div className="masthead__title">
            <span className="masthead__name">Cooling for Comfort</span>
            <span className="masthead__sep" aria-hidden="true">
              ·
            </span>
            <button type="button" className="masthead__city" popoverTarget="city-pop">
              The Hague
              <span aria-hidden="true" className="masthead__caret">
                ▾
              </span>
            </button>
          </div>
          <div id="city-pop" popover="auto" className="citypop">
            <strong>The Hague only.</strong> The open model pipeline can also run for other Dutch
            municipalities using a city configuration profile (see the repository docs).
          </div>
          {ready && (
            <nav aria-label="Sections">
              {NAV.map((n) => (
                <a
                  key={n.id}
                  href={`#${n.id}`}
                  aria-current={activeSection === n.id ? "true" : undefined}
                >
                  {n.label}
                </a>
              ))}
            </nav>
          )}
          {/* The visual label names the target theme, so the accessible name is the action;
              aria-pressed would contradict a label that flips with the state. */}
          <button
            type="button"
            className="iconbtn"
            onClick={toggleTheme}
            aria-label={mode === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          >
            {mode === "dark" ? "☀ Light" : "☾ Dark"}
          </button>
        </div>
      </header>

      <div role="status" className="visually-hidden">
        {announcement}
      </div>

      <main id="main">
        <h1 className="visually-hidden">Cooling for Comfort, Warming the World</h1>
        {failed && (
          <div className="errbox wrap" role="alert">
            <p>Could not load the model results. Check your connection and try again.</p>
            <button type="button" className="iconbtn" onClick={load}>
              Try again
            </button>
          </div>
        )}
        {!(data || failed) && (
          <p className="loading wrap" role="status">
            Loading model results…
          </p>
        )}

        {ready && (
          <>
            <TodayHero data={data.scenarios} />
            <HowItWorks data={data.scenarios} />
            <NearTerm data={data.scenarios} />
            <Fork scenario={scenario} onChange={chooseScenario} />
            <Payoff
              data={data.scenarios}
              scenario={scenario}
              onChange={chooseScenario}
              palette={palette}
            />

            <Act id="detail" variant="detail" labelledBy="detail-h">
              <h2 id="detail-h">Neighbourhoods, seasons and emissions</h2>

              {/* The fork's choice, kept switchable while deep in the detail views. Unlike the
                  impact act, the map and LCA show one scenario at a time down here, so Today
                  and 2030 are selectable too. */}
              <PathSwitch
                name="detail-path"
                scenario={scenario}
                onChange={chooseScenario}
                keys={data.scenarios.meta.scenario_order}
                label="Scenario"
              />

              <LazyView label="the map">
                <MapView
                  buurten={data.buurten}
                  scenario={scenario}
                  palette={palette}
                  onRetry={load}
                />
              </LazyView>
              <LazyView label="the profiles">
                {elec && (
                  <TemporalView
                    temporal={data.temporal}
                    scenario={scenario}
                    elec={elec}
                    palette={palette}
                  />
                )}
              </LazyView>
              <LazyView label="the impact charts">
                <LcaView data={data.scenarios} scenario={scenario} palette={palette} />
              </LazyView>
            </Act>

            <Coda data={data.scenarios} scenario={scenario} />

            <footer className="colophon wrap">
              <p>
                Built from my MSc Industrial Ecology model of The Hague's building stock (Leiden
                University &amp; TU Delft): Dutch building register (BAG), hourly heat-balance
                model, and life-cycle assessment.{" "}
                <a href="https://repository.tudelft.nl/record/uuid:32222863-536f-464a-b8c6-6c2283a7249a">
                  2024 thesis
                </a>{" "}
                · <a href="https://doi.org/10.5281/zenodo.8344580">2024 dataset (Zenodo)</a> ·{" "}
                <a href="https://github.com/simonvanlierde/msc-thesis-ie">Model code (GitHub)</a>.
              </p>
              <p>
                By{" "}
                <a href="https://simonvanlierde.com" rel="me">
                  Simon van Lierde
                </a>
                , 2024–2026 ·{" "}
                <a href={`${import.meta.env.BASE_URL}accessibility.html`}>Accessibility</a> ·{" "}
                <a href={`${import.meta.env.BASE_URL}accessibility.html#privacy`}>Privacy</a>
              </p>
            </footer>
          </>
        )}
      </main>
    </>
  );
}
