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
import { RetryButton, RetryNote } from "./components/RetryNote";
import { TodayHero, Wordmark } from "./components/TodayHero";
import { ViewBoundary } from "./components/ViewBoundary";
import { loadBuurten, loadScenarios, loadTemporal } from "./lib/data";
import { REPO_URL, THESIS_URL } from "./lib/links";
import { getPalette, type Palette } from "./lib/palette";
import { scenarioLabel } from "./lib/scenarioMeta";
import { parseScenarioParam, withScenarioParam } from "./lib/scenarioParam";
import { elecFactors } from "./lib/transform";
import type { ScenarioKey, ScenariosData, TemporalData } from "./lib/types";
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

/** A dataset loaded on its own, with its own failure and retry. Only scenarios gate the
 *  first render; a failed map or profile download stays inside that view. */
interface Dataset<T> {
  data: T | null;
  failed: boolean;
  /** A load is in flight: the first one, or a retry. */
  loading: boolean;
  retry: () => void;
}

function useDataset<T>(load: () => Promise<T>): Dataset<T> {
  const [state, setState] = useState<{ data: T | null; failed: boolean; loading: boolean }>({
    data: null,
    failed: false,
    loading: true,
  });
  const [attempt, setAttempt] = useState(0);
  // biome-ignore lint/correctness/useExhaustiveDependencies: attempt is the retry trigger
  useEffect(() => {
    let current = true; // a superseded load (a retry, StrictMode's second run) is ignored
    setState((s) => ({ ...s, loading: true }));
    load()
      .then((data) => current && setState({ data, failed: false, loading: false }))
      .catch((e: unknown) => {
        if (!current) return;
        // biome-ignore lint/suspicious/noConsole: the only place a load failure surfaces for debugging
        console.error("Could not load the thesis data", e);
        setState((s) => ({ ...s, failed: true, loading: false }));
      });
    return () => {
      current = false;
    };
  }, [load, attempt]);
  const retry = useCallback(() => setAttempt((a) => a + 1), []);
  return { ...state, retry };
}

/** The page-wide failure: the title, what went wrong, one action, and the way to the
 *  thesis and code, which do not depend on this page. */
function PageError({ message, action }: { message: string; action: ReactNode }) {
  return (
    <div className="errbox wrap" role="alert">
      <Wordmark />
      <p>{message}</p>
      {action}
      <p>
        Read the <a href={THESIS_URL}>2024 thesis</a> or the{" "}
        <a href={REPO_URL}>model code on GitHub</a>.
      </p>
    </div>
  );
}

/** The profiles view. Derives its electricity factors here, under the view's boundary, so a
 *  scenario missing from scenarios.json breaks this view, not the page. */
function Profiles({
  data,
  temporal,
  scenario,
  palette,
}: {
  data: ScenariosData;
  temporal: Dataset<TemporalData>;
  scenario: ScenarioKey;
  palette: Palette;
}) {
  // Per-scenario: SEER and market penetration both move between the paths.
  const elec = useMemo(() => elecFactors(data.scenarios[scenario].archetypes), [data, scenario]);
  if (!temporal.data)
    return (
      <RetryNote
        loadingText="Loading the profiles…"
        failed={temporal.failed}
        retrying={temporal.loading}
        message="Could not load the profiles."
        onRetry={temporal.retry}
        focusTarget="#when-h"
      />
    );
  return (
    <TemporalView temporal={temporal.data} scenario={scenario} elec={elec} palette={palette} />
  );
}

/** A lazy view, fetched and mounted only once it is within about a screen of the viewport,
 *  so the page does not download MapLibre or open a WebGL context for readers who never
 *  scroll that far. While it loads, CSS holds its final height (`.lazyview--<name>`), so a
 *  link to #model or #coda below it does not slide away as the views mount. */
function LazyView({ name, label, children }: { name: string; label: string; children: ReactNode }) {
  const [ref, near] = useInView<HTMLDivElement>("100% 0px");
  const fallback = <ViewFallback label={label} />;
  return (
    <div ref={ref} className={`lazyview lazyview--${name}`}>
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
  { id: "model", label: "Model" },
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
  const scenarios = useDataset(loadScenarios);
  const temporal = useDataset(loadTemporal);
  const buurten = useDataset(loadBuurten);
  const data = scenarios.data;
  const failed = scenarios.failed && !data;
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
  const ready = data !== null;
  const activeSection = useScrollSpy(NAV_IDS, ready);
  const heroPassed = useHeroPassed(ready);
  const mastRef = useMastheadHeight();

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
          {/* One end group, so the theme button ends the row with or without the links. */}
          <div className="masthead__end">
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
              <span aria-hidden="true">{mode === "dark" ? "☀" : "☾"}</span>
              <span className="iconbtn__label">{mode === "dark" ? " Light" : " Dark"}</span>
            </button>
          </div>
        </div>
      </header>

      <div role="status" className="visually-hidden">
        {announcement}
      </div>

      <main id="main" tabIndex={-1}>
        <h1 className="visually-hidden">Cooling for Comfort, Warming the World</h1>
        {failed && (
          <PageError
            message="The model results did not load."
            action={
              <RetryButton
                retrying={scenarios.loading}
                onRetry={scenarios.retry}
                focusTarget="#main"
              />
            }
          />
        )}
        {!(data || failed) && (
          <div className="loading wrap">
            <Wordmark />
            <p role="status">Loading model results…</p>
          </div>
        )}

        {ready && (
          <ViewBoundary
            label="the page"
            fallback={
              <PageError
                message="Could not show the page."
                action={
                  <button
                    type="button"
                    className="iconbtn"
                    onClick={() => window.location.reload()}
                  >
                    Reload
                  </button>
                }
              />
            }
          >
            <TodayHero data={data} />
            <NearTerm data={data} />
            <Fork scenario={scenario} onChange={chooseScenario} />
            <Payoff data={data} scenario={scenario} onChange={chooseScenario} palette={palette} />

            <Act id="detail" variant="detail" labelledBy="detail-h">
              <h2 id="detail-h">Neighbourhoods, seasons and emissions</h2>

              {/* The fork's choice, kept switchable while deep in the detail views. Unlike the
                  impact act, the map and LCA show one scenario at a time down here, so Today
                  and 2030 are selectable too. */}
              <PathSwitch
                name="detail-path"
                scenario={scenario}
                onChange={chooseScenario}
                keys={data.meta.scenario_order}
                label="Scenario"
              />

              <LazyView name="map" label="the map">
                <MapView
                  buurten={buurten.data}
                  failed={buurten.failed}
                  retrying={buurten.loading}
                  scenario={scenario}
                  palette={palette}
                  onRetry={buurten.retry}
                />
              </LazyView>
              <LazyView name="profiles" label="the profiles">
                <Profiles data={data} temporal={temporal} scenario={scenario} palette={palette} />
              </LazyView>
              <LazyView name="impact" label="the impact charts">
                <LcaView data={data} scenario={scenario} palette={palette} />
              </LazyView>
            </Act>

            {/* The method sits after the story: the phone reader reaches the 2050 choice first,
                the researcher finds the model chain before the close. */}
            <HowItWorks data={data} />

            <Coda scenario={scenario} />

            <footer className="colophon wrap">
              <p>
                Built from my MSc Industrial Ecology model of The Hague's building stock (Leiden
                University &amp; TU Delft): Dutch building register (BAG), hourly heat-balance
                model, and life-cycle assessment. The results cover The Hague only; the pipeline can
                also run for other Dutch municipalities. <a href={THESIS_URL}>2024 thesis</a> ·{" "}
                <a href="https://doi.org/10.5281/zenodo.8344580">2024 dataset (Zenodo)</a> ·{" "}
                <a href={REPO_URL}>Model code (GitHub)</a>.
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
          </ViewBoundary>
        )}
      </main>
    </>
  );
}
