import { pct } from "../lib/format";
import { REPO_URL, THESIS_URL } from "../lib/links";
import type { ScenariosData } from "../lib/types";
import { Act } from "./Act";
import { NumbersMoved } from "./NumbersMoved";

const METHODS_URL = `${REPO_URL}/blob/main/docs/methods.md`;

interface Step {
  title: string;
  body: string;
  /** The step's one number, pulled out of the prose so the chain scans visually. */
  fig: string;
  figCap: string;
}

/** The model chain, told as the six steps the thesis actually computes, in order. */
function buildSteps(d: ScenariosData): Step[] {
  const t = d.scenarios.SQ.totals;
  const ghg = d.scenarios.SQ.lca_by_stage;
  const ghgTotal = t.GHG_emissions_total_kgCO2eq;
  return [
    {
      title: "Heat builds up indoors",
      body: "An hourly heat balance turns any heat above 25 °C into cooling demand, with a 5 m urban heat island ceiling per building (Habib et al., 2025; mostly +2.9 to +4.3 °C on calm, clear nights).",
      fig: "+3.7 °C",
      figCap: "median urban heat island ceiling across Hague buildings",
    },
    {
      title: "Passive measures and active cooling",
      body: "Shading, ventilation, and building fabric avoid part of the heat passively; active cooling handles the rest.",
      fig: "6",
      figCap: "active cooling technologies in the model",
    },
    {
      title: "Cooling uses electricity",
      body: "Demand is divided by each technology's seasonal efficiency, which improves in all future scenarios.",
      fig: "2.5–7.5",
      figCap: "units of heat removed per unit of electricity today (SEER)",
    },
    {
      title: "Only cooled buildings draw power",
      body: "Only cooled floor area counts, per building type.",
      fig: "15%",
      figCap: "of residential floor area has cooling today, vs 76% of offices",
    },
    {
      title: "Electricity produces emissions",
      body: "Grid cleanliness is the largest lever between 2050 paths. This page tracks climate impact; the thesis also assessed resource depletion.",
      fig: pct(ghg.electricity, ghgTotal, 0),
      figCap: "of today's cooling emissions come from grid electricity",
    },
    {
      title: "Equipment and refrigerants add more",
      body: `Making and scrapping machines plus refrigerant leaks (${pct(ghg.refrigerant_leaks, ghgTotal, 0)} today) add embodied emissions.`,
      fig: "98%",
      figCap: "of cooling hours the equipment is sized for",
    },
  ];
}

/** The model chain from indoor heat to climate impact: six numbered steps. The baseline
 *  emissions total they end in is the hero's tile, so it is not repeated here. */
export function HowItWorks({ data }: { data: ScenariosData }) {
  const steps = buildSteps(data);
  return (
    <Act id="model" variant="detail" labelledBy="model-h">
      <h2 id="model-h">How the model works</h2>
      <p className="lede">
        Every number on this page comes from one hourly calculation across ~63,000 buildings in The
        Hague. Equations and inputs are on <a href={METHODS_URL}>the methods page</a>; validation
        and sensitivity analyses are in chapter 3 of the <a href={THESIS_URL}>2024 thesis</a>.
      </p>

      <ol className="chain">
        {steps.map((s, i) => (
          <li key={s.title} className="chain__step">
            <span className="chain__n" aria-hidden="true">
              {i + 1}
            </span>
            <div className="chain__text">
              <h3 className="chain__t">{s.title}</h3>
              <p className="chain__b">{s.body}</p>
            </div>
            <p className="chain__fig">
              <strong>{s.fig}</strong>
              <span>{s.figCap}</span>
            </p>
          </li>
        ))}
      </ol>
      {data.numbers_moved && <NumbersMoved steps={data.numbers_moved} />}
    </Act>
  );
}
