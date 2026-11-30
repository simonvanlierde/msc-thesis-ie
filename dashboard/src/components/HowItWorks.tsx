import { num, pct } from "../lib/format";
import type { ScenariosData } from "../lib/types";
import { Act } from "./Act";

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
      body: "An hourly heat balance turns any heat above 25 °C into cooling demand, including a 5 m urban heat island ceiling per building (Habib et al., 2025; mostly +2.9 to +4.3 °C on calm, clear nights).",
      fig: "+3.7 °C",
      figCap: "median urban heat island ceiling across Hague buildings",
    },
    {
      title: "Passive measures and active cooling",
      body: "Shading, ventilation, and building fabric avoid part of the heat passively; six active cooling technologies handle the rest.",
      fig: "6",
      figCap: "active cooling technologies in the model",
    },
    {
      title: "Cooling uses electricity",
      body: "Cooling demand is divided by each technology's seasonal efficiency (SEER), which improves in every future scenario.",
      fig: "2.5–7.5",
      figCap: "units of heat removed per unit of electricity today (SEER)",
    },
    {
      title: "Only cooled buildings draw power",
      body: "Electricity demand is scaled by the share of floor area with installed cooling, per building type.",
      fig: "15%",
      figCap: "of residential floor area has cooling today, vs 73% of offices",
    },
    {
      title: "Electricity produces emissions",
      body: "Grid cleanliness is the largest lever between 2050 paths. This page tracks climate impact; the thesis also assessed resource depletion.",
      fig: pct(ghg.electricity, ghgTotal, 0),
      figCap: "of today's cooling emissions come from grid electricity",
    },
    {
      title: "Equipment and refrigerants add more",
      body: `Making and scrapping machines plus refrigerant leaks (${pct(ghg.refrigerant_leaks, ghgTotal, 0)} today) add embodied emissions. Equipment is sized to cover 98% of cooling hours.`,
      fig: "98%",
      figCap: "of cooling hours installed capacity covers",
    },
  ];
}

/** The model chain from indoor heat to climate impact: six numbered steps ending in
 *  the baseline emissions total. */
export function HowItWorks({ data }: { data: ScenariosData }) {
  const steps = buildSteps(data);
  const ghgTotal = data.scenarios.SQ.totals.GHG_emissions_total_kgCO2eq;
  return (
    <Act id="model" variant="near" labelledBy="model-h">
      <h2 id="model-h">From heat to impact, in six steps</h2>
      <p className="lede">
        Every number on this page comes from one hourly calculation across ~64,000 buildings in The
        Hague.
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

      <p className="chain__result">
        <strong>{num(ghgTotal / 1e6, 1)} kt CO₂-eq a year</strong>
        today's life-cycle cooling emissions, the baseline for every chart below
      </p>

      <p className="note steps__note">
        Full equations, validation, and sensitivity analyses: chapter 3 of the 2024 thesis (link in
        the footer).
      </p>
    </Act>
  );
}
