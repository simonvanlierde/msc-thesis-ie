import { num, pct } from "../lib/format";
import type { ScenariosData } from "../lib/types";
import { Act } from "./Act";

interface Step {
  title: string;
  body: string;
  /** The step's one number, pulled out of the prose so the chain scans visually. */
  fig: string;
  figCap: string;
  /** What this step hands to the next one — the quantity flowing down the chain. */
  flow?: string;
}

/** The model chain, told as the six steps the thesis actually computes, in order.
 *  Static figures quoted here are model inputs (data/input/parameters/); the flow
 *  quantities between steps are computed live from scenarios.json in the component. */
function buildSteps(d: ScenariosData): Step[] {
  const t = d.scenarios.SQ.totals;
  const ghg = d.scenarios.SQ.lca_by_stage;
  const ghgTotal = t.GHG_emissions_total_kgCO2eq;
  return [
    {
      title: "Heat builds up indoors",
      body: "Sun through windows, warm outdoor air, people, and appliances add heat to every building. The model tracks this hour by hour; any heat that pushes a building above its comfort limit (25 °C today) becomes cooling demand. Dense urban streets stay warmer than rural areas (the urban heat island). Using a 5 m air-temperature map of The Hague (Habib et al., 2025), each building gets a local extra-heat ceiling (typically +2.9 to +4.3 °C, up to +5.7 °C), strongest on calm, clear nights.",
      fig: "+3.7 °C",
      figCap: "median urban heat island ceiling across Hague buildings (calm, clear nights)",
      flow: `${num(t.E_cooling_kWh / 1e6, 0)} GWh of cooling demand a year`,
    },
    {
      title: "Passive measures and active cooling",
      body: "Shading, ventilation, and building fabric avoid or release part of the heat without machinery. The rest requires active cooling, split across six technologies: portable ACs, split units, chillers, and air-, ground-, and water-source heat pumps.",
      fig: "6",
      figCap: "active cooling technologies in the model",
      flow: "cooling demand split across technologies",
    },
    {
      title: "Cooling uses electricity",
      body: "Each machine moves several units of heat per unit of electricity it draws. The model divides cooling demand by each technology's seasonal efficiency (SEER), which improves in every future scenario.",
      fig: "2.5–7.5",
      figCap: "units of heat removed per unit of electricity today (SEER)",
      flow: "demand ÷ efficiency",
    },
    {
      title: "Only cooled buildings draw power",
      body: "Most homes have no active cooling. The model multiplies electricity demand by the share of floor area with installed equipment, per building type, to estimate what the city actually draws from the grid.",
      fig: "15%",
      figCap: "of residential floor area has cooling today, vs 73% of office floor area",
      flow: `${num(t.electricity_kWh / 1e6, 0)} GWh of electricity drawn a year`,
    },
    {
      title: "Electricity produces emissions",
      body: "Generating that electricity emits greenhouse gases. How clean the grid becomes is the largest lever between the 2050 paths. This page tracks climate impact; the thesis also assessed material and resource depletion.",
      fig: pct(ghg.electricity, ghgTotal, 0),
      figCap: "of today's cooling emissions come from grid electricity",
      flow: `${num(ghg.electricity / 1e6, 1)} kt CO₂-eq from the grid`,
    },
    {
      title: "Equipment and refrigerants add more",
      body: `Manufacturing, installing, and disposing of machines adds embodied emissions, and refrigerant leaks add another ${pct(ghg.refrigerant_leaks, ghgTotal, 0)} of today's total. Equipment capacity is sized to cover 98% of cooling hours each year, leaving the hottest 2% of hours uncapped.`,
      fig: "98%",
      figCap: "of hours installed cooling capacity is sized to cover",
    },
  ];
}

/** The model chain from indoor heat to climate impact: six numbered steps with the
 *  quantity passing between steps, ending in the baseline emissions total. */
export function HowItWorks({ data }: { data: ScenariosData }) {
  const steps = buildSteps(data);
  const ghgTotal = data.scenarios.SQ.totals.GHG_emissions_total_kgCO2eq;
  return (
    <Act id="model" variant="near" labelledBy="model-h">
      <h2 id="model-h">From heat to impact, in six steps</h2>
      <p className="lede">
        Every number on this page comes from one calculation chain, run hour by hour for ~64,000
        buildings in The Hague.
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
            {s.flow && (
              <p className="chain__flow">
                <span aria-hidden="true">↓</span> {s.flow}
              </p>
            )}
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
