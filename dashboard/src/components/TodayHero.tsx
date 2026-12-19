import { useState } from "react";
import { gwh, ktCO2, num, pct } from "../lib/format";
import { officeHeadline } from "../lib/transform";
import type { ScenariosData } from "../lib/types";
import { Act } from "./Act";
import { NUMBERS_MOVED_ID } from "./NumbersMoved";

interface Props {
  data: ScenariosData;
}

// Rough-scale anchors for the comparisons. Coarse by design: they answer
// "how much is a GWh or kt?", not an accounting question.
const HOUSEHOLD_KWH = 2500; // average Dutch household electricity use per year (CBS)
const CAR_KG_CO2 = 2000; // average Dutch petrol car: ~12,000 km/yr at ~170 g CO2/km
const MODELLED_RESIDENTS = 467832; // residential population in the SQ model stock

/** Split a formatted quantity ("527.2 GWh") into its number and unit, so the unit can be set smaller. */
const split = (q: string) => {
  const i = q.indexOf(" ");
  return { value: q.slice(0, i), unit: q.slice(i + 1) };
};

interface Tile {
  id: string;
  value: string;
  unit: string;
  label: string;
  more: string;
}

/** The thesis title lockup. Static, so the loading and error states show it too. */
export function Wordmark() {
  return (
    <p className="wordmark">
      <span>Cooling for Comfort,</span>
      <span className="wordmark__warm">Warming the World</span>
    </p>
  );
}

/** Act 1: the present-day (SQ) baseline. Framed around the main finding:
 *  a small office stock causes most of the city's cooling emissions. */
export function TodayHero({ data }: Props) {
  const s = data.scenarios.SQ;
  const h = officeHeadline(s.archetypes);
  // Optional: a cached scenarios.json from before the view may lack it.
  const thesis = data.numbers_moved?.[0];
  const [open, setOpen] = useState<string | null>(null);

  const demandIntensity = s.totals.E_cooling_kWh / s.totals.floor_area_m2;
  const elecHouseholds = s.totals.electricity_kWh / HOUSEHOLD_KWH;
  const cars = s.totals.GHG_emissions_total_kgCO2eq / CAR_KG_CO2;
  const ghgPerResident = s.totals.GHG_emissions_total_kgCO2eq / MODELLED_RESIDENTS;

  const tiles: Tile[] = [
    {
      id: "demand",
      ...split(gwh(s.totals.E_cooling_kWh)),
      label: "Cooling demand / year",
      more: `Total heat The Hague's buildings would need to remove to stay below 25 °C (about ${num(demandIntensity, 0)} kWh per m² of floor area across the city). Offices alone account for ${pct(h.demandShare, 1, 0)} of it. Because most homes have no active cooling, over half of this demand goes unmet.`,
    },
    {
      id: "electricity",
      ...split(gwh(s.totals.electricity_kWh)),
      label: "Electricity for cooling / year",
      more: `Electricity drawn by the cooling equipment installed today: roughly the annual electricity use of ${num(Math.round(elecHouseholds / 1000) * 1000)} Dutch households. Demand clusters on the hottest afternoons, adding peak load to a constrained grid.`,
    },
    {
      id: "ghg",
      ...split(ktCO2(s.totals.GHG_emissions_total_kgCO2eq)),
      label: "Life-cycle emissions / year",
      more: `Greenhouse gases across the full life cycle of cooling: generating electricity (81%), refrigerant leaks (15%), and making and scrapping the machines (3%). That equals the yearly exhaust of about ${num(Math.round(cars / 1000) * 1000)} petrol cars, or ~${num(ghgPerResident, 0)} kg CO₂-eq per modelled resident.`,
    },
    {
      id: "unmet",
      value: "63%",
      unit: "",
      label: "Of cooling demand goes unmet",
      more: "In the model's baseline, about 85% of Hague homes have no active cooling, so 503 GWh of heat stays indoors as discomfort, strongest in dense central neighbourhoods where the urban heat island peaks. As home cooling spreads, that unmet demand turns into electricity use and emissions.",
    },
  ];

  return (
    <Act id="today" variant="today" labelledBy="today-h">
      <Wordmark />
      <h2 id="today-h" className="visually-hidden">
        Cooling in The Hague today
      </h2>
      <p className="hero__headline">
        Offices make up <em>{pct(h.areaShare, 1, 0)}</em> of the floor area but cause{" "}
        <em>{pct(h.ghgShare, 1, 0)}</em> of The Hague's cooling emissions.
      </p>
      <p className="lede">
        The Hague needs {num(s.totals.E_cooling_kWh / 1e6, 0)} GWh of cooling a year; 63% goes unmet
        because most homes have no active cooling, leaving offices to dominate today's emissions.
      </p>
      <p className="hero__cue">
        <a href="#fork">
          Choose a path to 2050 <span aria-hidden="true">↓</span>
        </a>
      </p>
      <p className="note hero__now">
        Baseline: 2025 building register, 2021–2025 KNMI weather, 2025 Dutch grid (262 g
        CO₂-eq/kWh), and cooling shares from a 2021 TNO survey.
        {thesis && (
          <>
            {" "}
            Demand is{" "}
            {pct(Math.abs(s.totals.E_cooling_kWh - thesis.E_cooling_kWh), thesis.E_cooling_kWh)}{" "}
            {s.totals.E_cooling_kWh < thesis.E_cooling_kWh ? "below" : "above"} the 2024 thesis:{" "}
            <a href={`#${NUMBERS_MOVED_ID}`}>how the numbers moved</a>.
          </>
        )}
      </p>

      <div className="tiles">
        {tiles.map((t) => {
          const isOpen = open === t.id;
          const moreId = `tile-${t.id}-more`;
          // The explainer sits outside the button, so the button's name stays the number.
          return (
            <div key={t.id} className="tile">
              <button
                type="button"
                className="tile__btn"
                aria-expanded={isOpen}
                aria-controls={moreId}
                onClick={() => setOpen(isOpen ? null : t.id)}
              >
                <span className="tile__value">
                  {t.value}
                  {t.unit && " "}
                  <span className="tile__unit">{t.unit}</span>
                </span>
                <span className="tile__label">{t.label}</span>
                <span className="tile__hint">
                  {isOpen ? "Show less" : "How much is that?"}{" "}
                  <span aria-hidden="true">{isOpen ? "▴" : "▾"}</span>
                </span>
              </button>
              <p id={moreId} className="tile__more" hidden={!isOpen}>
                {t.more}
              </p>
            </div>
          );
        })}
      </div>
    </Act>
  );
}
