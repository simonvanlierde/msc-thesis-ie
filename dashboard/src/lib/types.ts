// Shapes of the JSON produced by dashboard/scripts/*.py. Kept in sync by hand —
// the build scripts are the source of truth.

export type ScenarioKey = "SQ" | "2030" | "2050_L" | "2050_M" | "2050_H";

export interface GhgStages {
  production_phase: number;
  electricity: number;
  refrigerant_leaks: number;
  EoL_phase: number;
}

export interface Archetype {
  building_type: string;
  energy_class: string;
  use: "Residential" | "Office";
  age: "New" | "Old";
  form: "Highrise" | "Lowrise";
  floor_area_m2: number;
  E_cooling_kWh: number;
  P_peak_kW: number;
  electricity_kWh: number;
  ghg: GhgStages;
  GHG_emissions_total_kgCO2eq: number;
  ADP_kgSbeq: number;
  CSI_kgSieq: number;
}

export interface ScenarioTotals {
  floor_area_m2: number;
  E_cooling_kWh: number;
  electricity_kWh: number;
  GHG_emissions_total_kgCO2eq: number;
  ADP_kgSbeq: number;
  CSI_kgSieq: number;
}

export interface Scenario {
  label: string;
  totals: ScenarioTotals;
  lca_by_stage: GhgStages;
  archetypes: Archetype[];
}

export interface ScenariosData {
  meta: {
    source: string;
    ghg_stages: Record<keyof GhgStages, string>;
    categories: Record<string, { label: string; unit: string }>;
    scenario_order: ScenarioKey[];
    /** Modelled share of home and office floor area (labelled, in-use buildings). */
    coverage_floor_area_share: number;
    /** The city's highest hour of summed SQ cooling demand, kW. */
    coincident_peak_kW: number;
  };
  scenarios: Record<ScenarioKey, Scenario>;
  /** SQ city totals after each change since the 2024 thesis, oldest first: the thesis
   *  results, then the rows of docs/methods.md "How the numbers moved since v1.1.0". Optional
   *  because a browser may pair the new page with a cached scenarios.json from before it. */
  numbers_moved?: NumbersMovedStep[];
}

export interface NumbersMovedStep extends Omit<ScenarioTotals, "CSI_kgSieq"> {
  /** The change as the methods table names it. */
  step: string;
  /** The change in plain words, as the page shows it. */
  label: string;
  /** Its pull request, the methods page or the thesis. */
  href: string;
}

export interface TemporalData {
  meta: {
    source: string;
    weather_years: string;
    sample_buildings: number;
    validation: string;
    units: { diurnal: string; monthly: string; heatwave: string };
  };
  hour_of_day: number[];
  months: string[];
  seasons: string[];
  uses: string[];
  /** Present-day (SQ) profiles, kept top-level for the OG-image build. */
  diurnal_by_season: Record<string, Record<string, number[]>>;
  monthly: Record<string, number[]>;
  /** The heatwave covers the seven consecutive days with the most modelled cooling energy
   *  in each scenario. Dates are local ISO hours. */
  by_scenario: Record<
    ScenarioKey,
    {
      monthly: Record<string, number[]>;
      heatwave: { dates: string[]; series: Record<string, number[]> };
    }
  >;
}

export type BuurtProps = {
  buurtcode: string;
  buurtnaam: string;
} & Record<string, number | string>;

export interface BuurtCollection {
  type: "FeatureCollection";
  metadata: { source: string; scenarios: string[]; note: string };
  features: Array<{
    type: "Feature";
    properties: BuurtProps;
    geometry: GeoJSON.Geometry;
  }>;
}
