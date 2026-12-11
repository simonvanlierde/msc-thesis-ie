// Number formatting for a mixed audience: compact, human units, no raw kWh strings.

/** Cooling energy: kWh -> GWh with one decimal (city totals are ~1000 GWh). */
export function gwh(kwh: number): string {
  return `${(kwh / 1e6).toLocaleString("en", { maximumFractionDigits: 1 })} GWh`;
}

/** GHG: kg CO2-eq -> kt CO2-eq. */
export function ktCO2(kg: number): string {
  return `${(kg / 1e6).toLocaleString("en", { maximumFractionDigits: 1 })} kt CO₂-eq`;
}

/** Compact SI-ish number with a unit, e.g. 1.2M, 34k. */
export function compact(n: number, unit = ""): string {
  const s = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(
    n,
  );
  return unit ? `${s} ${unit}` : s;
}

/** Percentage of a whole, rounded to the given precision. */
export function pct(part: number, whole: number, digits = 0): string {
  if (whole === 0) return "—";
  return `${((part / whole) * 100).toFixed(digits)}%`;
}

/** Plain number with thousands separators. */
export function num(n: number, digits = 0): string {
  return n.toLocaleString("en", { maximumFractionDigits: digits });
}

/** "2023-06-09T14:00" → "9 Jun 14:00" (unique per hour, so it can be nivo's point x). */
export function hourLabel(iso: string, months: string[]): string {
  return `${Number(iso.slice(8, 10))} ${months[Number(iso.slice(5, 7)) - 1]} ${iso.slice(11, 16)}`;
}

/** "9 Jun – 16 Jun 2023" from the heatwave's first and last ISO hours. Each end carries
 *  its own month (and year, when the week spans New Year). */
export function weekLabel(dates: string[], months: string[]): string {
  const first = dates[0];
  const last = dates[dates.length - 1];
  const day = (iso: string) => `${Number(iso.slice(8, 10))} ${months[Number(iso.slice(5, 7)) - 1]}`;
  const sameYear = first.slice(0, 4) === last.slice(0, 4);
  return `${day(first)}${sameYear ? "" : ` ${first.slice(0, 4)}`} – ${day(last)} ${last.slice(0, 4)}`;
}
