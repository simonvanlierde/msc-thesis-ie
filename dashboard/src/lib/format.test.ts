import { describe, expect, it } from "vitest";
import { compact, gwh, hourLabel, ktCO2, num, pct, weekLabel } from "./format";

describe("format helpers", () => {
  it("gwh converts kWh to GWh", () => {
    expect(gwh(1_146_000_000)).toBe("1,146 GWh");
  });
  it("ktCO2 converts kg to kt", () => {
    expect(ktCO2(8_355_000)).toBe("8.4 kt CO₂-eq");
  });
  it("pct guards divide-by-zero", () => {
    expect(pct(1, 0)).toBe("—");
    expect(pct(13, 100)).toBe("13%");
  });
  it("num adds thousands separators", () => {
    expect(num(59381)).toBe("59,381");
  });
  it("compact shortens, with an optional unit", () => {
    expect(compact(1_200_000)).toBe("1.2M");
    expect(compact(34_000, "m²")).toBe("34K m²");
  });
});

describe("date labels", () => {
  const months = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
  ];
  it("hourLabel drops the leading zero and keeps the clock time", () => {
    expect(hourLabel("2023-06-09T14:00", months)).toBe("9 Jun 14:00");
  });
  it("weekLabel names the year once within a year, at both ends across New Year", () => {
    expect(weekLabel(["2023-06-09T00:00", "2023-06-16T23:00"], months)).toBe("9 Jun – 16 Jun 2023");
    expect(weekLabel(["2024-12-29T00:00", "2025-01-04T23:00"], months)).toBe(
      "29 Dec 2024 – 4 Jan 2025",
    );
  });
});
