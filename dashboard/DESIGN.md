# Design

Tokens and rules live in `src/index.css` (top of file); `src/lib/palette.ts` mirrors the hexes for
MapLibre and nivo.

## Colour

One rule: magenta is keyboard focus and appears nowhere in the data; blue is ink, links and
anything interactive; warm is the office series against residential blue (Okabe-Ito, colourblind
safe). Each token is one `light-dark()` declaration; the inline script in `index.html` stamps
`data-theme` before first paint.

## Type

Newsreader (editorial serif) for the wordmark, section titles and the headline only, never for
figures. Public Sans for everything else, including stat values. Both are self-hosted woff2.

## Layout

- `.wrap`: 1160 px max width, 1.25rem side padding. Everything, footer included, sits on it.
- Prose measure: 72ch (`.lede`, `.scope-note`, `.note`, `.chain__b`).
- Scroll acts (`Act.tsx`): tinted bands, cool to neutral to the chosen path's colour. The
  scenario echo in a section title (`.h-scenario`) says which path a detail view shows; captions
  do not repeat it.
- Section order: Now, 2030, the 2050 fork, impact, detail, then the model chain and the coda. The
  method comes after the story so a phone reader reaches the fork within two screens; the hero
  links to it.
- Phone (below 700 px): the masthead is one row of section links and an icon-only theme button
  (no title); only the chosen fork card lists its assumptions; the model chain drops its spine
  and runs prose at full width. `e2e/layout.spec.ts` holds the budget at 390 x 844: fork top
  under two screens, masthead <= 56 px, fork <= 700 px, page <= 7,500 px.

## Components

Stat tiles (value with a smaller unit, expandable explainer), the model chain, the path switcher
(sticky below the masthead, whose height is published as `--masthead-h`), segmented controls,
`datatable` disclosures (one of them, "How the numbers moved", opens when a link targets
`#numbers-moved`), the neighbourhood map with a value strip, nivo line charts, stacked
life-cycle rows.

## Motion

Reveal on scroll and bar-grow only; both are disabled under `prefers-reduced-motion`.

## Checks

`pnpm check` (typecheck, biome, unit tests with coverage, build) and `pnpm test:e2e` (axe in both
themes, detail views, map theming), on Node 26.
