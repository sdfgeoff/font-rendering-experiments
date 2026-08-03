# Cell-seeded analytic coverage

This is the new experimental method in the comparison. It retains the exact TTF quadratic outline used by the Slug renderer while using a different object-space acceleration structure.

## Encoding

1. Each unique glyph outline is stored once as 32-byte line/quadratic records.
2. The glyph bounding box is divided into a 4×4 grid.
3. Each cell stores the exact non-zero winding at its center and a compact list of nearby curve indices.
4. Each glyph instance stores only its screen/local rectangles, scale, cell offset, and bounds.

All data is resolution-independent. Text scaling never rebuilds an atlas or outline.

## Shader

1. Select the cell containing the fragment.
2. Start with that cell's precomputed winding.
3. Transport the winding from the cell center to the fragment by analytically intersecting the short path with local lines/quadratics.
4. Solve the quadratic closest-point cubic and evaluate edge distance only for the same local list.
5. Convert signed distance to one-pixel coverage.

An interior or exterior cell with no nearby boundary does no curve solving. Boundary fragments inspect only the candidates assigned to their 4×4 cell; the Slug baseline instead integrates crossings from horizontal and vertical bands.

## Trade-offs

1. The cell table and index lists consume more VRAM than raw outlines alone, but remain independent of pixel size and character repetition.
2. Four cells per axis is deliberately simple. A later benchmark can tune or make this adaptive.
3. TrueType line and quadratic outlines are analytic. CFF cubic outlines currently share the documented quadratic-subdivision fallback.
4. The local lists include neighboring-cell margins so antialiasing and the seed-to-fragment path remain valid just outside the glyph bounds.

The off-screen test compares its output against the full-outline analytic renderer, validates holes, and bounds mean alpha disagreement.
