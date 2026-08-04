# Scale-aware SDF/analytic LOD

This renderer composes two existing representations per positioned glyph:

1. Glyphs at or below 192 px use the fast 96 px continuous-outline `R16F` SDF.
2. Larger glyphs use adaptive Slug-style bands over the original TTF curves.
3. A mixed layout costs at most two instanced draws. An all-normal layout costs
   one draw because the empty analytic path is skipped.
4. Each backing cache is populated only with glyph IDs routed to that path.

The 192 px boundary comes from the headless SDF-versus-analytic quality test.
At the boundary the measured glyph-region difference is below four mean 8-bit
alpha levels; beyond it the finite atlas is no longer used.

This is intentionally a simple LOD composition rather than a new coverage
formula. It trades more VRAM and construction time than a single analytic
representation for near-SDF ordinary performance and original-curve accuracy
at extreme zoom. Caches are retained across scale changes, so repeatedly moving
the same glyph IDs across the boundary can eventually populate both stores.
