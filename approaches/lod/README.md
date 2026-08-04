# Scale-aware SDF/analytic LOD

This renderer composes two existing representations across three size tiers:

1. Glyphs at or below 10 px use adaptive Slug-style coverage over the original
   TTF curves. This avoids the SDF's small-scale edge and stroke artifacts.
2. Glyphs above 10 px through 192 px use the fast 96 px continuous-outline
   `R16F` SDF.
3. Larger glyphs return to adaptive analytic coverage so atlas pixels cannot
   appear under extreme magnification.
4. A mixed layout costs at most two instanced draws. An all-normal layout costs
   one draw because the empty analytic path is skipped.
5. The tiny and extreme tiers share one analytic store and draw.

The 192 px boundary comes from the headless SDF-versus-analytic quality test.
At the boundary the measured glyph-region difference is below four mean 8-bit
alpha levels; beyond it the finite atlas is no longer used.

This is intentionally a simple LOD composition rather than a new coverage
formula. Dense 8 px text costs more than SDF because the visual-quality choice
is analytic: 2.796 ms versus 0.121 ms for 9,280 instances on the documented
test GPU. It remains comfortably within a frame budget, ordinary text retains
SDF speed, and both scale extremes use original curves. Caches are retained
across scale changes, so moving glyph IDs across a boundary can eventually
populate both stores.
