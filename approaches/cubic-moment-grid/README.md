# Cubic-moment grid

This experiment stores every Cartesian area moment through total degree three:
area, two first moments, three symmetric second moments, and four symmetric
third moments. All are integrated exactly from original TTF lines and
quadratics and propagated analytically through the 64×64 mip hierarchy.

The shader reconstructs the complete ten-term cubic density in a centered
orthogonal Legendre basis. Its integral over each rectangular pixel/cell
intersection is closed form, so fragment work remains a bounded 5×5 query and
does not evaluate outline curves.

Three normalized textures carry `RGB8 + RGB8 + RGBA8`, or ten bytes per cell.
This tests whether higher-order local volumetric information can close the
magnification gap without returning to per-pixel BREP evaluation.

## Result

On the standard DejaVu workload, the cubic grid improves glyph-region MAE from
the full quadratic grid's 5.316 to 4.695. At 8 px it improves 6.034 to 5.642;
GPU p50 rises from 0.655 to 0.956 ms and total allocation from 1,625.5 to
2,137.4 KiB. Across six varied 8 px fonts it scores 7.329/77 aggregate
MAE/maximum, narrowly better than the full-moment grid's 7.453/82 and the
sampled SAT's 7.431/76.

The extra order is not a universal improvement. At 192–768 px, its focused
edge MAE is 4.426–11.131 versus the quadratic grid's 3.071–6.833. A cubic fit
to a discontinuous binary shape can ring inside a base cell; clamping the final
area cannot restore the lost local shape. The approach remains useful as a
measured quality/throughput point for minified text, while the lower-order full
moment grid is the safer all-scale approximation.
