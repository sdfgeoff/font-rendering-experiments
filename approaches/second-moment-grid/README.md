# Second-moment grid

This experiment adds one radial second-moment channel to the analytic moment
grid. Alongside area and centroid, every cell stores the exact integral of
normalized squared distance from the cell center. Mip construction propagates
the moment analytically, including child offsets and first-moment cross terms.

The shader fits a quadratic density
`a + bx·x + by·y + c·(x² + y² - 1/6)`. The four coefficients match cell area,
both first moments, and radial spread. Its integral over a rectangular pixel
intersection remains closed form, so the bounded 5×5 query needs no tree or
curve traversal.

The isotropic quadratic term can express whether energy lies near a cell's
center or perimeter, which linear density cannot. It deliberately stores only
the trace of the second-moment tensor; anisotropic curvature and multiple
oriented features would require additional channels.

## Measured result

On the 9,213-glyph DejaVu benchmark it scores 5.527 reference MAE at 1.186 ms
GPU p50 and uses 1,369.5 KiB, versus the linear moment grid at 5.798,
0.952 ms, and 1,241.5 KiB. At 8 px the pair scores 6.271/0.612 ms and
6.472/0.495 ms respectively. Across six fonts the aggregate improves from
7.904/89 to 7.713/86 MAE/maximum. It also improves the linear reconstruction
in all six focused 192–768 px magnification cases, but remains finite-resolution.
