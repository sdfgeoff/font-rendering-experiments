# Legendre glyph

This experiment projects exact 64 by 64 cell coverage onto shifted Legendre
polynomials with total degree at most seventeen. The triangular truncation
stores 171 real coefficients: it reaches degree seventeen along either axis
while omitting expensive high-x/high-y corner modes. Packed four at a time,
the ragged rows fit exactly into 50 `RGBA16F` texels (400 bytes per unique
glyph) and require 50 fetches. The GPU evaluates closed-form polynomial
antiderivatives at each edge of the derivative-derived pixel rectangle, so
every coefficient contributes its average energy over the full pixel rather
than a point sample.

The representation is a global volumetric approximation: query cost and
storage do not depend on outline complexity, and it requires neither distance
thresholds nor trigonometric functions. Its expected failure mode is polynomial
ringing near discontinuous glyph boundaries, especially under magnification.

## Result

The triangular basis is consistently cheaper than the Fourier experiment on
the test Radeon: dense 16 px text takes 1.13 ms GPU p50 versus 2.45 ms, and
dense 8 px text takes 0.497 ms versus 1.13 ms. Total ordinary allocation is
866.9 versus 873.4 KiB. A separable projection keeps construction comparable;
the most recent tiny workload measured 12.6 versus 17.7 ms.

Accuracy does not win the equal-storage comparison. Across six fonts at 8 px,
Legendre totals 15.896 MAE / 207 maximum-alpha sum versus Fourier's
13.464 / 203. Rotated 48 px `S` scores 30.026 / 138 versus Fourier's
30.638 / 105. It remains a global approximation and ringing expands the
nonzero fringe, but triangular allocation is materially better than the
same-storage 13 by 13 tensor basis, which scored 18.164 corpus MAE and 34.120
rotated MAE while rendering only 0.21 ms faster.

The triangular representation was also measured directly in both precisions.
Relative to `RGBA32F`, half precision changed six-font corpus MAE by 0.016,
rotated 48 px MAE by 0.021, and six 192--768 px A/S edge scores by at most
0.014. It therefore retains half-float storage while spending its unchanged
payload on higher one-axis degrees.
