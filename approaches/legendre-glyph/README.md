# Legendre glyph

This experiment projects exact 64 by 64 cell coverage onto the complete tensor
product of shifted Legendre polynomials through degree twelve. Orthogonality
gives 169 real coefficients. X modes are packed four at a time into 52
`RGBA16F` texels (416 bytes per unique glyph), cutting the shader to 52 fetches
with three full `dot` products and one scalar tail per y mode. The GPU evaluates
closed-form polynomial antiderivatives at each edge of the derivative-derived
pixel rectangle, so every coefficient contributes its average energy over the
full pixel rather than a point sample.

The representation is a global volumetric approximation: query cost and
storage do not depend on outline complexity, and it requires neither distance
thresholds nor trigonometric functions. Its expected failure mode is polynomial
ringing near discontinuous glyph boundaries, especially under magnification.

## Result

Degree twelve is consistently cheaper than the Fourier experiment on the test
Radeon: dense 16 px text takes 0.923 ms GPU p50 versus 2.42 ms, and dense 8 px
text takes 0.425 ms versus 1.13 ms. Total ordinary allocation remains close at
867.2 versus 873.4 KiB because the shared instance stream dominates. A
separable tensor projection makes construction slightly faster too, at 14.1
versus 16.4 ms in the latest tiny-text run.

Accuracy does not win the equal-storage comparison. Across six fonts at 8 px,
Legendre totals 18.164 MAE / 209 maximum-alpha sum versus Fourier's
13.464 / 203. It is competitive on ordinary Latin and Dancing Script, but the
degree-twelve global basis under-resolves the dense CJK sample (9.799 MAE), and
ringing expands the nonzero fringe. This establishes a useful result: real
orthogonal polynomials provide cheaper analytically filtered energy than
Fourier modes, but allocate degrees of freedom poorly for complex glyph edges.

Half precision is effectively lossless at this degree. Relative to the packed
`RGBA32F` control, it changes six-font corpus MAE from 18.127 to 18.164, rotated
48 px MAE from 34.145 to 34.120, and the six 192--768 px A/S edge scores by at
most 0.032. GPU time is unchanged while the coefficient payload is halved.
