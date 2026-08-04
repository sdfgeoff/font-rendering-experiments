# Cubic reconstructed SDF

This experiment keeps the baseline 96 px continuous-outline `R16F` signed
distance atlas, but replaces bilinear interpolation with separable cubic
B-spline reconstruction over a 4×4 texel neighborhood. Positive adjacent
weights collapse through hardware bilinear interpolation, reducing the filter
from sixteen scalar fetches to four filtered fetches.

The shader first takes one conservative coefficient probe. Fragments securely
outside the encoded edge band return transparent or opaque immediately; only
the transition region pays for cubic reconstruction. Both paths read the same
atlas in one draw.

The CPU first solves a separable tridiagonal system so the stored values are
B-spline coefficients rather than raw distance samples. This makes the smooth
filter interpolate the original signed-distance values at texel centers instead
of blurring the zero contour. The filtering reduction follows the construction
in [GPU Gems 2, Chapter 20](https://developer.nvidia.com/gpugems/gpugems2/part-iii-high-quality-rendering/chapter-20-fast-third-order-texture-filtering).

The representation uses no additional VRAM and retains one draw. Its purpose
is to isolate whether scalar SDF magnification error comes primarily from the
finite texel grid or from bilinear reconstruction.
