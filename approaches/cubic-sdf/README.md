# Cubic reconstructed SDF

This experiment keeps the baseline 96 px continuous-outline `R16F` signed
distance atlas, but replaces bilinear interpolation with separable cubic
B-spline reconstruction over a 4×4 texel neighborhood. Positive adjacent
weights collapse through hardware bilinear interpolation, reducing the filter
from sixteen scalar fetches to four filtered fetches.

The representation uses no additional VRAM and retains one draw. Its purpose
is to isolate whether scalar SDF magnification error comes primarily from the
finite texel grid or from bilinear reconstruction.
