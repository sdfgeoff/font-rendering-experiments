# Analytic Haar area tree

This experiment stores glyph interior energy in a sparse quadtree. Every child
cell contains its analytically integrated average coverage; only cells crossed
by the original TTF line or quadratic boundary allocate descendants. The
construction is the adaptive Haar representation described by Manson and
Schaefer's *Wavelet Rasterization*, encoded as child scaling coefficients for
cheap random access.

The fragment shader selects a tree depth from screen-space derivatives and
bilinearly reconstructs four dyadic cell averages. Empty and full regions stop
at coarse levels, while boundary queries descend to at most 256×256 cells. It
is a single area representation rather than a distance field, and is intended
to test whether analytic multiresolution energy can retain the minification
quality of a SAT with substantially less storage.

The current prototype has finite 256-cell magnification detail and approximates
rotated footprints in glyph space. Those limitations are deliberate first-pass
measurements; exact curve residuals in boundary leaves are a separate planned
experiment.

## Current result

For the release 1440×900 DejaVu Sans workload, 33,720 nodes occupy 1,401.5 KiB
including instances. At 8 px the renderer costs 0.404 ms with 15.268 reference
MAE, compared with the SAT at 0.129 ms, 4,963.5 KiB, and 14.296 MAE. At 16 px
it costs 0.909 ms with 13.036 MAE, versus the SAT at 0.185 ms, 4,963.5 KiB, and
10.729 MAE. The six-font 8 px corpus scores 23.574/285 aggregate MAE/maximum,
beating the coverage pyramid's 26.920/289.

This follows [Manson and Schaefer, *Wavelet
Rasterization*](https://people.engr.tamu.edu/schaefer/research/wavelet_rasterization.pdf).
