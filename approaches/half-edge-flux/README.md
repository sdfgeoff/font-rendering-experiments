# Half-precision edge flux

This renderer runs the original analytic edge-flux shader while storing the two
texels for each line or quadratic segment in `RGBA16F` rather than `RGBA32F`.
It tests whether outline bandwidth and VRAM can be halved without losing useful
pixel-area accuracy.
