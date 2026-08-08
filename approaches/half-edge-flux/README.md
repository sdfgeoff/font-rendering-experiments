# Half-precision edge flux

This renderer runs the original analytic edge-flux shader while storing the two
texels for each line or quadratic segment in `RGBA16F` rather than `RGBA32F`.
It tests whether outline bandwidth and VRAM can be halved without losing useful
pixel-area accuracy.

Across the four 8 px corpus glyphs it matched full precision exactly against
the CPU-32x reference. Rotated 32 px edge MAE changed from 0.235 to 0.282;
192 px changed from 0.797 to 1.127. Tiny Rubik Dirt used 1,209.5 KiB instead of
1,561.5 KiB and measured 143.623–144.022 ms instead of 144.833 ms. The ordinary
DejaVu workload is dominated by its instance stream, so it saves only 6.3 KiB
overall and has effectively identical 5.541 ms GPU time.
