# Polygon-union flux integration

This approach first resolves the TTF's nonzero fill with a high-precision Lyon
tessellation. It discards every shared interior triangle edge and retains only
the directed polygon boundary of the filled union. The edge-flux shader then
maps those lines into the derivative-defined unit pixel and integrates clamped
horizontal span against `dy` in closed form.

The preprocessing step prevents overlapping same-direction contours from being
counted repeatedly. Compared with triangle-area integration, no interior
geometry remains on the GPU; compared with original-curve edge flux, the
boundary has correct filled-region topology but more line segments and finite
tessellation accuracy.

At 8 px, four-font CPU-32x edge MAE ranged from 0.125 to 2.788; a rotated 32 px
`S` measured 0.409/1. A dedicated straight-edge shader measured 18.486 ms and
831.0 KiB on tiny DejaVu, versus 5.534 ms for original-curve flux. Rubik Dirt
measured 106.648 ms and 1,423.0 KiB versus 144.984 ms and 1,439.0 KiB for
original flux, though its 19 ms build was slower.
