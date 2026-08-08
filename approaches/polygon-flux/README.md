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
`S` measured 0.409/1. Three tiny DejaVu runs took 22.962–22.978 ms and 953.5
KiB, versus 5.538–5.544 ms and 873.5 KiB for original-curve flux. Rubik Dirt
was effectively tied at 144.217–144.638 ms and used slightly less memory than
original flux, but its 15–16 ms build was slower.
