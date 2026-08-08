# Compact flux BVH

This variant keeps edge control points and exact boundary moments in full
precision, while moving deliberately inflated node bounds to `RGBA16F`.
Quantized bounds can only cause extra traversal, not lost coverage.

It produced pixels identical to full Flux BVH across the four-font 8 px test,
192/768 px magnification, and rotation. Tiny Rubik Dirt measured 70.472 ms and
2,617.5 KiB versus 60.645 ms and 2,937.5 KiB for full nodes. Tiny DejaVu
measured 8.649 ms and 897.5 KiB versus 8.310 ms and 921.5 KiB.
