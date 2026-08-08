# Compact flux BVH

This variant keeps edge control points and exact boundary moments in full
precision, while moving deliberately inflated node bounds to `RGBA16F`.
Quantized bounds can only cause extra traversal, not lost coverage.

It produced pixels identical to full Flux BVH across the four-font 8 px test,
192/768 px magnification, and rotation. Tiny Rubik Dirt measured 69.829 ms and
2,495.0 KiB versus 58.836 ms and 2,815.0 KiB for full nodes. Tiny DejaVu
measured 8.493 ms and 765.6 KiB versus 8.174 ms and 799.0 KiB. Texture rows use
their exact width when shorter than the hardware cap.
