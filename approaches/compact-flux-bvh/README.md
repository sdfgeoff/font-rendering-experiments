# Compact flux BVH

This variant keeps edge control points and exact boundary moments in full
precision, while moving deliberately inflated node bounds to `RGBA16F`.
Quantized bounds can only cause extra traversal, not lost coverage.
