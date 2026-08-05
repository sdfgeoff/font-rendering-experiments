# Projective scanline strips

This renderer exercises analytic scanline strips through a conventional 3D
text pipeline. It submits one instanced bounding-box quad per glyph and applies
model, camera-view, and perspective-projection matrices in the vertex shader.
Perspective-correct interpolation carries glyph-space coordinates to the
fragment shader, which maps a 4 by 4 screen-space sample pattern back into the
curved strips.

The 16-sample footprint is intentionally separate from the faster axis-aligned
two-point Gaussian integrator. It is an initial robust transform baseline, not
the final analytic parallelogram-clipping solution. The whole workload is one
instanced draw with exactly two triangles per visible glyph.
