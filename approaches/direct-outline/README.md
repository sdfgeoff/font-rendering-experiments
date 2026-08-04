# Direct outline

This experiment stores the original TTF line and quadratic segments in one
`RGBA32F` texture. Each glyph instance is a bounding-box quad. Its fragment
shader evaluates every segment directly to obtain winding and distance, so the
representation has no atlas resolution or tessellation tolerance.

The renderer deliberately starts as a brute-force baseline. It uses one draw
call and compact, reusable outline data, but fragment cost grows with both the
glyph's screen area and segment count. Measurements and the retain/reject
decision are recorded in the root `RESULTS.md`.
