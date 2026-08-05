# Random-access strip cells

This experiment renders one bounding-box quad per glyph. An 8 by 8 object-space grid maps each
fragment to a short program: the indices of analytic scanline strips that can affect that cell.
The fragment shader evaluates those original quadratic boundaries and produces the complete glyph
coverage in one invocation.

The layout is inspired by Nehab and Hoppe's
[Random-Access Rendering of General Vector Graphics](https://www.microsoft.com/en-us/research/publication/random-access-rendering-of-general-vector-graphics/),
but the cell programs here contain scanline-strip indices rather than general drawing commands.
Unlike the geometry-per-strip renderer, glyph instances use normal source-over blending, so
overlapping translucent edges are composited once per glyph.
