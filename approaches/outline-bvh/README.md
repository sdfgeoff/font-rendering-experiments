# Outline BVH

This experiment retains direct outline evaluation but stores each glyph's
segments in a stackless bounding-volume hierarchy. A fragment traverses only
nodes whose bounds can improve its current closest distance or cross its
winding ray.

It remains atlas-free, resolution-independent, and one draw. Unlike fixed
bands or grids, the same hierarchy accelerates both distance and winding and
does not depend on a chosen source resolution.
