# Cell-seeded axial coverage

This experiment keeps CSAC's 4×4 object-space cell grid, exact center winding,
and local curve lists. It replaces the exact closest-point cubic solve with
analytic horizontal and vertical pixel-coverage integrals.

The fragment shader transports the cell-center winding to the fragment, finds
only curve crossings inside the pixel, and integrates the resulting winding
intervals along both axes. It retains original TrueType quadratics at every
scale while testing whether CSAC's acceleration can be paired with cheaper
coverage mathematics.

On the standard 9,280-instance workload it builds in 0.937 ms and occupies
163.5 KiB, but renders in 16.387 ms p50. That is slower than cell-seeded
analytic coverage at 15.749 ms and Slug bands at 10.170 ms. Its whole-frame
alpha MAE against Slug is 4.305/255. The implementation is retained as a
negative result: compact acceleration data cannot offset doing two analytic
integrals for every covered fragment.
