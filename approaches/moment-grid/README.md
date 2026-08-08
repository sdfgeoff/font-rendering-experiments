# Analytic moment grid

This renderer stores each glyph in one layer of a 64×64 `RGB8` texture array.
Every cell is built from exact TTF contour integrals and contains covered area
plus the covered region's local x/y centroid. Successive 32×32 through 1×1
levels aggregate those zeroth and first moments exactly rather than filtering a
raster image.

The fragment shader chooses the coarsest level whose cells are at least as
large as the derivative-sized pixel footprint. That footprint intersects at
most four cells. Each cell reconstructs a linear density matching its area and
centroid, and the shader integrates the density over the intersection in
closed form. Work is therefore fixed and independent of outline complexity.

Unlike an SDF, the representation models interior energy directly. Unlike an
SAT or tree, it needs neither prefix subtraction nor variable traversal. Its
finite 64×64 base grid loses curvature under extreme magnification, making
this an experiment in compressed volumetric reconstruction rather than an
exact outline renderer.

The selected level keeps cells between one quarter and one half of the larger
footprint dimension, so an axis-aligned query touches no more than a fixed 5×5
neighbourhood. On the release 8 px benchmark this scores 6.472 MAE in 0.503 ms
using 1,119.0 KiB. The moment tree scores 6.029/2.311 ms/1,823.0 KiB and dense
SAT scores 14.296/0.132 ms/4,963.5 KiB. Across the six-font tiny corpus, the
grid's 7.904/89 aggregate MAE/maximum stays close to moment tree at 7.595/82
and SAT at 7.431/76.

On the normal 9,213-glyph workload, the grid reaches 5.798 MAE in 0.954 ms.
That is essentially exact-strip quality (5.825) at about one ninth of its
8.722 ms GPU time, though the 64×64 base remains a finite magnification limit.
In the focused 192–768 px tests its edge MAE ranges from 8.983 to 16.902 and
beats scalar SDF in all six sans-glyph cases, but exact strips remain clearly
better at extreme zoom because they retain the original curves.
