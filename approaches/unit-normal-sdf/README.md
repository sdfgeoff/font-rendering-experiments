# Unit-normal SDF

One packed `RGB10` atlas stores a signed-distance unit normal in RG and ordinary
signed distance in B. The vector is normalized after filtering, transformed by
the transposed local screen-to-atlas Jacobian, and used to convert design
distance into screen distance.

This tests whether separating normal direction from displacement magnitude can
retain covariant SDF quality with one texture lookup. Interpolation can still
mix unrelated normals at closest-feature discontinuities.
