# Unit-normal SDF

One packed `RGB8` atlas stores a signed-distance unit normal in RG and ordinary
signed distance in B. The vector is normalized after filtering, transformed by
the transposed local screen-to-atlas Jacobian, and used to convert design
distance into screen distance.

This tests whether separating normal direction from displacement magnitude can
retain covariant SDF quality with one texture lookup. Interpolation can still
mix unrelated normals at closest-feature discontinuities.

## Measured result

Against the CPU 32× reference, rotated similarity-transform MAE/max was
6.147/28 and a severe rotated anisotropic transform measured 6.068/49. The
two-texture covariant SDF measured 5.284/28 and 6.125/83, so packed interpolated
normals greatly reduced the anisotropic worst-pixel error.

Three repeated DejaVu runs measured 0.171–0.184 ms median GPU time and 1,503.0
KiB, close to scalar SDF's 0.155–0.176 ms and 1,247.0 KiB. The two-texture
covariant version used the same memory but measured 0.214–0.217 ms. RGB10 was
also tested: it improved magnified mean error by roughly 1–3 levels but raised
storage to 1,759.0 KiB, so RGB8 is retained.
