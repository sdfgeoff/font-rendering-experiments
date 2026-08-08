# Covariant SDF

This renderer retains the stable continuous-outline scalar `R16F` distance
atlas and its separately encoded analytic `R8` normal angle. It bilinearly
samples signed distance but takes the normal from the nearest texel, avoiding
interpolation between unrelated closest-outline features.

The shader transforms that normal by the transpose of the local
screen-to-atlas derivative Jacobian. Dividing design-space signed distance by
the transformed gradient length gives exact screen distance for a straight
edge under arbitrary affine transforms and a local approximation under
perspective.

## Measured result

Against the CPU 32× reference, a rotated similarity transform improved from
scalar SDF's 17.614/40 MAE/max to 5.284/28. A severe rotated anisotropic
transform improved from 18.083/94 to 6.125/83. This also beat the packed signed
displacement field's 7.677/108 and 9.227/118 by avoiding interpolation of full
closest-point vectors.

Across the four-font 8 px and 192 px cases, covariant SDF improved on scalar
mean error in every measured case. Three repeated DejaVu runs measured
0.214–0.229 ms median GPU time and 1,503.0 KiB versus scalar SDF's
0.157–0.177 ms and 1,247.0 KiB. Rubik Dirt measured 0.245–0.249 ms versus
0.172–0.178 ms.
