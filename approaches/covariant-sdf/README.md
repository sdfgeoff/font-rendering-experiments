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
