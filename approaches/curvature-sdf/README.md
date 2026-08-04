# Curvature-corrected SDF

This experimental approach uses the same `R16F` distance and `R8` analytic
gradient-direction textures as gradient SDF. The fragment shader samples the
four neighboring gradient directions to estimate the local gradient Jacobian,
then adds the second-order Taylor term to reconstructed distance.

It adds no stored data or draw calls relative to gradient SDF, but performs
five direction fetches and more arithmetic per fragment. The experiment is
retained as a reproducible negative result: finite differences across nearest
feature changes make the curvature estimate noisy, so it is both slower and
less accurate than first-order gradient reconstruction.
