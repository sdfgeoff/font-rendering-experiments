# Packed SDF + SAT

This storage experiment puts three half-float components in one `RGB16F`
atlas: scalar SDF, high SAT component, and low SAT residual. Prefix values are
normalized to the atlas area before being split, then reconstructed in the
shader. Nominal storage is 25% below the spatial `R32F` combined atlas while
retaining one texture lookup per prefix sample.

The split retains almost exact quality: the six-font 8 px aggregate changes
from 83.751/392 to 83.760/392, and all four tiny `S` cases are bit-identical.
Accounted ordinary-workload VRAM falls from 2,302.0 to 1,788.5 KiB. GPU p50,
however, rises from 0.651 to 1.457 ms; at 8 px it rises from 0.443 to 0.766 ms.
The mixed ladder is 0.344 ms versus 0.227 ms. `RGB16F` may also be physically
padded by a driver, which portable OpenGL cannot query. This is retained as a
memory-priority trade-off and a negative throughput result.
