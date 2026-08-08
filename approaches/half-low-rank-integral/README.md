# Half low-rank integral

This variant stores the rank-eight separable prefix factors in two `RGBA16F`
texture arrays instead of `RGBA32F`. It uses the identical factorization and
eight-read shader, halving coefficient allocation from 4,160 to 2,080 bytes per
unique glyph.

The experiment specifically tests cancellation: small pixel footprints
subtract nearby prefix values, which can discard significant low bits before
the x/y differences are multiplied.

## Result

Half precision does not measurably harm the six-font 8 px corpus: it scores
8.904/88 aggregate MAE/maximum versus `RGBA32F`'s 8.956/89. It reduces dense
8 px GPU p50 from 0.203 to 0.115 ms and ordinary p50 from 0.470 to 0.214 ms.
Total ordinary allocation falls from 832.5 to 783.7 KiB; factor storage itself
is exactly halved, but the common 96-byte instance stream dominates this dense
workload. Construction remains roughly 25 ms because factorization is
unchanged.

The result makes `RGBA16F` the preferred storage for this experiment. Its
magnification and rotated-footprint limits remain those of the rank-eight
representation, not of quantization.
