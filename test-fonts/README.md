# Test font corpus

This directory contains unmodified, redistributable fonts selected to expose
different renderer failure modes. In particular, the decorative fonts stress
CSAC's fixed 4×4 cells: rough or winding outlines can put many curves into one
cell and make the local candidate list approach the full outline size.

| File | Category | Rendering stress | Suggested text |
|---|---|---|---|
| `DejaVuSans.ttf` | General sans; current benchmark font | Baseline Latin, Arabic, compounds, ligatures, holes | `Hamburgefontsiv Åßﬁ العربية` |
| `DejaVuSerif-Italic.ttf` | Serif italic | Thin serifs, diagonal extrema, overlaps, compound accents | `Affinities fjord Åg Q@` |
| `DancingScript[wght].ttf` | Variable flowing script | Long winding quadratics, joins, swashes, variable-font input | `Wavy minimum affinity` |
| `RubikDirt-Regular.ttf` | Rough decorative display | Large numbers of jagged, closely spaced contour details | `ROUGH EDGES 08 @` |
| `UnifrakturCook-Bold.ttf` | Dense blackletter | Sharp corners, narrow counters, elaborate internal strokes | `Hamburgefontsiv 1488` |
| `ipag.ttf` | Japanese Gothic | Large glyph set and complex CJK glyphs with many strokes | `日本語 鬱 龍` |

## Reproducible headless run

Pass any file as the benchmark's first argument. The benchmark creates only a
windowless OpenGL pbuffer.

```sh
cargo run --release -p text-render-lab --bin benchmark -- test-fonts/RubikDirt-Regular.ttf
```

The interactive comparison application also accepts a font path or a dropped
font file, but it opens a normal application window and is not used by the
automated test suite.

## Observed CSAC stress

The corpus was run through the release pbuffer benchmark on the AMD Renoir test
GPU. The workload is Latin Lorem Ipsum, so the IPA Gothic row validates the
file and its Latin subset; the existing pixel test separately exercises `語`.

| Font | Segments in workload | Average cell candidates | Maximum | CSAC GPU p50 |
|---|---:|---:|---:|---:|
| DejaVu Sans | 404 | 5.7 | 14 | 5.649 ms |
| DejaVu Serif Italic | 501 | 6.8 | 18 | 7.220 ms |
| Dancing Script | 1,021 | 13.2 | 39 | 15.484 ms |
| UnifrakturCook | 525 | 8.0 | 19 | 8.954 ms |
| IPA Gothic | 336 | 5.5 | 15 | 5.208 ms |
| **Rubik Dirt** | **22,032** | **245.4** | **1,111** | **162.055 ms** |

This confirms the expected weakness: a fixed 4×4 grid does not bound work for
high-frequency decorative outlines. Rubik Dirt makes candidate lists roughly
43 times larger on average than DejaVu Sans. It is now the primary adversarial
font for experimenting with adaptive grids or hierarchical acceleration.

The corrected continuous-outline SDF remains a `0.249 ms` frame on this rough
font. Its one-time atlas build is `243.131 ms` in release mode; it is cached and
not repeated by rendering or by layout changes that reuse the same glyph set.
The coverage pyramid measures `0.180 ms` and won the localized 8 px rough-font
quality comparison, though its guarded mip atlas uses `2,975.7 KiB`.

## Sources and licenses

1. `DejaVuSans.ttf` and `DejaVuSerif-Italic.ttf` are unmodified DejaVu Fonts
   2.37 files from the system `ttf-dejavu` package. See
   `licenses/DejaVu-LICENSE.txt`.
2. `ipag.ttf` is the unmodified IPA Gothic 003.03 file from the system
   `otf-ipafont` package. Its original filename is preserved as required. See
   `licenses/IPA-Font-License-v1.0.txt`.
3. Dancing Script, Rubik Dirt, and UnifrakturCook are unmodified files from the
   official `google/fonts` repository. Each is licensed under the SIL Open Font
   License 1.1; the corresponding license is included in `licenses/`.

Upstream directories:

1. <https://github.com/google/fonts/tree/main/ofl/dancingscript>
2. <https://github.com/google/fonts/tree/main/ofl/rubikdirt>
3. <https://github.com/google/fonts/tree/main/ofl/unifrakturcook>

## SHA-256

The same list is available as `SHA256SUMS` for `sha256sum -c SHA256SUMS`.

```text
21808625578fe8d8cd10cb684be546dca077b27cd03a53a2f1ec11dc743c924c  DancingScript[wght].ttf
6038a160b491e121c1f12c7bccb4a9c8730296e3adc1086a059404ed84b7451c  DejaVuSans.ttf
97886f871f0d98bfe6d4eaaab75980f2f6b2ef28d541b50c6216f449001eead2  DejaVuSerif-Italic.ttf
9de3d928e434a47ec85d759012c8a0ebfeab0860076eea4e3989a47c5e213123  RubikDirt-Regular.ttf
ea002fa9c65f1a612af100e00d87ab65f16381f450020ec3d021f3dbf79a6dcd  UnifrakturCook-Bold.ttf
503af4a8b84d1079b8e2e358dc7f7a7fb8cb7a1f212f35eaef6782dbfc75a55e  ipag.ttf
```
