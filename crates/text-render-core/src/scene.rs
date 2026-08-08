/// One already-shaped and already-positioned glyph submitted by the test bench.
///
/// `model` is an affine matrix mapping the font's native design-unit coordinates
/// into world space. Camera view/projection matrices carry any projective
/// transform. The renderer must not perform kerning, shaping, line breaking, or
/// glyph placement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneGlyph {
    pub glyph_id: u16,
    pub model: [f32; 16],
    pub color: [f32; 4],
    pub order: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub view: [f32; 16],
    pub projection: [f32; 16],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GlyphScene {
    pub glyphs: Vec<SceneGlyph>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderFrame {
    pub camera: Camera,
    pub viewport_px: [u32; 2],
}

pub const fn identity_matrix() -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

/// Packs the three nontrivial rows of a column-major affine model matrix.
pub fn affine_model_rows(model: [f32; 16]) -> [f32; 12] {
    debug_assert!(model[3].abs() < 1.0e-6);
    debug_assert!(model[7].abs() < 1.0e-6);
    debug_assert!(model[11].abs() < 1.0e-6);
    debug_assert!((model[15] - 1.0).abs() < 1.0e-6);
    [
        model[0], model[4], model[8], model[12], model[1], model[5], model[9], model[13], model[2],
        model[6], model[10], model[14],
    ]
}

pub fn layout_scene(font: &crate::FontData, layout: &crate::Layout) -> GlyphScene {
    let units = f32::from(font.summary().units_per_em);
    GlyphScene {
        glyphs: layout
            .glyphs
            .iter()
            .enumerate()
            .map(|(order, glyph)| {
                let scale = glyph.px / units;
                SceneGlyph {
                    glyph_id: glyph.glyph_id,
                    model: [
                        scale,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        -scale,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        scale,
                        0.0,
                        glyph.x,
                        glyph.baseline_y,
                        0.0,
                        1.0,
                    ],
                    color: [0.92, 0.92, 0.92, 1.0],
                    order: order as u32,
                }
            })
            .collect(),
    }
}

pub fn orthographic_camera(viewport_px: [u32; 2]) -> Camera {
    let width = viewport_px[0].max(1) as f32;
    let height = viewport_px[1].max(1) as f32;
    Camera {
        view: identity_matrix(),
        projection: [
            2.0 / width,
            0.0,
            0.0,
            0.0,
            0.0,
            -2.0 / height,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            0.0,
            -1.0,
            1.0,
            0.0,
            1.0,
        ],
    }
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            view: identity_matrix(),
            projection: identity_matrix(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::affine_model_rows;

    #[test]
    fn packs_affine_model_as_rows() {
        let model = [
            2.0, 3.0, 4.0, 0.0, 5.0, 6.0, 7.0, 0.0, 8.0, 9.0, 10.0, 0.0, 11.0, 12.0, 13.0, 1.0,
        ];
        assert_eq!(
            affine_model_rows(model),
            [
                2.0, 5.0, 8.0, 11.0, 3.0, 6.0, 9.0, 12.0, 4.0, 7.0, 10.0, 13.0
            ]
        );
    }
}
