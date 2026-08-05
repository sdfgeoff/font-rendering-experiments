/// One already-shaped and already-positioned glyph submitted by the test bench.
///
/// `model` maps the font's native design-unit coordinates into world space. The
/// renderer must not perform kerning, shaping, line breaking, or glyph placement.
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
