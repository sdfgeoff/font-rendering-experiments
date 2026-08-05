use ttf_parser::GlyphId;

use crate::{FontData, Workload};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphInstance {
    pub glyph_id: u16,
    pub x: f32,
    pub baseline_y: f32,
    pub px: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layout {
    pub glyphs: Vec<GlyphInstance>,
    pub width: f32,
    pub height: f32,
    pub missing_glyphs: usize,
    pub transform: LayoutTransform,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LayoutTransform {
    #[default]
    Identity,
    Rotation2D {
        radians: f32,
    },
    Perspective3D {
        pitch_radians: f32,
        yaw_radians: f32,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct LayoutOptions {
    pub max_width: f32,
    pub origin: [f32; 2],
    pub line_height: f32,
}

impl Default for LayoutOptions {
    fn default() -> Self {
        Self {
            max_width: 1200.0,
            origin: [12.0, 12.0],
            line_height: 1.2,
        }
    }
}

#[derive(Default)]
pub struct LayoutEngine;

impl LayoutEngine {
    pub fn layout(&self, font: &FontData, workload: &Workload, options: LayoutOptions) -> Layout {
        let face = font.face();
        let units_per_em = f32::from(face.units_per_em());
        let mut result = Layout::default();
        let mut pen_x = options.origin[0];
        let mut baseline_y = options.origin[1];
        let mut max_x = pen_x;

        for run in &workload.runs {
            baseline_y += run.px;
            pen_x = options.origin[0];
            let scale = run.px / units_per_em;
            let fallback_advance = units_per_em * 0.5;

            let characters: Vec<char> = run.text.chars().collect();
            let glyph_info = |character: char| {
                let glyph = face.glyph_index(character);
                let glyph_id = glyph.unwrap_or(GlyphId(0));
                let advance = f32::from(
                    face.glyph_hor_advance(glyph_id)
                        .unwrap_or(fallback_advance as u16),
                ) * scale;
                (glyph_id, advance, glyph.is_none())
            };
            let mut pending_whitespace = Vec::new();
            let mut index = 0;
            while index < characters.len() {
                let character = characters[index];
                if character == '\n' {
                    pending_whitespace.clear();
                    pen_x = options.origin[0];
                    baseline_y += run.px * options.line_height;
                    index += 1;
                    continue;
                }

                if character.is_whitespace() {
                    pending_whitespace.push(glyph_info(character));
                    index += 1;
                    continue;
                }

                let word_start = index;
                while index < characters.len()
                    && !characters[index].is_whitespace()
                    && characters[index] != '\n'
                {
                    index += 1;
                }
                let word: Vec<_> = characters[word_start..index]
                    .iter()
                    .map(|character| glyph_info(*character))
                    .collect();
                let pending_width: f32 = pending_whitespace
                    .iter()
                    .map(|(_, advance, _)| advance)
                    .sum();
                let word_width: f32 = word.iter().map(|(_, advance, _)| advance).sum();
                if pen_x > options.origin[0]
                    && pen_x + pending_width + word_width > options.max_width
                {
                    pen_x = options.origin[0];
                    baseline_y += run.px * options.line_height;
                    pending_whitespace.clear();
                } else {
                    for (glyph_id, advance, missing) in pending_whitespace.drain(..) {
                        result.missing_glyphs += usize::from(missing);
                        result.glyphs.push(GlyphInstance {
                            glyph_id: glyph_id.0,
                            x: pen_x,
                            baseline_y,
                            px: run.px,
                        });
                        pen_x += advance;
                        max_x = max_x.max(pen_x);
                    }
                }

                for (glyph_id, advance, missing) in word {
                    if pen_x > options.origin[0] && pen_x + advance > options.max_width {
                        pen_x = options.origin[0];
                        baseline_y += run.px * options.line_height;
                    }
                    result.missing_glyphs += usize::from(missing);
                    result.glyphs.push(GlyphInstance {
                        glyph_id: glyph_id.0,
                        x: pen_x,
                        baseline_y,
                        px: run.px,
                    });
                    pen_x += advance;
                    max_x = max_x.max(pen_x);
                }
            }
            baseline_y += run.px * (options.line_height - 1.0);
        }
        result.width = max_x;
        result.height = baseline_y + options.origin[1];
        result.transform = match workload.kind {
            crate::WorkloadKind::Rotation2D => LayoutTransform::Rotation2D {
                radians: 28.0_f32.to_radians(),
            },
            crate::WorkloadKind::Perspective3D => LayoutTransform::Perspective3D {
                pitch_radians: -24.0_f32.to_radians(),
                yaw_radians: 38.0_f32.to_radians(),
            },
            _ => LayoutTransform::Identity,
        };
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_options_are_sensible() {
        let options = LayoutOptions::default();
        assert!(options.max_width > 0.0);
        assert!(options.line_height >= 1.0);
    }

    #[test]
    fn wraps_before_a_complete_word() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-fonts/DejaVuSans.ttf");
        let font = FontData::load(path, 0).unwrap();
        let mut workload = Workload::lorem(1, 24.0);
        workload.runs[0].text = "Hello world".to_owned();
        let unbounded = LayoutEngine.layout(
            &font,
            &workload,
            LayoutOptions {
                max_width: 10_000.0,
                ..LayoutOptions::default()
            },
        );
        let world_x = unbounded.glyphs[6].x;
        let wrapped = LayoutEngine.layout(
            &font,
            &workload,
            LayoutOptions {
                max_width: world_x + 1.0,
                ..LayoutOptions::default()
            },
        );
        let world_id = font.face().glyph_index('w').unwrap().0;
        let world = wrapped
            .glyphs
            .iter()
            .find(|glyph| glyph.glyph_id == world_id)
            .unwrap();
        assert_eq!(world.x, LayoutOptions::default().origin[0]);
        assert!(world.baseline_y > wrapped.glyphs[0].baseline_y);
    }
}
