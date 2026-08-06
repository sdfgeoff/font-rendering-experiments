//! Shared, renderer-independent encoding of font outlines as lines and quadratics.

use std::collections::{HashMap, HashSet};

use bytemuck::{Pod, Zeroable};
use text_render_core::FontData;
use ttf_parser::{GlyphId, OutlineBuilder};

mod area;
pub use area::{AreaMoments, AreaStrip, GlyphArea};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Segment {
    /// First texel: start point followed by control point.
    pub p0_p1: [f32; 4],
    /// Second texel: end point followed by kind (0 line, 1 quadratic).
    pub p2_kind: [f32; 4],
}

impl Segment {
    pub fn line(p0: [f32; 2], p1: [f32; 2]) -> Self {
        Self {
            p0_p1: [p0[0], p0[1], p1[0], p1[1]],
            p2_kind: [p1[0], p1[1], 0.0, 0.0],
        }
    }

    pub fn quadratic(p0: [f32; 2], control: [f32; 2], p2: [f32; 2]) -> Self {
        Self {
            p0_p1: [p0[0], p0[1], control[0], control[1]],
            p2_kind: [p2[0], p2[1], 1.0, 0.0],
        }
    }

    pub fn p0(self) -> [f32; 2] {
        [self.p0_p1[0], self.p0_p1[1]]
    }

    pub fn control(self) -> [f32; 2] {
        [self.p0_p1[2], self.p0_p1[3]]
    }

    pub fn p2(self) -> [f32; 2] {
        [self.p2_kind[0], self.p2_kind[1]]
    }

    pub fn is_quadratic(self) -> bool {
        self.p2_kind[2] >= 0.5
    }

    pub fn control_bounds(self) -> [f32; 4] {
        let p0 = self.p0();
        let p1 = self.control();
        let p2 = self.p2();
        let min_x = p0[0].min(p1[0]).min(p2[0]);
        let min_y = p0[1].min(p1[1]).min(p2[1]);
        let max_x = p0[0].max(p1[0]).max(p2[0]);
        let max_y = p0[1].max(p1[1]).max(p2[1]);
        [min_x, min_y, max_x, max_y]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GlyphOutline {
    pub segment_start: usize,
    pub segment_count: usize,
    /// x-min, y-min, width, height in font units.
    pub bounds: [f32; 4],
}

pub struct OutlineStore {
    pub segments: Vec<Segment>,
    pub glyphs: HashMap<u16, GlyphOutline>,
    /// Every glyph requested when this store was built, including blank glyphs.
    pub built_glyphs: HashSet<u16>,
    pub cubic_segments: usize,
}

impl OutlineStore {
    pub fn build(font: &FontData, glyph_ids: impl IntoIterator<Item = u16>) -> Self {
        let face = font.face();
        let mut unique: Vec<u16> = glyph_ids.into_iter().collect();
        unique.sort_unstable();
        unique.dedup();
        let mut segments = Vec::new();
        let mut glyphs = HashMap::with_capacity(unique.len());
        let mut cubic_segments = 0;
        let built_glyphs = unique.iter().copied().collect();
        for id in unique {
            let start = segments.len();
            let mut collector = OutlineCollector::default();
            let bounds = face.outline_glyph(GlyphId(id), &mut collector);
            collector.finish_contour();
            cubic_segments += collector.cubic_segments;
            segments.extend_from_slice(&collector.segments);
            if let Some(bounds) = bounds {
                glyphs.insert(
                    id,
                    GlyphOutline {
                        segment_start: start,
                        segment_count: collector.segments.len(),
                        bounds: [
                            f32::from(bounds.x_min),
                            f32::from(bounds.y_min),
                            f32::from(bounds.x_max - bounds.x_min),
                            f32::from(bounds.y_max - bounds.y_min),
                        ],
                    },
                );
            }
        }
        Self {
            segments,
            glyphs,
            built_glyphs,
            cubic_segments,
        }
    }
}

#[derive(Default)]
struct OutlineCollector {
    segments: Vec<Segment>,
    current: Option<[f32; 2]>,
    contour_start: Option<[f32; 2]>,
    cubic_segments: usize,
}

impl OutlineCollector {
    fn finish_contour(&mut self) {
        if let (Some(current), Some(start)) = (self.current, self.contour_start)
            && current != start
        {
            self.segments.push(Segment::line(current, start));
        }
        self.current = None;
        self.contour_start = None;
    }
}

impl OutlineBuilder for OutlineCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        self.finish_contour();
        self.current = Some([x, y]);
        self.contour_start = self.current;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let next = [x, y];
        if let Some(current) = self.current {
            self.segments.push(Segment::line(current, next));
        }
        self.current = Some(next);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let next = [x, y];
        if let Some(current) = self.current {
            self.segments
                .push(Segment::quadratic(current, [x1, y1], next));
        }
        self.current = Some(next);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let Some(p0) = self.current else { return };
        let p1 = [x1, y1];
        let p2 = [x2, y2];
        let p3 = [x, y];
        let mut previous = p0;
        for step in 1..=8 {
            let t0 = (step - 1) as f32 / 8.0;
            let t1 = step as f32 / 8.0;
            let a = cubic_point(p0, p1, p2, p3, t0);
            let b = cubic_point(p0, p1, p2, p3, (t0 + t1) * 0.5);
            let c = cubic_point(p0, p1, p2, p3, t1);
            let control = [
                2.0 * b[0] - 0.5 * (a[0] + c[0]),
                2.0 * b[1] - 0.5 * (a[1] + c[1]),
            ];
            self.segments.push(Segment::quadratic(previous, control, c));
            previous = c;
        }
        self.cubic_segments += 1;
        self.current = Some(p3);
    }

    fn close(&mut self) {
        self.finish_contour();
    }
}

fn cubic_point(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], t: f32) -> [f32; 2] {
    let u = 1.0 - t;
    [
        u * u * u * p0[0] + 3.0 * u * u * t * p1[0] + 3.0 * u * t * t * p2[0] + t * t * t * p3[0],
        u * u * u * p0[1] + 3.0 * u * u * t * p1[1] + 3.0 * u * t * t * p2[1] + t * t * t * p3[1],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collector_closes_contours_and_preserves_quadratics() {
        let mut collector = OutlineCollector::default();
        collector.move_to(0.0, 0.0);
        collector.quad_to(5.0, 10.0, 10.0, 0.0);
        collector.close();
        assert_eq!(collector.segments.len(), 2);
        assert!(collector.segments[0].is_quadratic());
        assert!(!collector.segments[1].is_quadratic());
    }

    #[test]
    fn compound_glyph_produces_multiple_contours() {
        let path = [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        .into_iter()
        .find(|path| std::path::Path::new(path).is_file());
        let Some(path) = path else { return };
        let font = FontData::load(path, 0).unwrap();
        let face = font.face();
        let id = face.glyph_index('Å').unwrap().0;
        let store = OutlineStore::build(&font, [id]);
        assert!(store.glyphs[&id].segment_count > 10);
    }

    #[test]
    fn blank_glyph_is_remembered_as_built() {
        let path = [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        .into_iter()
        .find(|path| std::path::Path::new(path).is_file());
        let Some(path) = path else { return };
        let font = FontData::load(path, 0).unwrap();
        let id = font.face().glyph_index(' ').unwrap().0;
        let store = OutlineStore::build(&font, [id]);
        assert!(store.built_glyphs.contains(&id));
        assert!(!store.glyphs.contains_key(&id));
    }
}
