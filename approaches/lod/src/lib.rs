//! Scale-aware composition of the continuous SDF atlas and analytic bands.

use std::{sync::Arc, time::Instant};

use adaptive_renderer::AdaptiveRenderer;
use anyhow::Result;
use sdf_renderer::SdfRenderer;
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, SceneGlyph,
    layout_scene,
};

/// The continuous 96 px SDF has measured sub-alpha-level agreement with
/// analytic coverage through 192 px. Larger glyphs use original curves.
pub const ANALYTIC_THRESHOLD_PX: f32 = 192.0;
/// Tiny glyphs use analytic coverage instead of a distance field.
pub const SDF_MIN_PX: f32 = 10.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LodStats {
    pub small_analytic_instances: usize,
    pub sdf_instances: usize,
    pub large_analytic_instances: usize,
}

pub struct LodRenderer {
    sdf: SdfRenderer,
    analytic: AdaptiveRenderer,
    stats: LodStats,
    prepare_micros: u128,
    scene: GlyphScene,
    units_per_em: f32,
}

impl LodRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let started = Instant::now();
        let sdf = SdfRenderer::new(gl.clone(), font, layout)?;
        let analytic = AdaptiveRenderer::new(gl, font, layout)?;
        let partition = partition_layout(layout);
        Ok(Self {
            sdf,
            analytic,
            stats: LodStats {
                small_analytic_instances: partition.small_analytic_instances,
                sdf_instances: partition.sdf.glyphs.len(),
                large_analytic_instances: partition.large_analytic_instances,
            },
            prepare_micros: started.elapsed().as_micros(),
            scene: layout_scene(font, layout),
            units_per_em: f32::from(font.summary().units_per_em),
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Scale-aware LOD",
            description: "Analytic curves ≤10 px and >192 px; fast SDF between",
            resolution_independent: true,
        }
    }

    pub fn stats(&self) -> LodStats {
        self.stats
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let partition = partition_layout(layout);
        self.sdf.prepare(font, &partition.sdf)?;
        self.analytic.prepare(font, &partition.analytic)?;
        self.stats = LodStats {
            small_analytic_instances: partition.small_analytic_instances,
            sdf_instances: partition.sdf.glyphs.len(),
            large_analytic_instances: partition.large_analytic_instances,
        };
        self.scene = layout_scene(font, layout);
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        let mut combined = FrameMetrics::default();
        if self.stats.sdf_instances != 0 {
            merge_metrics(&mut combined, self.sdf.render(viewport_points));
        }
        if self.stats.small_analytic_instances + self.stats.large_analytic_instances != 0 {
            merge_metrics(&mut combined, self.analytic.render(viewport_points));
        }
        combined.cpu_prepare = std::time::Duration::from_micros(self.prepare_micros as u64);
        // Both backing stores remain allocated so changing scale does not force
        // repeated atlas/outline construction.
        combined.gpu_bytes = self.sdf.gpu_bytes() + self.analytic.gpu_bytes();
        combined
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.scene = scene.clone();
    }

    pub fn render_frame(&mut self, frame: RenderFrame) -> FrameMetrics {
        let mut combined = FrameMetrics::default();
        self.stats = LodStats::default();
        let mut start = 0;
        while start < self.scene.glyphs.len() {
            let analytic = projected_px(&self.scene.glyphs[start], frame, self.units_per_em)
                .is_none_or(|px| px <= SDF_MIN_PX || px > ANALYTIC_THRESHOLD_PX);
            let mut end = start + 1;
            while end < self.scene.glyphs.len()
                && projected_px(&self.scene.glyphs[end], frame, self.units_per_em)
                    .is_none_or(|px| px <= SDF_MIN_PX || px > ANALYTIC_THRESHOLD_PX)
                    == analytic
            {
                end += 1;
            }
            let run = GlyphScene {
                glyphs: self.scene.glyphs[start..end].to_vec(),
            };
            if analytic {
                for glyph in &run.glyphs {
                    let px = projected_px(glyph, frame, self.units_per_em).unwrap_or(0.0);
                    if px <= SDF_MIN_PX {
                        self.stats.small_analytic_instances += 1;
                    } else {
                        self.stats.large_analytic_instances += 1;
                    }
                }
                self.analytic.update_scene(&run);
                merge_metrics(&mut combined, self.analytic.render_frame(frame));
            } else {
                self.stats.sdf_instances += run.glyphs.len();
                self.sdf.update_scene(&run);
                merge_metrics(&mut combined, self.sdf.render_frame(frame));
            }
            start = end;
        }
        combined.cpu_prepare = std::time::Duration::from_micros(self.prepare_micros as u64);
        combined.gpu_bytes = self.sdf.gpu_bytes() + self.analytic.gpu_bytes();
        combined
    }
}

impl Renderer for LodRenderer {
    fn info(&self) -> RendererInfo {
        Self::info()
    }
    fn update_scene(&mut self, scene: &GlyphScene) {
        Self::update_scene(self, scene);
    }
    fn render(&mut self, frame: RenderFrame) -> FrameMetrics {
        self.render_frame(frame)
    }
}

fn projected_px(glyph: &SceneGlyph, frame: RenderFrame, units: f32) -> Option<f32> {
    fn transform(matrix: [f32; 16], point: [f32; 4]) -> [f32; 4] {
        let mut output = [0.0; 4];
        for row in 0..4 {
            for column in 0..4 {
                output[row] += matrix[column * 4 + row] * point[column];
            }
        }
        output
    }
    let project = |point| {
        let world = transform(glyph.model, point);
        let view = transform(frame.camera.view, world);
        transform(frame.camera.projection, view)
    };
    let a = project([0.0, 0.0, 0.0, 1.0]);
    let b = project([0.0, units, 0.0, 1.0]);
    if a[3].abs() < 1e-6 || b[3].abs() < 1e-6 {
        return None;
    }
    Some(((b[1] / b[3] - a[1] / a[3]).abs()) * frame.viewport_px[1] as f32 * 0.5)
}

struct Partition {
    sdf: Layout,
    analytic: Layout,
    small_analytic_instances: usize,
    large_analytic_instances: usize,
}

fn partition_layout(layout: &Layout) -> Partition {
    let mut sdf = Layout {
        width: layout.width,
        height: layout.height,
        missing_glyphs: layout.missing_glyphs,
        ..Layout::default()
    };
    let mut analytic = sdf.clone();
    let mut small_analytic_instances = 0;
    let mut large_analytic_instances = 0;
    for glyph in &layout.glyphs {
        if glyph.px <= SDF_MIN_PX {
            analytic.glyphs.push(*glyph);
            small_analytic_instances += 1;
        } else if glyph.px <= ANALYTIC_THRESHOLD_PX {
            sdf.glyphs.push(*glyph);
        } else {
            analytic.glyphs.push(*glyph);
            large_analytic_instances += 1;
        }
    }
    Partition {
        sdf,
        analytic,
        small_analytic_instances,
        large_analytic_instances,
    }
}

fn merge_metrics(combined: &mut FrameMetrics, next: FrameMetrics) {
    combined.cpu_submit += next.cpu_submit;
    combined.gpu_elapsed = match (combined.gpu_elapsed, next.gpu_elapsed) {
        (Some(left), Some(right)) => Some(left + right),
        (None, elapsed) | (elapsed, None) => elapsed,
    };
    combined.glyphs += next.glyphs;
    combined.draw_calls += next.draw_calls;
    combined.triangles += next.triangles;
}

#[cfg(test)]
mod tests {
    use super::*;
    use text_render_core::GlyphInstance;

    #[test]
    fn partitions_all_three_size_tiers() {
        let layout = Layout {
            glyphs: [4.0, 10.0, 10.01, 192.0, 192.01, 4096.0]
                .into_iter()
                .map(|px| GlyphInstance {
                    glyph_id: 1,
                    x: 0.0,
                    baseline_y: px,
                    px,
                })
                .collect(),
            ..Layout::default()
        };
        let partition = partition_layout(&layout);
        assert_eq!(partition.small_analytic_instances, 2);
        assert_eq!(partition.sdf.glyphs.len(), 2);
        assert_eq!(partition.large_analytic_instances, 2);
        assert_eq!(partition.analytic.glyphs.len(), 4);
    }
}
