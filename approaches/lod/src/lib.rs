//! Scale-aware composition of the continuous SDF atlas and analytic bands.

use std::{sync::Arc, time::Instant};

use adaptive_renderer::AdaptiveRenderer;
use anyhow::Result;
use sdf_renderer::SdfRenderer;
use text_render_core::{FontData, FrameMetrics, Layout, RendererInfo};

/// The continuous 96 px SDF has measured sub-alpha-level agreement with
/// analytic coverage through 192 px. Larger glyphs use original curves.
pub const ANALYTIC_THRESHOLD_PX: f32 = 192.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LodStats {
    pub sdf_instances: usize,
    pub analytic_instances: usize,
}

pub struct LodRenderer {
    sdf: SdfRenderer,
    analytic: AdaptiveRenderer,
    stats: LodStats,
    prepare_micros: u128,
}

impl LodRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let (sdf_layout, analytic_layout) = partition_layout(layout);
        let started = Instant::now();
        let sdf = SdfRenderer::new(gl.clone(), font, &sdf_layout)?;
        let analytic = AdaptiveRenderer::new(gl, font, &analytic_layout)?;
        Ok(Self {
            sdf,
            analytic,
            stats: LodStats {
                sdf_instances: sdf_layout.glyphs.len(),
                analytic_instances: analytic_layout.glyphs.len(),
            },
            prepare_micros: started.elapsed().as_micros(),
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Scale-aware LOD",
            description: "Continuous SDF normally; analytic curves beyond 192 px",
            resolution_independent: true,
        }
    }

    pub fn stats(&self) -> LodStats {
        self.stats
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let (sdf_layout, analytic_layout) = partition_layout(layout);
        self.sdf.prepare(font, &sdf_layout)?;
        self.analytic.prepare(font, &analytic_layout)?;
        self.stats = LodStats {
            sdf_instances: sdf_layout.glyphs.len(),
            analytic_instances: analytic_layout.glyphs.len(),
        };
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        let mut combined = FrameMetrics::default();
        if self.stats.sdf_instances != 0 {
            merge_metrics(&mut combined, self.sdf.render(viewport_points));
        }
        if self.stats.analytic_instances != 0 {
            merge_metrics(&mut combined, self.analytic.render(viewport_points));
        }
        combined.cpu_prepare = std::time::Duration::from_micros(self.prepare_micros as u64);
        // Both backing stores remain allocated so changing scale does not force
        // repeated atlas/outline construction.
        combined.gpu_bytes = self.sdf.gpu_bytes() + self.analytic.gpu_bytes();
        combined
    }
}

fn partition_layout(layout: &Layout) -> (Layout, Layout) {
    let mut sdf = Layout {
        width: layout.width,
        height: layout.height,
        missing_glyphs: layout.missing_glyphs,
        ..Layout::default()
    };
    let mut analytic = sdf.clone();
    for glyph in &layout.glyphs {
        if glyph.px <= ANALYTIC_THRESHOLD_PX {
            sdf.glyphs.push(*glyph);
        } else {
            analytic.glyphs.push(*glyph);
        }
    }
    (sdf, analytic)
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
    fn partitions_at_validated_sdf_limit() {
        let layout = Layout {
            glyphs: [4.0, 192.0, 192.01, 4096.0]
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
        let (sdf, analytic) = partition_layout(&layout);
        assert_eq!(sdf.glyphs.len(), 2);
        assert_eq!(analytic.glyphs.len(), 2);
    }
}
