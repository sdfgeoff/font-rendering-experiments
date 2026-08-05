use anyhow::Result;

use crate::{FontData, FrameMetrics, GlyphScene, RenderFrame, ResourceLedger};

#[derive(Clone, Copy, Debug)]
pub struct RenderContext {
    pub viewport_px: [u32; 2],
    pub scale_factor: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct RendererInfo {
    pub name: &'static str,
    pub description: &'static str,
    pub resolution_independent: bool,
}

/// Common lifecycle used by every comparison technique.
///
/// The bench owns layout, scene transforms, camera, framebuffer, depth state,
/// blending, and timing boundaries. Implementations own font-derived resources,
/// geometry generation, shaders, batching, and draw submission.
pub trait Renderer {
    fn info(&self) -> RendererInfo;
    fn prepare_font(&mut self, font: &FontData, glyph_ids: &[u16]) -> Result<()>;
    fn update_scene(&mut self, scene: &GlyphScene) -> Result<()>;
    fn render(&mut self, frame: RenderFrame) -> Result<FrameMetrics>;
    fn resources(&self) -> &ResourceLedger;
}
