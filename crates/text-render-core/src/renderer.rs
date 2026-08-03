use anyhow::Result;

use crate::{FontData, FrameMetrics, Layout, ResourceLedger};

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

/// Common contract used by every comparison approach.
///
/// GPU handles remain implementation details. This keeps the core crate portable
/// and makes byte accounting explicit rather than dependent on driver estimates.
pub trait Renderer {
    fn info(&self) -> RendererInfo;
    fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()>;
    fn render(&mut self, context: RenderContext) -> Result<FrameMetrics>;
    fn resources(&self) -> &ResourceLedger;
}
