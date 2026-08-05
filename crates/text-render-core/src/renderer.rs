use crate::{FontData, FrameMetrics, GlyphScene, Layout, RenderFrame};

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
pub trait Renderer: Send {
    fn info(&self) -> RendererInfo;
    fn prepare(&mut self, _font: &FontData, _layout: &Layout) -> anyhow::Result<()> {
        Ok(())
    }
    fn update_scene(&mut self, scene: &GlyphScene);
    fn render(&mut self, frame: RenderFrame) -> FrameMetrics;
}
