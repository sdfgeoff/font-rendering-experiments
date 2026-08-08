//! Renderer-independent inputs, layout, resource accounting, and metrics.

mod font;
mod layout;
mod metrics;
mod renderer;
mod scene;
mod workload;

pub use font::{FontData, FontSummary};
pub use layout::{GlyphInstance, Layout, LayoutEngine, LayoutOptions, LayoutTransform};
pub use metrics::{FrameMetrics, ResourceKind, ResourceLedger};
pub use renderer::{Renderer, RendererInfo};
pub use scene::{
    Camera, GlyphScene, RenderFrame, SceneGlyph, affine_model_rows, identity_matrix, layout_scene,
    orthographic_camera,
};
pub use workload::{TextRun, Workload, WorkloadKind};
