//! Exact pixel-footprint integration of a finite bilinear coverage field.

use std::sync::Arc;

use anyhow::Result;
use bitmap_renderer::BitmapRenderer;
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo,
};

pub struct BilinearAreaRenderer {
    inner: BitmapRenderer,
}

impl BilinearAreaRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: BitmapRenderer::new_coverage_shaders(
                gl,
                font,
                layout,
                "bilinear area integration",
                "approaches/bilinear-area/shaders/bilinear-area.vert",
                include_str!("../shaders/bilinear-area.vert"),
                "approaches/bilinear-area/shaders/bilinear-area.frag",
                include_str!("../shaders/bilinear-area.frag"),
            )?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Bilinear area integration",
            description: "Analytic parallelogram integration of a 192 px bilinear coverage pyramid",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.inner.prepare(font, layout)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.inner.update_scene(scene);
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.inner.render(viewport_points)
    }

    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.inner.render_frame(frame)
    }

    pub fn gpu_bytes(&self) -> usize {
        self.inner.gpu_bytes()
    }
}

impl Renderer for BilinearAreaRenderer {
    fn info(&self) -> RendererInfo {
        Self::info()
    }

    fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        Self::prepare(self, font, layout)
    }

    fn update_scene(&mut self, scene: &GlyphScene) {
        Self::update_scene(self, scene);
    }

    fn render(&mut self, frame: RenderFrame) -> FrameMetrics {
        self.render_frame(frame)
    }
}

#[cfg(test)]
mod tests {
    // Independent f64 version of the shader's polygon moments. Tests use known
    // integrals (not GPU screenshots) to check the mixed xy moment and clipping.
    fn clip(mut polygon: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
        for (axis, side) in [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)] {
            let mut output = Vec::new();
            if polygon.is_empty() {
                return polygon;
            }
            let distance = |p: [f64; 2]| if side > 0.0 { p[axis] } else { 1.0 - p[axis] };
            let mut a = *polygon.last().unwrap();
            let mut da = distance(a);
            for b in polygon {
                let db = distance(b);
                if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
                    let t = da / (da - db);
                    output.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
                }
                if db >= 0.0 {
                    output.push(b);
                }
                a = b;
                da = db;
            }
            polygon = output;
        }
        polygon
    }

    fn moments(polygon: &[[f64; 2]]) -> [f64; 4] {
        let mut m = [0.0; 4];
        for (a, b) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            let cross = a[0] * b[1] - b[0] * a[1];
            m[0] += cross * 0.5;
            m[1] += cross * (a[0] + b[0]) / 6.0;
            m[2] += cross * (a[1] + b[1]) / 6.0;
            m[3] +=
                cross * (2.0 * a[0] * a[1] + a[0] * b[1] + b[0] * a[1] + 2.0 * b[0] * b[1]) / 24.0;
        }
        if m[0] < 0.0 { m.map(|v| -v) } else { m }
    }

    fn close(actual: [f64; 4], expected: [f64; 4]) {
        for (a, b) in actual.into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-12, "{a} != {b}");
        }
    }

    #[test]
    fn unit_cell_constant_linear_and_mixed_integrals() {
        close(
            moments(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            [1.0, 0.5, 0.5, 0.25],
        );
    }

    #[test]
    fn triangle_mixed_moment_and_orientation() {
        let triangle = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        close(moments(&triangle), [0.5, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 24.0]);
        close(
            moments(&triangle.into_iter().rev().collect::<Vec<_>>()),
            moments(&triangle),
        );
    }

    #[test]
    fn clipped_diamond_preserves_area_and_symmetry() {
        let polygon = clip(vec![[0.5, -0.5], [1.5, 0.5], [0.5, 1.5], [-0.5, 0.5]]);
        close(moments(&polygon), [1.0, 0.5, 0.5, 0.25]);
    }

    #[test]
    fn partial_rectangle_has_exact_polynomial_integrals() {
        let polygon = clip(vec![[-1.0, 0.25], [0.5, 0.25], [0.5, 2.0], [-1.0, 2.0]]);
        close(moments(&polygon), [0.375, 0.09375, 0.234375, 0.05859375]);
    }

    #[test]
    fn disjoint_footprint_has_zero_integral() {
        close(
            moments(&clip(vec![[2.0, 2.0], [3.0, 2.0], [3.0, 3.0], [2.0, 3.0]])),
            [0.0; 4],
        );
    }

    #[test]
    fn rotated_pixel_partition_preserves_polynomial_integral() {
        let center = [0.75, 1.125];
        let dx = [2.0, 0.5];
        let dy = [-0.375, 1.25];
        let corners = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
        let polygon = corners.map(|p| {
            [
                center[0] + p[0] * dx[0] + p[1] * dy[0],
                center[1] + p[0] * dx[1] + p[1] * dy[1],
            ]
        });
        let area: f64 = dx[0] * dy[1] - dx[1] * dy[0];
        let expected = [
            area,
            area * center[0],
            area * center[1],
            area * (center[0] * center[1] + (dx[0] * dx[1] + dy[0] * dy[1]) / 12.0),
        ];
        close(moments(&polygon), expected);
        let mut summed = [0.0; 4];
        for y in -2..4 {
            for x in -2..4 {
                let x = f64::from(x);
                let y = f64::from(y);
                let m = moments(&clip(polygon.map(|p| [p[0] - x, p[1] - y]).to_vec()));
                // Translate each cell-local moment back to common coordinates.
                summed[0] += m[0];
                summed[1] += m[1] + x * m[0];
                summed[2] += m[2] + y * m[0];
                summed[3] += m[3] + x * m[2] + y * m[1] + x * y * m[0];
            }
        }
        close(summed, expected);
    }
}
