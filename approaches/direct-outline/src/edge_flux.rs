use std::{
    collections::HashMap,
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::Result;
use gl_timer::GpuTimer;
use glow::{HasContext as _, PixelUnpackData};
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

use crate::{Segment, affine_model_rows, collect_segments};

const TEXTURE_WIDTH: usize = 1024;

fn texture_dimensions(texel_count: usize) -> (usize, usize) {
    let width = texel_count.clamp(1, TEXTURE_WIDTH);
    (width, texel_count.max(1).div_ceil(width))
}

#[derive(Clone, Copy)]
struct GlyphRange {
    offset: usize,
    count: usize,
    bounds: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    bounds: [f32; 4],
    range: [f32; 4],
    model_rows: [f32; 12],
    color: [f32; 4],
}

pub struct EdgeFluxRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    segment_texture: glow::Texture,
    glyph_segments: HashMap<u16, Vec<Segment>>,
    ranges: HashMap<u16, GlyphRange>,
    segments: Vec<Segment>,
    instances: Vec<Instance>,
    rendered_glyphs: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
    polygon_union: bool,
    half_precision: bool,
    packed_10bit: bool,
}

impl EdgeFluxRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_variant(gl, font, layout, false, false, false, false)
    }

    fn new_variant(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        polygon_union: bool,
        half_precision: bool,
        packed_10bit: bool,
        event_integral: bool,
    ) -> Result<Self> {
        let (program, vao, instance_buffer, segment_texture) = unsafe {
            let program = create_program(&gl, polygon_union, packed_10bit, event_integral)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let instance_buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let segment_texture = gl.create_texture().map_err(anyhow::Error::msg)?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(instance_buffer));
            for location in 0..6 {
                gl.enable_vertex_attrib_array(location);
                gl.vertex_attrib_pointer_f32(
                    location,
                    4,
                    glow::FLOAT,
                    false,
                    size_of::<Instance>() as i32,
                    location as i32 * 16,
                );
                gl.vertex_attrib_divisor(location, 1);
            }
            gl.bind_texture(glow::TEXTURE_2D, Some(segment_texture));
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                glow::NEAREST as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::NEAREST as i32,
            );
            (program, vao, instance_buffer, segment_texture)
        };
        let mut renderer = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            polygon_union,
            half_precision,
            packed_10bit,
            gl,
            program,
            vao,
            instance_buffer,
            segment_texture,
            glyph_segments: HashMap::new(),
            ranges: HashMap::new(),
            segments: Vec::new(),
            instances: Vec::new(),
            rendered_glyphs: 0,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Edge flux integration",
            description: "Analytic Green-theorem pixel area from original directed outline edges",
            resolution_independent: true,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let mut changed = false;
        for glyph in &layout.glyphs {
            if let std::collections::hash_map::Entry::Vacant(entry) =
                self.glyph_segments.entry(glyph.glyph_id)
            {
                let segments = if self.polygon_union {
                    mesh_renderer::tessellated_boundary_segments(font, glyph.glyph_id)?
                        .into_iter()
                        .map(|(p0, p2)| Segment {
                            p0,
                            p1: p2,
                            p2,
                            quadratic: false,
                        })
                        .collect()
                } else {
                    collect_segments(font, glyph.glyph_id)
                };
                entry.insert(segments);
                changed = true;
            }
        }
        if changed {
            self.rebuild(font)?;
        }
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    fn rebuild(&mut self, font: &FontData) -> Result<()> {
        self.segments.clear();
        self.ranges.clear();
        let mut glyph_ids: Vec<_> = self.glyph_segments.keys().copied().collect();
        glyph_ids.sort_unstable();
        for &glyph_id in &glyph_ids {
            let glyph_segments = &self.glyph_segments[&glyph_id];
            let bounds = font
                .face()
                .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
                .map(|bounds| {
                    [
                        f32::from(bounds.x_min),
                        f32::from(bounds.y_min),
                        f32::from(bounds.x_max),
                        f32::from(bounds.y_max),
                    ]
                })
                .unwrap_or([0.0; 4]);
            self.ranges.insert(
                glyph_id,
                GlyphRange {
                    offset: self.segments.len(),
                    count: glyph_segments.len(),
                    bounds,
                },
            );
            self.segments.extend_from_slice(glyph_segments);
        }

        if self.packed_10bit {
            return self.upload_packed_segments(&glyph_ids);
        }

        let mut texels = Vec::<[f32; 4]>::with_capacity(self.segments.len() * 2);
        for segment in &self.segments {
            texels.push([segment.p0[0], segment.p0[1], segment.p1[0], segment.p1[1]]);
            texels.push([
                segment.p2[0],
                segment.p2[1],
                if segment.quadratic { 1.0 } else { 0.0 },
                0.0,
            ]);
        }
        let (width, height) = texture_dimensions(texels.len());
        texels.resize(height * width, [0.0; 4]);
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.segment_texture));
            self.gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                if self.half_precision {
                    glow::RGBA16F as i32
                } else {
                    glow::RGBA32F as i32
                },
                width as i32,
                height as i32,
                0,
                glow::RGBA,
                glow::FLOAT,
                PixelUnpackData::Slice(Some(bytemuck::cast_slice(&texels))),
            );
        }
        self.ledger.set(
            ResourceKind::Texture,
            if self.half_precision {
                "half edge flux segments"
            } else {
                "edge flux segments"
            },
            texels.len()
                * if self.half_precision {
                    size_of::<[u16; 4]>()
                } else {
                    size_of::<[f32; 4]>()
                },
        );
        Ok(())
    }

    fn upload_packed_segments(&mut self, glyph_ids: &[u16]) -> Result<()> {
        let mut texels = Vec::<[u32; 2]>::with_capacity(self.segments.len());
        for glyph_id in glyph_ids {
            let bounds = self.ranges[glyph_id].bounds;
            let extent = [
                (bounds[2] - bounds[0]).max(1.0),
                (bounds[3] - bounds[1]).max(1.0),
            ];
            let quantize = |point: [f32; 2]| -> [u32; 2] {
                [
                    (((point[0] - bounds[0]) / extent[0]).clamp(0.0, 1.0) * 1023.0).round() as u32,
                    (((point[1] - bounds[1]) / extent[1]).clamp(0.0, 1.0) * 1023.0).round() as u32,
                ]
            };
            for segment in &self.glyph_segments[glyph_id] {
                let p0 = quantize(segment.p0);
                let p1 = quantize(segment.p1);
                let p2 = quantize(segment.p2);
                texels.push([
                    p0[0] | (p0[1] << 10) | (p1[0] << 20),
                    p1[1] | (p2[0] << 10) | (p2[1] << 20) | (u32::from(segment.quadratic) << 30),
                ]);
            }
        }
        let (width, height) = texture_dimensions(texels.len());
        texels.resize(height * width, [0; 2]);
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.segment_texture));
            self.gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RG32UI as i32,
                width as i32,
                height as i32,
                0,
                glow::RG_INTEGER,
                glow::UNSIGNED_INT,
                PixelUnpackData::Slice(Some(bytemuck::cast_slice(&texels))),
            );
        }
        self.ledger.set(
            ResourceKind::Texture,
            "packed edge flux segments",
            texels.len() * size_of::<[u32; 2]>(),
        );
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        for glyph in &scene.glyphs {
            let Some(range) = self.ranges.get(&glyph.glyph_id) else {
                continue;
            };
            if range.count == 0 {
                continue;
            }
            self.instances.push(Instance {
                bounds: range.bounds,
                range: [range.offset as f32, range.count as f32, 0.0, 0.0],
                model_rows: affine_model_rows(glyph.model),
                color: glyph.color,
            });
        }
        self.rendered_glyphs = self.instances.len();
        unsafe {
            self.gl
                .bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_buffer));
            self.gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&self.instances),
                glow::DYNAMIC_DRAW,
            );
        }
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "edge flux instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.render_frame(RenderFrame {
            camera: orthographic_camera([viewport_points[0] as u32, viewport_points[1] as u32]),
            viewport_px: [viewport_points[0] as u32, viewport_points[1] as u32],
        })
    }

    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        let started = Instant::now();
        let mut timer = self.timer.lock().expect("GPU timer lock poisoned");
        timer.begin();
        unsafe {
            self.gl.use_program(Some(self.program));
            self.gl.bind_vertex_array(Some(self.vao));
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.segment_texture));
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_viewport") {
                self.gl.uniform_2_f32(
                    Some(&location),
                    frame.viewport_px[0] as f32,
                    frame.viewport_px[1] as f32,
                );
            }
            for (name, matrix) in [
                ("u_view", &frame.camera.view),
                ("u_projection", &frame.camera.projection),
            ] {
                if let Some(location) = self.gl.get_uniform_location(self.program, name) {
                    self.gl
                        .uniform_matrix_4_f32_slice(Some(&location), false, matrix);
                }
            }
            self.gl
                .draw_arrays_instanced(glow::TRIANGLES, 0, 6, self.instances.len() as i32);
        }
        timer.end();
        FrameMetrics {
            cpu_prepare: std::time::Duration::from_micros(self.prepare_micros as u64),
            cpu_submit: started.elapsed(),
            glyphs: self.rendered_glyphs,
            draw_calls: 1,
            triangles: self.rendered_glyphs * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
            gpu_elapsed: timer.latest(),
        }
    }

    pub fn gpu_bytes(&self) -> usize {
        self.ledger.gpu_bytes()
    }
}

pub struct PolygonFluxRenderer {
    inner: EdgeFluxRenderer,
}

impl PolygonFluxRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: EdgeFluxRenderer::new_variant(gl, font, layout, true, false, false, false)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Polygon-union flux",
            description: "Topology-resolved polygon boundary with analytic pixel flux integration",
            resolution_independent: true,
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

pub struct HalfEdgeFluxRenderer {
    inner: EdgeFluxRenderer,
}

impl HalfEdgeFluxRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: EdgeFluxRenderer::new_variant(gl, font, layout, false, true, false, false)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Half edge flux",
            description: "Analytic original-edge flux with a half-precision segment texture",
            resolution_independent: true,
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

impl Renderer for HalfEdgeFluxRenderer {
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

pub struct PackedEdgeFluxRenderer {
    inner: EdgeFluxRenderer,
}

impl PackedEdgeFluxRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: EdgeFluxRenderer::new_variant(gl, font, layout, false, false, true, false)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Packed edge flux",
            description: "Analytic edge flux with six 10-bit glyph-relative coordinates",
            resolution_independent: true,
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

impl Renderer for PackedEdgeFluxRenderer {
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

/// Sorting-free exact edge integration with quadratic parameter intervals.
pub struct EventFluxRenderer {
    inner: EdgeFluxRenderer,
}

impl EventFluxRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: EdgeFluxRenderer::new_variant(gl, font, layout, false, false, false, true)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Event-integrated flux",
            description: "Exact original-curve pixel area from unsorted root intervals and local polynomial integrals",
            resolution_independent: true,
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

impl Renderer for EventFluxRenderer {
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

impl Renderer for PolygonFluxRenderer {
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

impl Renderer for EdgeFluxRenderer {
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

impl Drop for EdgeFluxRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.segment_texture);
        }
    }
}

unsafe fn create_program(
    gl: &glow::Context,
    polygon_union: bool,
    packed_10bit: bool,
    event_integral: bool,
) -> Result<glow::Program> {
    unsafe {
        let vertex = if packed_10bit {
            gl_shader::with_defines(
                include_str!("../shaders/edge-flux.vert"),
                &["#define PACKED_SEGMENTS"],
            )
        } else {
            include_str!("../shaders/edge-flux.vert").into()
        };
        let fragment = if event_integral {
            include_str!("../shaders/event-flux.frag").into()
        } else if polygon_union {
            gl_shader::with_defines(
                include_str!("../shaders/edge-flux.frag"),
                &["#define POLYGON_LINES"],
            )
        } else if packed_10bit {
            gl_shader::with_defines(
                include_str!("../shaders/edge-flux.frag"),
                &["#define PACKED_SEGMENTS"],
            )
        } else {
            include_str!("../shaders/edge-flux.frag").into()
        };
        gl_shader::create_program(
            gl,
            if event_integral {
                "event-integrated flux"
            } else {
                "edge flux integration"
            },
            &[
                gl_shader::ShaderSource::new(
                    glow::VERTEX_SHADER,
                    "vertex",
                    "approaches/direct-outline/shaders/edge-flux.vert",
                    &vertex,
                ),
                gl_shader::ShaderSource::new(
                    glow::FRAGMENT_SHADER,
                    "fragment",
                    if event_integral {
                        "approaches/direct-outline/shaders/event-flux.frag"
                    } else {
                        "approaches/direct-outline/shaders/edge-flux.frag"
                    },
                    &fragment,
                ),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{TEXTURE_WIDTH, texture_dimensions};

    #[test]
    fn segment_texture_avoids_short_row_padding() {
        assert_eq!(texture_dimensions(0), (1, 1));
        assert_eq!(texture_dimensions(417), (417, 1));
        assert_eq!(texture_dimensions(TEXTURE_WIDTH + 1), (TEXTURE_WIDTH, 2));
    }

    // Independent scalar mirrors exercise the interval formulation against a
    // double-precision, sorted-event reference before the GPU image tests.
    type Point = [f32; 2];
    const EMPTY: [f32; 2] = [1.0, 0.0];

    fn roots(a: f32, b: f32, c: f32, d: f32) -> [f32; 2] {
        let radical = d.max(0.0).sqrt();
        let q = -0.5 * (b + if b >= 0.0 { radical } else { -radical });
        if q == 0.0 {
            return [-b / (2.0 * a); 2];
        }
        let (r0, r1) = (q / a, c / q);
        [r0.min(r1), r0.max(r1)]
    }

    fn slab(mut a: f32, mut b: f32, mut c: f32, mut lo: f32, mut hi: f32) -> [[f32; 2]; 2] {
        if a.abs() < 1e-6 {
            if b.abs() < 1e-8 {
                return [
                    if c >= lo && c <= hi {
                        [0.0, 1.0]
                    } else {
                        EMPTY
                    },
                    EMPTY,
                ];
            }
            let (u, v) = ((lo - c) / b, (hi - c) / b);
            return [[u.min(v).max(0.0), u.max(v).min(1.0)], EMPTY];
        }
        if a < 0.0 {
            (a, b, c, lo, hi) = (-a, -b, -c, -hi, -lo);
        }
        let d = b * b - 4.0 * a * (c - hi);
        if d <= 0.0 {
            return [EMPTY; 2];
        }
        let range = roots(a, b, c - hi, d);
        let range = [range[0].max(0.0), range[1].min(1.0)];
        if range[0] >= range[1] {
            return [EMPTY; 2];
        }
        let d = b * b - 4.0 * a * (c - lo);
        if d <= 0.0 {
            return [range, EMPTY];
        }
        let hole = roots(a, b, c - lo, d);
        [
            [range[0], range[1].min(hole[0])],
            [range[0].max(hole[1]), range[1]],
        ]
    }

    fn above(a: f32, b: f32, c: f32) -> [[f32; 2]; 2] {
        let c = c - 0.5;
        if a.abs() < 1e-6 {
            if b.abs() < 1e-8 {
                return [if c >= 0.0 { [0.0, 1.0] } else { EMPTY }, EMPTY];
            }
            let t = -c / b;
            return [
                if b > 0.0 {
                    [t.max(0.0), 1.0]
                } else {
                    [0.0, t.min(1.0)]
                },
                EMPTY,
            ];
        }
        let d = b * b - 4.0 * a * c;
        if d <= 0.0 {
            return [if a > 0.0 { [0.0, 1.0] } else { EMPTY }, EMPTY];
        }
        let pair = roots(a, b, c, d);
        if a > 0.0 {
            [[0.0, pair[0].min(1.0)], [pair[1].max(0.0), 1.0]]
        } else {
            [[pair[0].max(0.0), pair[1].min(1.0)], EMPTY]
        }
    }

    fn local_integral(points: [Point; 3], interval: [f32; 2], right: bool) -> f32 {
        let width = interval[1] - interval[0];
        if width <= 0.0 {
            return 0.0;
        }
        let m = 0.5 * (interval[0] + interval[1]);
        let [p0, p1, p2] = points;
        let tangent: Point =
            std::array::from_fn(|i| 2.0 * ((1.0 - m) * (p1[i] - p0[i]) + m * (p2[i] - p1[i])));
        if right {
            return width * tangent[1];
        }
        let x = (1.0 - m) * ((1.0 - m) * p0[0] + m * p1[0]) + m * ((1.0 - m) * p1[0] + m * p2[0]);
        let a: Point = std::array::from_fn(|i| p0[i] - 2.0 * p1[i] + p2[i]);
        width
            * ((x + 0.5) * tangent[1]
                + width * width / 12.0 * (a[0] * tangent[1] + 2.0 * a[1] * tangent[0]))
    }

    fn interval_flux(points: [Point; 3]) -> f64 {
        let [p0, p1, p2] = points;
        let lo: Point = std::array::from_fn(|i| p0[i].min(p1[i]).min(p2[i]));
        let hi: Point = std::array::from_fn(|i| p0[i].max(p1[i]).max(p2[i]));
        if hi[1] <= -0.5 || lo[1] >= 0.5 || hi[0] <= -0.5 {
            return 0.0;
        }
        let a: Point = std::array::from_fn(|i| p0[i] - 2.0 * p1[i] + p2[i]);
        let b: Point = std::array::from_fn(|i| 2.0 * (p1[i] - p0[i]));
        let ys = slab(a[1], b[1], p0[1], -0.5, 0.5);
        if lo[0] >= 0.5 || (lo[0] >= -0.5 && hi[0] <= 0.5) {
            return ys
                .into_iter()
                .map(|y| f64::from(local_integral(points, y, lo[0] >= 0.5)))
                .sum();
        }
        let mut sum = 0.0_f32;
        for (xs, right) in [
            (slab(a[0], b[0], p0[0], -0.5, 0.5), false),
            (above(a[0], b[0], p0[0]), true),
        ] {
            for x in xs {
                for y in ys {
                    sum += local_integral(points, [x[0].max(y[0]), x[1].min(y[1])], right);
                }
            }
        }
        f64::from(sum)
    }

    fn sorted_reference(points: [Point; 3]) -> f64 {
        let p: [[f64; 2]; 3] = points.map(|p| p.map(f64::from));
        let a: [f64; 2] = std::array::from_fn(|i| p[0][i] - 2.0 * p[1][i] + p[2][i]);
        let b: [f64; 2] = std::array::from_fn(|i| 2.0 * (p[1][i] - p[0][i]));
        let mut cuts = vec![0.0, 1.0];
        for i in 0..2 {
            for edge in [-0.5, 0.5] {
                let c = p[0][i] - edge;
                if a[i].abs() < 1e-14 {
                    if b[i].abs() > 1e-14 {
                        cuts.push(-c / b[i]);
                    }
                } else {
                    let d = b[i] * b[i] - 4.0 * a[i] * c;
                    if d >= 0.0 {
                        cuts.push((-b[i] - d.sqrt()) / (2.0 * a[i]));
                        cuts.push((-b[i] + d.sqrt()) / (2.0 * a[i]));
                    }
                }
            }
        }
        cuts.retain(|&t| (0.0..=1.0).contains(&t));
        cuts.sort_by(f64::total_cmp);
        let point =
            |t: f64| -> [f64; 2] { std::array::from_fn(|i| (a[i] * t + b[i]) * t + p[0][i]) };
        cuts.windows(2)
            .map(|pair| {
                let width = pair[1] - pair[0];
                let midpoint = 0.5 * (pair[0] + pair[1]);
                let p = point(midpoint);
                if p[1] <= -0.5 || p[1] >= 0.5 || p[0] <= -0.5 {
                    return 0.0;
                }
                // Two-point Gauss is exact for the unclamped cubic on each
                // independently sorted and classified interval.
                [-1.0_f64, 1.0]
                    .into_iter()
                    .map(|sign| {
                        let t = midpoint + sign * width / (2.0 * 3.0_f64.sqrt());
                        (point(t)[0] + 0.5).clamp(0.0, 1.0) * (2.0 * a[1] * t + b[1])
                    })
                    .sum::<f64>()
                    * width
                    * 0.5
            })
            .sum()
    }

    fn direct_line_flux(p0: Point, p2: Point) -> f64 {
        let delta: Point = std::array::from_fn(|i| p2[i] - p0[i]);
        let low_y = p0[1].min(p2[1]);
        let high_y = p0[1].max(p2[1]);
        if high_y <= -0.5 || low_y >= 0.5 || delta[1] == 0.0 {
            return 0.0;
        }
        let mut interval = [0.0, 1.0];
        if low_y < -0.5 || high_y > 0.5 {
            let crossings = [(-0.5 - p0[1]) / delta[1], (0.5 - p0[1]) / delta[1]];
            interval = [
                crossings[0].min(crossings[1]).max(0.0),
                crossings[0].max(crossings[1]).min(1.0),
            ];
            if interval[0] >= interval[1] {
                return 0.0;
            }
        }
        let width = interval[1] - interval[0];
        let dy = width * delta[1];
        let midpoint = 0.5 * (interval[0] + interval[1]);
        let x = (1.0 - midpoint) * p0[0] + midpoint * p2[0];
        let half_span = 0.5 * width * delta[0].abs();
        let lo = x - half_span + 0.5;
        let hi = x + half_span + 0.5;
        if hi <= 0.0 {
            return 0.0;
        }
        if lo >= 1.0 {
            return f64::from(dy);
        }
        if lo >= 0.0 && hi <= 1.0 {
            return f64::from(dy * (x + 0.5));
        }
        let (r0, r1) = (lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0));
        f64::from(dy * (0.5 * (r1 - r0) * (r1 + r0) + (hi - lo.max(1.0)).max(0.0)) / (hi - lo))
    }

    #[test]
    fn event_flux_line_kernel_preserves_tiny_slopes_and_clipped_area() {
        let cases = [
            [[-0.5, -0.5], [0.5, 0.5]],
            [[0.5, -0.5], [0.5, 0.5]],
            [[-0.5, -0.5], [-0.5, 0.5]],
            [[-1.0, 0.0], [1.0, 1e-10]],
            [[-1.0, 0.0], [1.0, -1e-10]],
            [[-1e6, 0.0], [1e6, 1e-6]],
            [[-1000.0, -1000.0], [1000.0, 1000.0]],
            [[0.0, -1000.0], [1e-10, 1000.0]],
            [[-1.0, -1.0], [1.0, -1.0]],
            [[0.1, 0.1], [0.1, 0.1]],
        ];
        for [p0, p2] in cases {
            let p1 = std::array::from_fn(|i| 0.5 * (p0[i] + p2[i]));
            let reference = sorted_reference([p0, p1, p2]);
            let tolerance = 1e-4 * reference.abs().max(1e-12);
            assert!(
                (direct_line_flux(p0, p2) - reference).abs() < tolerance,
                "{p0:?}, {p2:?}: {} != {reference}",
                direct_line_flux(p0, p2)
            );
            assert!((direct_line_flux(p2, p0) + reference).abs() < tolerance);
        }
    }

    #[test]
    fn event_flux_handles_tangencies_degeneracy_and_corner_endpoints() {
        let cases = [
            [[-0.5, -0.5], [0.0, 0.0], [0.5, 0.5]],
            [[0.5, -0.5], [0.5, 0.0], [0.5, 0.5]],
            [[-0.5, -0.5], [-0.5, 0.0], [-0.5, 0.5]],
            [[1.5, -0.5], [-0.5, 0.0], [1.5, 0.5]],
            [[-1.5, -0.5], [0.5, 0.0], [-1.5, 0.5]],
            [[-0.5, 1.5], [0.0, -0.5], [0.5, 1.5]],
            [[-0.2, 0.1]; 3],
            [[-1000.0, -1000.0], [0.0, 0.0], [1000.0, 1000.0]],
            [[0.1, -1.0], [0.1000001, 0.0], [0.1, 1.0]],
        ];
        for points in cases {
            let expected = sorted_reference(points);
            assert!(
                (interval_flux(points) - expected).abs() < 1e-4,
                "{points:?}: {} != {expected}",
                interval_flux(points)
            );
            let reversed = [points[2], points[1], points[0]];
            assert!((interval_flux(reversed) + expected).abs() < 1e-4);
        }
    }

    #[test]
    fn event_flux_matches_sorted_integrals_across_random_affine_footprints() {
        let mut seed = 0x5eed1234_u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0
        };
        for i in 0..4000 {
            let scale = [0.001, 0.1, 1.0, 8.0, 128.0, 1000.0][i % 6];
            let angle = random() * std::f32::consts::TAU;
            let shear = 3.0 * random() - 1.5;
            let phase = [random() - 0.5, random() - 0.5];
            let points: [Point; 3] = std::array::from_fn(|_| {
                let x = 2.0 * random() - 1.0;
                let y = 2.0 * random() - 1.0;
                [
                    scale * (angle.cos() * x + (shear - angle.sin()) * y) + phase[0],
                    scale * (angle.sin() * x + angle.cos() * y) + phase[1],
                ]
            });
            let expected = sorted_reference(points);
            let actual = interval_flux(points);
            assert!(
                (actual - expected).abs() < 0.001,
                "case {i}: {points:?}: {actual} != {expected}"
            );
        }
    }
}
