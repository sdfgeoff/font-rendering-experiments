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

use crate::{Segment, collect_segments};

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

fn affine_model_rows(model: [f32; 16]) -> [f32; 12] {
    debug_assert!(model[3].abs() < 1.0e-6);
    debug_assert!(model[7].abs() < 1.0e-6);
    debug_assert!(model[11].abs() < 1.0e-6);
    debug_assert!((model[15] - 1.0).abs() < 1.0e-6);
    [
        model[0], model[4], model[8], model[12], model[1], model[5], model[9], model[13], model[2],
        model[6], model[10], model[14],
    ]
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
        Self::new_variant(gl, font, layout, false, false, false)
    }

    fn new_variant(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        polygon_union: bool,
        half_precision: bool,
        packed_10bit: bool,
    ) -> Result<Self> {
        let (program, vao, instance_buffer, segment_texture) = unsafe {
            let program = create_program(&gl, polygon_union, packed_10bit)?;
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
            inner: EdgeFluxRenderer::new_variant(gl, font, layout, true, false, false)?,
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
            inner: EdgeFluxRenderer::new_variant(gl, font, layout, false, true, false)?,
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
            inner: EdgeFluxRenderer::new_variant(gl, font, layout, false, false, true)?,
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
        let fragment = if polygon_union {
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
            "edge flux integration",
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
                    "approaches/direct-outline/shaders/edge-flux.frag",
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
}
