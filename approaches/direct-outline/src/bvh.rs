use std::{
    collections::HashMap,
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::Result;
use gl_timer::GpuTimer;
use glow::HasContext as _;
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

use crate::{Segment, collect_segments};

#[derive(Clone, Copy)]
struct Node {
    bounds: [f32; 4],
    moments: [f32; 6],
    escape: usize,
    segment: Option<Segment>,
}

#[derive(Clone, Copy)]
struct GlyphRange {
    start: usize,
    end: usize,
    bounds: [i16; 4],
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

fn segment_bounds(segment: Segment) -> [f32; 4] {
    [
        segment.p0[0].min(segment.p1[0]).min(segment.p2[0]),
        segment.p0[1].min(segment.p1[1]).min(segment.p2[1]),
        segment.p0[0].max(segment.p1[0]).max(segment.p2[0]),
        segment.p0[1].max(segment.p1[1]).max(segment.p2[1]),
    ]
}

fn union_bounds(segments: &[Segment], indices: &[usize]) -> [f32; 4] {
    let mut bounds = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for &index in indices {
        let b = segment_bounds(segments[index]);
        bounds[0] = bounds[0].min(b[0]);
        bounds[1] = bounds[1].min(b[1]);
        bounds[2] = bounds[2].max(b[2]);
        bounds[3] = bounds[3].max(b[3]);
    }
    bounds
}

fn emit_nodes(nodes: &mut Vec<Node>, segments: &[Segment], indices: &mut [usize]) {
    let root = nodes.len();
    let bounds = union_bounds(segments, indices);
    nodes.push(Node {
        bounds,
        moments: indices.iter().fold([0.0; 6], |mut sum, &index| {
            for (total, value) in sum.iter_mut().zip(segment_moments(segments[index])) {
                *total += value;
            }
            sum
        }),
        escape: 0,
        segment: None,
    });
    if indices.len() == 1 {
        nodes[root].segment = Some(segments[indices[0]]);
        nodes[root].escape = root + 1;
        return;
    }
    let axis = usize::from(bounds[3] - bounds[1] > bounds[2] - bounds[0]);
    indices.sort_unstable_by(|&a, &b| {
        let sa = segments[a];
        let sb = segments[b];
        let ca = (sa.p0[axis] + sa.p1[axis] + sa.p2[axis]) / 3.0;
        let cb = (sb.p0[axis] + sb.p1[axis] + sb.p2[axis]) / 3.0;
        ca.total_cmp(&cb)
    });
    let middle = indices.len() / 2;
    let (left, right) = indices.split_at_mut(middle);
    emit_nodes(nodes, segments, left);
    emit_nodes(nodes, segments, right);
    nodes[root].escape = nodes.len();
}

fn segment_moments(segment: Segment) -> [f32; 6] {
    let p1 = if segment.quadratic {
        segment.p1
    } else {
        [
            0.5 * (segment.p0[0] + segment.p2[0]),
            0.5 * (segment.p0[1] + segment.p2[1]),
        ]
    };
    let a = [
        segment.p0[0] - 2.0 * p1[0] + segment.p2[0],
        segment.p0[1] - 2.0 * p1[1] + segment.p2[1],
    ];
    let b = [2.0 * (p1[0] - segment.p0[0]), 2.0 * (p1[1] - segment.p0[1])];
    let c = segment.p0;
    let ixy = 0.5 * a[0] * a[1]
        + (a[0] * b[1] + 2.0 * b[0] * a[1]) / 3.0
        + 0.5 * b[0] * b[1]
        + c[0] * a[1]
        + c[0] * b[1];
    let endpoint_product = segment.p2[0] * segment.p2[1] - c[0] * c[1];
    [
        0.5 * (segment.p2[0] * segment.p2[0] - c[0] * c[0]),
        ixy,
        endpoint_product - ixy,
        0.5 * (segment.p2[1] * segment.p2[1] - c[1] * c[1]),
        segment.p2[0] - c[0],
        segment.p2[1] - c[1],
    ]
}

fn build_nodes(segments: &[Segment]) -> Vec<Node> {
    if segments.is_empty() {
        return Vec::new();
    }
    let mut indices: Vec<_> = (0..segments.len()).collect();
    let mut nodes = Vec::with_capacity(segments.len() * 2 - 1);
    emit_nodes(&mut nodes, segments, &mut indices);
    nodes
}

pub struct BvhOutlineRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    node_texture: glow::Texture,
    bounds_texture: glow::Texture,
    ranges: HashMap<u16, GlyphRange>,
    nodes: Vec<Node>,
    instances: Vec<Instance>,
    rendered_glyphs: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
    flux_mode: bool,
    compact_bounds: bool,
}

impl BvhOutlineRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_variant(gl, font, layout, false, false)
    }

    fn new_variant(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        flux_mode: bool,
        compact_bounds: bool,
    ) -> Result<Self> {
        let (program, vao, instance_buffer, node_texture, bounds_texture) = unsafe {
            let program = create_program(&gl, flux_mode, compact_bounds)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let texture = gl.create_texture().map_err(anyhow::Error::msg)?;
            let bounds_texture = gl.create_texture().map_err(anyhow::Error::msg)?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer));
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
            (program, vao, buffer, texture, bounds_texture)
        };
        let mut result = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            node_texture,
            bounds_texture,
            ranges: HashMap::new(),
            nodes: Vec::new(),
            instances: Vec::new(),
            rendered_glyphs: 0,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
            flux_mode,
            compact_bounds,
        };
        result.prepare(font, layout)?;
        Ok(result)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Outline BVH",
            description: "One-draw direct outline evaluation with stackless curve-bound traversal",
            resolution_independent: true,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let mut changed = false;
        for glyph in &layout.glyphs {
            if self.ranges.contains_key(&glyph.glyph_id) {
                continue;
            }
            let segments = collect_segments(font, glyph.glyph_id);
            let mut glyph_nodes = build_nodes(&segments);
            let start = self.nodes.len();
            for node in &mut glyph_nodes {
                node.escape += start;
            }
            self.nodes.extend(glyph_nodes);
            let bounds = font
                .face()
                .glyph_bounding_box(ttf_parser::GlyphId(glyph.glyph_id))
                .map(|b| [b.x_min, b.y_min, b.x_max, b.y_max])
                .unwrap_or([0; 4]);
            self.ranges.insert(
                glyph.glyph_id,
                GlyphRange {
                    start,
                    end: self.nodes.len(),
                    bounds,
                },
            );
            changed = true;
        }
        if changed {
            self.upload_nodes()?;
        }
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        for glyph in &scene.glyphs {
            let Some(range) = self.ranges.get(&glyph.glyph_id).copied() else {
                continue;
            };
            if range.start == range.end {
                continue;
            }
            self.instances.push(Instance {
                bounds: range.bounds.map(f32::from),
                range: [range.start as f32, range.end as f32, 0.0, 0.0],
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
            "BVH instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    fn upload_nodes(&mut self) -> Result<()> {
        if self.flux_mode && self.compact_bounds {
            return self.upload_flux_nodes();
        }
        let texels = (self.nodes.len() * 3).max(1);
        let width = texels.next_power_of_two().min(2048);
        let height = texels.div_ceil(width);
        let mut data = vec![0.0f32; width * height * 4];
        for (index, node) in self.nodes.iter().enumerate() {
            let base = index * 12;
            data[base..base + 4].copy_from_slice(&node.bounds);
            if let Some(segment) = node.segment {
                data[base + 4..base + 8].copy_from_slice(&[
                    segment.p0[0],
                    segment.p0[1],
                    segment.p1[0],
                    segment.p1[1],
                ]);
                data[base + 8..base + 12].copy_from_slice(&[
                    segment.p2[0],
                    segment.p2[1],
                    node.escape as f32,
                    if segment.quadratic { 2.0 } else { 1.0 },
                ]);
            } else {
                data[base + 4..base + 8].copy_from_slice(&node.moments[..4]);
                data[base + 8..base + 10].copy_from_slice(&node.moments[4..]);
                data[base + 10] = node.escape as f32;
            }
        }
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.node_texture));
            self.gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                glow::NEAREST as i32,
            );
            self.gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::NEAREST as i32,
            );
            self.gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA32F as i32,
                width as i32,
                height as i32,
                0,
                glow::RGBA,
                glow::FLOAT,
                glow::PixelUnpackData::Slice(Some(bytemuck::cast_slice(&data))),
            );
        }
        self.ledger.set(
            ResourceKind::Texture,
            if self.compact_bounds {
                "flux BVH nodes"
            } else {
                "outline BVH nodes"
            },
            data.len() * size_of::<f32>(),
        );
        Ok(())
    }

    fn upload_flux_nodes(&mut self) -> Result<()> {
        let data_texels = (self.nodes.len() * 2).max(1);
        let data_width = data_texels.next_power_of_two().min(2048);
        let data_height = data_texels.div_ceil(data_width);
        let mut data = vec![0.0f32; data_width * data_height * 4];

        let bounds_texels = self.nodes.len().max(1);
        let bounds_width = bounds_texels.next_power_of_two().min(2048);
        let bounds_height = bounds_texels.div_ceil(bounds_width);
        let mut bounds_data = vec![0.0f32; bounds_width * bounds_height * 4];
        for (index, node) in self.nodes.iter().enumerate() {
            let largest = node
                .bounds
                .iter()
                .copied()
                .map(f32::abs)
                .fold(1.0, f32::max);
            let margin = largest / 512.0 + 1.0;
            bounds_data[index * 4..index * 4 + 4].copy_from_slice(&[
                node.bounds[0] - margin,
                node.bounds[1] - margin,
                node.bounds[2] + margin,
                node.bounds[3] + margin,
            ]);

            let base = index * 8;
            if let Some(segment) = node.segment {
                data[base..base + 4].copy_from_slice(&[
                    segment.p0[0],
                    segment.p0[1],
                    segment.p1[0],
                    segment.p1[1],
                ]);
                data[base + 4..base + 8].copy_from_slice(&[
                    segment.p2[0],
                    segment.p2[1],
                    node.escape as f32,
                    if segment.quadratic { 2.0 } else { 1.0 },
                ]);
            } else {
                data[base..base + 4].copy_from_slice(&node.moments[..4]);
                data[base + 4..base + 6].copy_from_slice(&node.moments[4..]);
                data[base + 6] = node.escape as f32;
            }
        }
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.node_texture));
            for parameter in [glow::TEXTURE_MIN_FILTER, glow::TEXTURE_MAG_FILTER] {
                self.gl
                    .tex_parameter_i32(glow::TEXTURE_2D, parameter, glow::NEAREST as i32);
            }
            self.gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA32F as i32,
                data_width as i32,
                data_height as i32,
                0,
                glow::RGBA,
                glow::FLOAT,
                glow::PixelUnpackData::Slice(Some(bytemuck::cast_slice(&data))),
            );
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.bounds_texture));
            for parameter in [glow::TEXTURE_MIN_FILTER, glow::TEXTURE_MAG_FILTER] {
                self.gl
                    .tex_parameter_i32(glow::TEXTURE_2D, parameter, glow::NEAREST as i32);
            }
            self.gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA16F as i32,
                bounds_width as i32,
                bounds_height as i32,
                0,
                glow::RGBA,
                glow::FLOAT,
                glow::PixelUnpackData::Slice(Some(bytemuck::cast_slice(&bounds_data))),
            );
        }
        self.ledger.set(
            ResourceKind::Texture,
            "flux BVH data",
            data.len() * size_of::<f32>(),
        );
        self.ledger.set(
            ResourceKind::Texture,
            "flux BVH conservative bounds",
            bounds_data.len() * size_of::<u16>(),
        );
        Ok(())
    }

    pub fn render(&self, viewport: [f32; 2]) -> FrameMetrics {
        self.render_frame(RenderFrame {
            camera: orthographic_camera([viewport[0] as u32, viewport[1] as u32]),
            viewport_px: [viewport[0] as u32, viewport[1] as u32],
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
                .bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_buffer));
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
            self.gl.active_texture(glow::TEXTURE0);
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.node_texture));
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_nodes") {
                self.gl.uniform_1_i32(Some(&location), 0);
            }
            if self.flux_mode {
                self.gl.active_texture(glow::TEXTURE1);
                self.gl
                    .bind_texture(glow::TEXTURE_2D, Some(self.bounds_texture));
                if let Some(location) = self.gl.get_uniform_location(self.program, "u_bounds") {
                    self.gl.uniform_1_i32(Some(&location), 1);
                }
                self.gl.active_texture(glow::TEXTURE0);
            }
            self.gl
                .draw_arrays_instanced(glow::TRIANGLES, 0, 6, self.instances.len() as i32);
        }
        timer.end();
        FrameMetrics {
            cpu_prepare: std::time::Duration::from_micros(self.prepare_micros as u64),
            cpu_submit: started.elapsed(),
            glyphs: self.rendered_glyphs,
            draw_calls: u32::from(!self.instances.is_empty()),
            triangles: self.instances.len() * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
            gpu_elapsed: timer.latest(),
        }
    }

    pub fn gpu_bytes(&self) -> usize {
        self.ledger.gpu_bytes()
    }
}

pub struct FluxBvhRenderer {
    inner: BvhOutlineRenderer,
}

impl FluxBvhRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: BvhOutlineRenderer::new_variant(gl, font, layout, true, false)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Flux BVH",
            description: "Stackless bounds traversal with analytic accepted-subtree edge flux",
            resolution_independent: true,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.inner.prepare(font, layout)
    }
    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.inner.update_scene(scene);
    }
    pub fn render(&self, viewport: [f32; 2]) -> FrameMetrics {
        self.inner.render(viewport)
    }
    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.inner.render_frame(frame)
    }
    pub fn gpu_bytes(&self) -> usize {
        self.inner.gpu_bytes()
    }
}

pub struct CompactFluxBvhRenderer {
    inner: BvhOutlineRenderer,
}

impl CompactFluxBvhRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: BvhOutlineRenderer::new_variant(gl, font, layout, true, true)?,
        })
    }
    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Compact flux BVH",
            description: "Full-precision flux data with conservative half-float node bounds",
            resolution_independent: true,
        }
    }
    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.inner.prepare(font, layout)
    }
    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.inner.update_scene(scene);
    }
    pub fn render(&self, viewport: [f32; 2]) -> FrameMetrics {
        self.inner.render(viewport)
    }
    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.inner.render_frame(frame)
    }
    pub fn gpu_bytes(&self) -> usize {
        self.inner.gpu_bytes()
    }
}

impl Renderer for CompactFluxBvhRenderer {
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

impl Renderer for FluxBvhRenderer {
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

impl Drop for BvhOutlineRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.node_texture);
            self.gl.delete_texture(self.bounds_texture);
        }
    }
}

impl Renderer for BvhOutlineRenderer {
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

const VERTEX: &str = include_str!("../shaders/bvh.vert");

const FRAGMENT: &str = include_str!("../shaders/bvh.frag");
const FLUX_VERTEX: &str = include_str!("../shaders/flux-bvh.vert");
const FLUX_FRAGMENT: &str = include_str!("../shaders/flux-bvh.frag");

unsafe fn create_program(
    gl: &glow::Context,
    flux_mode: bool,
    compact_bounds: bool,
) -> Result<glow::Program> {
    unsafe {
        if flux_mode {
            let fragment = if compact_bounds {
                gl_shader::with_defines(FLUX_FRAGMENT, &["#define COMPACT_BOUNDS"])
            } else {
                FLUX_FRAGMENT.into()
            };
            return crate::create_shader_program(
                gl,
                "flux BVH",
                "approaches/direct-outline/shaders/flux-bvh.vert",
                FLUX_VERTEX,
                "approaches/direct-outline/shaders/flux-bvh.frag",
                &fragment,
            );
        }
        crate::create_shader_program(
            gl,
            "outline BVH",
            "approaches/direct-outline/shaders/bvh.vert",
            VERTEX,
            "approaches/direct-outline/shaders/bvh.frag",
            FRAGMENT,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stackless_tree_escapes_every_subtree() {
        let segment = |x: f32| Segment {
            p0: [x, 0.0],
            p1: [x + 0.5, 1.0],
            p2: [x + 1.0, 0.0],
            quadratic: true,
        };
        let nodes = build_nodes(&[segment(0.0), segment(2.0), segment(4.0), segment(6.0)]);
        assert_eq!(nodes.len(), 7);
        assert_eq!(nodes[0].escape, nodes.len());
        assert!(
            nodes
                .iter()
                .enumerate()
                .all(|(index, node)| node.escape > index && node.escape <= nodes.len())
        );
        assert_eq!(
            nodes.iter().filter(|node| node.segment.is_some()).count(),
            4
        );
    }

    #[test]
    fn line_moments_match_closed_form_integrals() {
        let moments = segment_moments(Segment {
            p0: [2.0, 3.0],
            p1: [5.0, 7.0],
            p2: [5.0, 7.0],
            quadratic: false,
        });
        assert_eq!(moments, [10.5, 14.0, 15.0, 20.0, 3.0, 4.0]);
    }
}
