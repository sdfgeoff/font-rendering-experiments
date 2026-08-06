//! Sparse analytic Haar/scaling hierarchy for glyph interior energy.

use std::{
    collections::{HashMap, HashSet},
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use analytic_outline::{AreaMoments, AreaStrip, GlyphArea, OutlineStore, Segment};
use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use gl_timer::GpuTimer;
use glow::{HasContext as _, PixelUnpackData};
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

const MAX_DEPTH: u32 = 8;
const CURVE_RESIDUAL_DEPTH: u32 = 6;
const NODE_TEXTURE_WIDTH: usize = 2048;
const INDEX_BITS: u32 = 21;
const INDEX_MASK: u32 = (1 << INDEX_BITS) - 1;
const COVERAGE_SHIFT: u32 = INDEX_BITS;
const COVERAGE_MASK: u32 = (1 << 10) - 1;
const LEAF_BIT: u32 = 1 << 31;
const RESIDUAL_START_BITS: u32 = 22;
const RESIDUAL_START_MASK: u32 = (1 << RESIDUAL_START_BITS) - 1;
const RESIDUAL_COUNT_MAX: usize = (1 << (32 - RESIDUAL_START_BITS)) - 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct Node {
    children: [u32; 4],
    centroids: [u32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueryMode {
    Haar,
    Integrated,
    Moments,
    CurveResidual,
}

#[derive(Clone, Copy, Debug)]
struct GlyphTree {
    rect: [f32; 4],
    root: u32,
    root_coverage: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    rect: [f32; 4],
    tree: [f32; 4],
    model: [f32; 16],
    color: [f32; 4],
}

pub struct AnalyticHaarRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    node_texture: glow::Texture,
    moment_texture: Option<glow::Texture>,
    residual_index_texture: Option<glow::Texture>,
    strip_texture: Option<glow::Texture>,
    nodes: Vec<Node>,
    residual_ranges: Vec<u32>,
    residual_indices: Vec<u32>,
    strip_texels: Vec<[f32; 4]>,
    glyphs: HashMap<u16, GlyphTree>,
    built_glyphs: HashSet<u16>,
    instances: Vec<Instance>,
    units_per_em: f32,
    node_texture_bytes: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl AnalyticHaarRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_with_query_mode(gl, font, layout, QueryMode::Haar)
    }

    fn new_with_query_mode(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        query_mode: QueryMode,
    ) -> Result<Self> {
        let (
            program,
            vao,
            instance_buffer,
            node_texture,
            moment_texture,
            residual_index_texture,
            strip_texture,
        ) = unsafe {
            let program = create_program(&gl, query_mode)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let instance_buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let node_texture = gl.create_texture().map_err(anyhow::Error::msg)?;
            let moment_texture = (query_mode == QueryMode::Moments)
                .then(|| gl.create_texture().map_err(anyhow::Error::msg))
                .transpose()?;
            let curve_residual = query_mode == QueryMode::CurveResidual;
            let residual_index_texture = curve_residual
                .then(|| gl.create_texture().map_err(anyhow::Error::msg))
                .transpose()?;
            let strip_texture = curve_residual
                .then(|| gl.create_texture().map_err(anyhow::Error::msg))
                .transpose()?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(instance_buffer));
            let stride = size_of::<Instance>() as i32;
            for location in 0..7 {
                gl.enable_vertex_attrib_array(location);
                gl.vertex_attrib_pointer_f32(
                    location,
                    4,
                    glow::FLOAT,
                    false,
                    stride,
                    location as i32 * 16,
                );
                gl.vertex_attrib_divisor(location, 1);
            }
            for texture in std::iter::once(node_texture)
                .chain(moment_texture)
                .chain(residual_index_texture)
                .chain(strip_texture)
            {
                gl.bind_texture(glow::TEXTURE_2D, Some(texture));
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
            }
            (
                program,
                vao,
                instance_buffer,
                node_texture,
                moment_texture,
                residual_index_texture,
                strip_texture,
            )
        };
        let mut renderer = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            node_texture,
            moment_texture,
            residual_index_texture,
            strip_texture,
            nodes: Vec::new(),
            residual_ranges: Vec::new(),
            residual_indices: Vec::new(),
            strip_texels: Vec::new(),
            glyphs: HashMap::new(),
            built_glyphs: HashSet::new(),
            instances: Vec::new(),
            units_per_em: f32::from(font.summary().units_per_em),
            node_texture_bytes: 0,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Analytic Haar tree",
            description: "Sparse analytic area hierarchy; boundary-only refinement",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let mut missing: Vec<_> = layout
            .glyphs
            .iter()
            .map(|glyph| glyph.glyph_id)
            .filter(|id| !self.built_glyphs.contains(id))
            .collect();
        missing.sort_unstable();
        missing.dedup();
        if !missing.is_empty() {
            let outlines = OutlineStore::build(font, missing.iter().copied());
            let padding = f64::from(font.summary().units_per_em) * 0.02;
            for glyph_id in missing {
                self.built_glyphs.insert(glyph_id);
                let Some(outline) = outlines.glyphs.get(&glyph_id) else {
                    continue;
                };
                let rect = [
                    f64::from(outline.bounds[0]) - padding,
                    f64::from(outline.bounds[1]) - padding,
                    f64::from(outline.bounds[0] + outline.bounds[2]) + padding,
                    f64::from(outline.bounds[1] + outline.bounds[3]) + padding,
                ];
                let area = GlyphArea::from_store(&outlines, glyph_id);
                let strip_base = self.strip_texels.len() / 5;
                if self.strip_texture.is_some() {
                    for strip in area.strips() {
                        append_strip_texels(&mut self.strip_texels, *strip, rect);
                    }
                }
                let root_coverage = coverage_in_rect(&area, rect);
                let root = build_node(
                    &area,
                    rect,
                    0,
                    if self.strip_texture.is_some() {
                        CURVE_RESIDUAL_DEPTH
                    } else {
                        MAX_DEPTH
                    },
                    self.moment_texture.is_some(),
                    self.strip_texture.is_some(),
                    strip_base,
                    &mut self.residual_ranges,
                    &mut self.residual_indices,
                    &mut self.nodes,
                )?;
                self.glyphs.insert(
                    glyph_id,
                    GlyphTree {
                        rect: [
                            rect[0] as f32,
                            rect[1] as f32,
                            (rect[2] - rect[0]) as f32,
                            (rect[3] - rect[1]) as f32,
                        ],
                        root,
                        root_coverage,
                    },
                );
            }
            self.upload_nodes();
        }
        self.units_per_em = f32::from(font.summary().units_per_em);
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    fn upload_nodes(&mut self) {
        self.node_texture_bytes = 0;
        let texel_count = self.nodes.len().max(1);
        let width = texel_count.min(NODE_TEXTURE_WIDTH);
        let height = texel_count.div_ceil(width);
        let mut children = vec![[0_u32; 4]; width * height];
        for (target, node) in children.iter_mut().zip(&self.nodes) {
            *target = node.children;
        }
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.node_texture));
            self.gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA32UI as i32,
                width as i32,
                height as i32,
                0,
                glow::RGBA_INTEGER,
                glow::UNSIGNED_INT,
                PixelUnpackData::Slice(Some(bytemuck::cast_slice(&children))),
            );
            if let Some(texture) = self.moment_texture {
                let mut centroids = vec![[0_u32; 4]; width * height];
                for (target, node) in centroids.iter_mut().zip(&self.nodes) {
                    *target = node.centroids;
                }
                self.gl.bind_texture(glow::TEXTURE_2D, Some(texture));
                self.gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RGBA32UI as i32,
                    width as i32,
                    height as i32,
                    0,
                    glow::RGBA_INTEGER,
                    glow::UNSIGNED_INT,
                    PixelUnpackData::Slice(Some(bytemuck::cast_slice(&centroids))),
                );
            }
            if self.strip_texture.is_some() {
                let range_count = self.residual_ranges.len();
                let data_count = (range_count + self.residual_indices.len()).max(1);
                let index_width = data_count.min(NODE_TEXTURE_WIDTH);
                let index_height = data_count.div_ceil(index_width);
                let mut indices = vec![0_u32; index_width * index_height];
                for (target, packed) in indices.iter_mut().zip(&self.residual_ranges) {
                    let start = (*packed & RESIDUAL_START_MASK) as usize + range_count;
                    let count = *packed >> RESIDUAL_START_BITS;
                    *target = start as u32 | (count << RESIDUAL_START_BITS);
                }
                indices[range_count..range_count + self.residual_indices.len()]
                    .copy_from_slice(&self.residual_indices);
                self.gl
                    .bind_texture(glow::TEXTURE_2D, self.residual_index_texture);
                self.gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::R32UI as i32,
                    index_width as i32,
                    index_height as i32,
                    0,
                    glow::RED_INTEGER,
                    glow::UNSIGNED_INT,
                    PixelUnpackData::Slice(Some(bytemuck::cast_slice(&indices))),
                );

                let strip_count = self.strip_texels.len().max(1);
                let strip_width = strip_count.min(NODE_TEXTURE_WIDTH);
                let strip_height = strip_count.div_ceil(strip_width);
                let mut strips = vec![[0.0_f32; 4]; strip_width * strip_height];
                strips[..self.strip_texels.len()].copy_from_slice(&self.strip_texels);
                self.gl.bind_texture(glow::TEXTURE_2D, self.strip_texture);
                self.gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RGBA32F as i32,
                    strip_width as i32,
                    strip_height as i32,
                    0,
                    glow::RGBA,
                    glow::FLOAT,
                    PixelUnpackData::Slice(Some(bytemuck::cast_slice(&strips))),
                );
                self.node_texture_bytes +=
                    indices.len() * size_of::<u32>() + strips.len() * size_of::<[f32; 4]>();
            }
        }
        self.node_texture_bytes += children.len()
            * size_of::<[u32; 4]>()
            * if self.moment_texture.is_some() { 2 } else { 1 };
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        self.instances.reserve(scene.glyphs.len());
        for glyph in &scene.glyphs {
            let Some(tree) = self.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            self.instances.push(Instance {
                rect: tree.rect,
                tree: [tree.root as f32, tree.root_coverage, MAX_DEPTH as f32, 0.0],
                model: glyph.model,
                color: glyph.color,
            });
        }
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
            ResourceKind::Texture,
            "analytic Haar nodes",
            self.node_texture_bytes,
        );
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "analytic Haar instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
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
            self.gl.active_texture(glow::TEXTURE0);
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.node_texture));
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_nodes") {
                self.gl.uniform_1_i32(Some(&location), 0);
            }
            if let Some(texture) = self.moment_texture {
                self.gl.active_texture(glow::TEXTURE1);
                self.gl.bind_texture(glow::TEXTURE_2D, Some(texture));
                if let Some(location) = self.gl.get_uniform_location(self.program, "u_moments") {
                    self.gl.uniform_1_i32(Some(&location), 1);
                }
            }
            if self.strip_texture.is_some() {
                self.gl.active_texture(glow::TEXTURE1);
                self.gl
                    .bind_texture(glow::TEXTURE_2D, self.residual_index_texture);
                if let Some(location) = self.gl.get_uniform_location(self.program, "u_indices") {
                    self.gl.uniform_1_i32(Some(&location), 1);
                }
                self.gl.active_texture(glow::TEXTURE2);
                self.gl.bind_texture(glow::TEXTURE_2D, self.strip_texture);
                if let Some(location) = self.gl.get_uniform_location(self.program, "u_strips") {
                    self.gl.uniform_1_i32(Some(&location), 2);
                }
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
            // Texture-unit selection is shared GL state. Keep the renderer
            // contract neutral for single-texture techniques that bind the
            // current unit without selecting it explicitly.
            self.gl.active_texture(glow::TEXTURE0);
        }
        timer.end();
        FrameMetrics {
            cpu_prepare: std::time::Duration::from_micros(self.prepare_micros as u64),
            cpu_submit: started.elapsed(),
            gpu_elapsed: timer.latest(),
            glyphs: self.instances.len(),
            draw_calls: u32::from(!self.instances.is_empty()),
            triangles: self.instances.len() * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
        }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

impl Renderer for AnalyticHaarRenderer {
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

impl Drop for AnalyticHaarRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.node_texture);
            if let Some(texture) = self.moment_texture {
                self.gl.delete_texture(texture);
            }
            if let Some(texture) = self.residual_index_texture {
                self.gl.delete_texture(texture);
            }
            if let Some(texture) = self.strip_texture {
                self.gl.delete_texture(texture);
            }
        }
    }
}

/// Exact rectangle-energy traversal over the same sparse analytic tree.
pub struct IntegratedAreaTreeRenderer(AnalyticHaarRenderer);

impl IntegratedAreaTreeRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(AnalyticHaarRenderer::new_with_query_mode(
            gl,
            font,
            layout,
            QueryMode::Integrated,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Integrated area tree",
            description: "Sparse analytic energy tree; direct pixel-footprint traversal",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.0.prepare(font, layout)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.0.update_scene(scene);
    }

    pub fn render(&self, viewport: [f32; 2]) -> FrameMetrics {
        self.0.render(viewport)
    }

    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.0.render_frame(frame)
    }

    pub fn node_count(&self) -> usize {
        self.0.node_count()
    }
}

/// Direct area traversal whose cutoff cells retain exact first moments.
pub struct MomentAreaTreeRenderer(AnalyticHaarRenderer);

impl MomentAreaTreeRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(AnalyticHaarRenderer::new_with_query_mode(
            gl,
            font,
            layout,
            QueryMode::Moments,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Moment area tree",
            description: "Analytic area tree with first-moment residual reconstruction",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.0.prepare(font, layout)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.0.update_scene(scene);
    }

    pub fn render(&self, viewport: [f32; 2]) -> FrameMetrics {
        self.0.render(viewport)
    }

    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.0.render_frame(frame)
    }

    pub fn node_count(&self) -> usize {
        self.0.node_count()
    }
}

impl Renderer for MomentAreaTreeRenderer {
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

impl Renderer for IntegratedAreaTreeRenderer {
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

/// Sparse area hierarchy with exact original-curve integration at boundary leaves.
pub struct CurveResidualTreeRenderer(AnalyticHaarRenderer);

impl CurveResidualTreeRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(AnalyticHaarRenderer::new_with_query_mode(
            gl,
            font,
            layout,
            QueryMode::CurveResidual,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Curve-residual area tree",
            description: "Sparse exact-area tree; original curves resolve magnified boundary leaves",
            resolution_independent: true,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.0.prepare(font, layout)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.0.update_scene(scene);
    }

    pub fn render(&self, viewport: [f32; 2]) -> FrameMetrics {
        self.0.render(viewport)
    }

    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.0.render_frame(frame)
    }
}

impl Renderer for CurveResidualTreeRenderer {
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

fn coverage_in_rect(area: &GlyphArea, rect: [f64; 4]) -> f32 {
    let rect_area = (rect[2] - rect[0]) * (rect[3] - rect[1]);
    if rect_area <= 0.0 {
        return 0.0;
    }
    (area.covered_area(rect) / rect_area).clamp(0.0, 1.0) as f32
}

fn coverage_and_centroid(area: &GlyphArea, rect: [f64; 4]) -> (f32, u32) {
    let rect_area = (rect[2] - rect[0]) * (rect[3] - rect[1]);
    if rect_area <= 0.0 {
        return (0.0, pack_centroid([0.5, 0.5]));
    }
    let AreaMoments {
        area: covered,
        x,
        y,
        ..
    } = area.covered_moments(rect);
    let coverage = (covered / rect_area).clamp(0.0, 1.0) as f32;
    if covered <= rect_area * 1.0e-12 {
        return (coverage, pack_centroid([0.5, 0.5]));
    }
    let centroid = [
        ((x / covered - rect[0]) / (rect[2] - rect[0])).clamp(0.0, 1.0) as f32,
        ((y / covered - rect[1]) / (rect[3] - rect[1])).clamp(0.0, 1.0) as f32,
    ];
    (coverage, pack_centroid(centroid))
}

fn pack_centroid(centroid: [f32; 2]) -> u32 {
    let x = (centroid[0].clamp(0.0, 1.0) * u16::MAX as f32).round() as u32;
    let y = (centroid[1].clamp(0.0, 1.0) * u16::MAX as f32).round() as u32;
    x | (y << 16)
}

fn child_rect(rect: [f64; 4], quadrant: usize) -> [f64; 4] {
    let middle_x = 0.5 * (rect[0] + rect[2]);
    let middle_y = 0.5 * (rect[1] + rect[3]);
    let right = quadrant & 1 != 0;
    let top = quadrant & 2 != 0;
    [
        if right { middle_x } else { rect[0] },
        if top { middle_y } else { rect[1] },
        if right { rect[2] } else { middle_x },
        if top { rect[3] } else { middle_y },
    ]
}

fn encode_child(coverage: f32, child: Option<u32>) -> u32 {
    let quantized = (coverage.clamp(0.0, 1.0) * COVERAGE_MASK as f32).round() as u32;
    let mut code = quantized << COVERAGE_SHIFT;
    if let Some(index) = child {
        code |= index & INDEX_MASK;
    } else {
        code |= LEAF_BIT;
    }
    code
}

#[cfg(test)]
fn decode_coverage(code: u32) -> f32 {
    ((code >> COVERAGE_SHIFT) & COVERAGE_MASK) as f32 / COVERAGE_MASK as f32
}

#[allow(clippy::too_many_arguments)]
fn build_node(
    area: &GlyphArea,
    rect: [f64; 4],
    depth: u32,
    max_depth: u32,
    include_moments: bool,
    include_curve_residuals: bool,
    strip_base: usize,
    residual_ranges: &mut Vec<u32>,
    residual_indices: &mut Vec<u32>,
    nodes: &mut Vec<Node>,
) -> Result<u32> {
    if nodes.len() > INDEX_MASK as usize {
        bail!("analytic Haar tree exceeded its {}-node index", INDEX_MASK);
    }
    let index = nodes.len() as u32;
    nodes.push(Node::default());
    let mut children = [0; 4];
    let mut centroids = [0; 4];
    for (quadrant, code) in children.iter_mut().enumerate() {
        let child_bounds = child_rect(rect, quadrant);
        let (coverage, centroid) = if include_moments {
            coverage_and_centroid(area, child_bounds)
        } else {
            (
                coverage_in_rect(area, child_bounds),
                pack_centroid([0.5, 0.5]),
            )
        };
        centroids[quadrant] = centroid;
        let partial = coverage > 1.0e-7 && coverage < 1.0 - 1.0e-7;
        let child = if partial && depth + 1 < max_depth {
            Some(build_node(
                area,
                child_bounds,
                depth + 1,
                max_depth,
                include_moments,
                include_curve_residuals,
                strip_base,
                residual_ranges,
                residual_indices,
                nodes,
            )?)
        } else {
            None
        };
        if include_curve_residuals && partial && child.is_none() {
            let start = residual_indices.len();
            for (strip_index, strip) in area.strips().iter().enumerate() {
                if strip.y_max > child_bounds[1]
                    && strip.y_min < child_bounds[3]
                    && strip.x_max > child_bounds[0]
                    && strip.x_min < child_bounds[2]
                {
                    residual_indices.push((strip_base + strip_index) as u32);
                }
            }
            let count = residual_indices.len() - start;
            if start > RESIDUAL_START_MASK as usize || count > RESIDUAL_COUNT_MAX {
                bail!("curve residual index range exceeds packed metadata");
            }
            if residual_ranges.len() >= INDEX_MASK as usize {
                bail!("curve residual range count exceeds leaf index");
            }
            let range_index = residual_ranges.len() as u32;
            residual_ranges.push(start as u32 | ((count as u32) << RESIDUAL_START_BITS));
            *code = encode_child(coverage, child) | (range_index + 1);
            continue;
        }
        *code = encode_child(coverage, child);
    }
    nodes[index as usize] = Node {
        children,
        centroids,
    };
    Ok(index)
}

fn append_strip_texels(output: &mut Vec<[f32; 4]>, strip: AreaStrip, root: [f64; 4]) {
    let normalize = |point: [f32; 2]| {
        [
            ((f64::from(point[0]) - root[0]) / (root[2] - root[0])) as f32,
            ((f64::from(point[1]) - root[1]) / (root[3] - root[1])) as f32,
        ]
    };
    let mut append_segment = |segment: Segment| {
        let p0 = normalize(segment.p0());
        let control = normalize(segment.control());
        let p2 = normalize(segment.p2());
        output.push([p0[0], p0[1], control[0], control[1]]);
        output.push([p2[0], p2[1], f32::from(segment.is_quadratic()), 0.0]);
    };
    append_segment(strip.left);
    append_segment(strip.right);
    output.push([
        ((strip.y_min - root[1]) / (root[3] - root[1])) as f32,
        ((strip.y_max - root[1]) / (root[3] - root[1])) as f32,
        ((strip.x_min - root[0]) / (root[2] - root[0])) as f32,
        ((strip.x_max - root[0]) / (root[2] - root[0])) as f32,
    ]);
}

unsafe fn create_program(gl: &glow::Context, query_mode: QueryMode) -> Result<glow::Program> {
    const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_rect;
layout(location=1) in vec4 i_tree;
layout(location=2) in vec4 i_model0;
layout(location=3) in vec4 i_model1;
layout(location=4) in vec4 i_model2;
layout(location=5) in vec4 i_model3;
layout(location=6) in vec4 i_color;
uniform mat4 u_view;
uniform mat4 u_projection;
out vec2 v_uv;
out vec4 v_color;
flat out uint v_root;
flat out float v_root_coverage;
const vec2 CORNERS[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
void main(){
    vec2 corner=CORNERS[gl_VertexID];
    vec2 p=i_rect.xy+corner*i_rect.zw;
    mat4 model=mat4(i_model0,i_model1,i_model2,i_model3);
    gl_Position=u_projection*u_view*model*vec4(p,0.0,1.0);
    v_uv=corner;v_color=i_color;v_root=uint(i_tree.x+0.5);v_root_coverage=i_tree.y;
}"#;
    const FRAGMENT_SOURCE: &str = r#"#version 330 core
uniform usampler2D u_nodes;
#ifdef MOMENT_QUERY
uniform usampler2D u_moments;
#endif
#ifdef CURVE_RESIDUAL_QUERY
uniform usampler2D u_indices;
uniform sampler2D u_strips;
#endif
in vec2 v_uv;
in vec4 v_color;
flat in uint v_root;
flat in float v_root_coverage;
out vec4 color;
const uint INDEX_MASK=(1u<<21u)-1u;
const uint COVERAGE_MASK=(1u<<10u)-1u;
const uint LEAF_BIT=1u<<31u;
uvec4 loadNode(uint index){uint width=uint(textureSize(u_nodes,0).x);return texelFetch(u_nodes,ivec2(index%width,index/width),0);}
#ifdef MOMENT_QUERY
uvec4 loadMoments(uint index){uint width=uint(textureSize(u_moments,0).x);return texelFetch(u_moments,ivec2(index%width,index/width),0);}
#endif
#ifdef CURVE_RESIDUAL_QUERY
uint loadIndex(uint index){uint width=uint(textureSize(u_indices,0).x);return texelFetch(u_indices,ivec2(index%width,index/width),0).r;}
vec4 loadStrip(uint index){uint width=uint(textureSize(u_strips,0).x);return texelFetch(u_strips,ivec2(index%width,index/width),0);}
#endif
uint selectChild(uvec4 node,uint quadrant){return quadrant==0u?node.x:(quadrant==1u?node.y:(quadrant==2u?node.z:node.w));}
float coverageOf(uint code){return float((code>>21u)&COVERAGE_MASK)/float(COVERAGE_MASK);}
float treeCell(vec2 uv,int targetDepth){
    if(any(lessThan(uv,vec2(0.0)))||any(greaterThanEqual(uv,vec2(1.0))))return 0.0;
    if(targetDepth<=0)return v_root_coverage;
    uint nodeIndex=v_root;vec2 p=uv;
    for(int depth=0;depth<8;depth++){
        uvec2 quadrantBits=uvec2(p.x>=0.5?1u:0u,p.y>=0.5?1u:0u);
        uint code=selectChild(loadNode(nodeIndex),quadrantBits.x+2u*quadrantBits.y);
        float coverage=coverageOf(code);
        if(depth+1>=targetDepth||(code&LEAF_BIT)!=0u)return coverage;
        nodeIndex=code&INDEX_MASK;p=fract(p*2.0);
    }
    return 0.0;
}
float filteredLevel(vec2 uv,int level){
    float scale=exp2(float(level));vec2 coordinate=uv*scale-vec2(0.5),base=floor(coordinate),f=fract(coordinate);
    float a=treeCell((base+vec2(0.5,0.5))/scale,level);
    float b=treeCell((base+vec2(1.5,0.5))/scale,level);
    float c=treeCell((base+vec2(0.5,1.5))/scale,level);
    float d=treeCell((base+vec2(1.5,1.5))/scale,level);
    return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
}
float intersectionArea(vec4 a,vec4 b){
    vec2 extent=max(min(a.zw,b.zw)-max(a.xy,b.xy),vec2(0.0));return extent.x*extent.y;
}
#ifdef CURVE_RESIDUAL_QUERY
vec2 curvePoint(vec4 q0,vec4 q1,float t){vec2 a=q0.xy,c=q1.xy;if(q1.z<0.5)return mix(a,c,t);return mix(mix(a,q0.zw,t),mix(q0.zw,c,t),t);}
float curveTAtY(vec4 q0,vec4 q1,float y){
    vec2 a=q0.xy,b=q0.zw,c=q1.xy;if(q1.z<0.5)return clamp((y-a.y)/(c.y-a.y),0.0,1.0);
    float qa=a.y-2.0*b.y+c.y,qb=2.0*(b.y-a.y),qc=a.y-y,t;
    if(abs(qa)<1e-7)t=-qc/qb;else{float root=sqrt(max(qb*qb-4.0*qa*qc,0.0));float t0=(-qb-root)/(2.0*qa),t1=(-qb+root)/(2.0*qa);t=(t0>=-0.0001&&t0<=1.0001)?t0:t1;}
    return clamp(t,0.0,1.0);
}
float curveX(vec4 q0,vec4 q1,float y){return curvePoint(q0,q1,curveTAtY(q0,q1,y)).x;}
float integralXdyAt(vec4 q0,vec4 q1,float t){
    vec2 p0=q0.xy,p2=q1.xy;if(q1.z<0.5){float dx=p2.x-p0.x,dy=p2.y-p0.y;return dy*(p0.x*t+0.5*dx*t*t);}
    vec2 p1=q0.zw;float ax=p0.x-2.0*p1.x+p2.x,bx=2.0*(p1.x-p0.x),ay=p0.y-2.0*p1.y+p2.y,by=2.0*(p1.y-p0.y);
    float c0=p0.x*by,c1=2.0*p0.x*ay+bx*by,c2=2.0*bx*ay+ax*by,c3=2.0*ax*ay,t2=t*t,t3=t2*t,t4=t2*t2;
    return c0*t+0.5*c1*t2+(c2/3.0)*t3+0.25*c3*t4;
}
float integralXdy(vec4 q0,vec4 q1,float y0,float y1){float t0=curveTAtY(q0,q1,y0),t1=curveTAtY(q0,q1,y1);return integralXdyAt(q0,q1,t1)-integralXdyAt(q0,q1,t0);}
void addCut(float y,float y0,float y1,inout float cuts[10],inout int count){if(y<=y0+1e-7||y>=y1-1e-7||count>=10)return;for(int i=0;i<count;i++)if(abs(cuts[i]-y)<1e-7)return;cuts[count++]=y;}
void addXRoots(vec4 q0,vec4 q1,float edge,float y0,float y1,inout float cuts[10],inout int count){
    vec2 p0=q0.xy,p1=q0.zw,p2=q1.xy;if(q1.z<0.5){float d=p2.x-p0.x;if(abs(d)>1e-7){float t=(edge-p0.x)/d;if(t>0.0&&t<1.0)addCut(curvePoint(q0,q1,t).y,y0,y1,cuts,count);}return;}
    float a=p0.x-2.0*p1.x+p2.x,b=2.0*(p1.x-p0.x),c=p0.x-edge;if(abs(a)<1e-7){if(abs(b)>1e-7){float t=-c/b;if(t>0.0&&t<1.0)addCut(curvePoint(q0,q1,t).y,y0,y1,cuts,count);}return;}
    float d=b*b-4.0*a*c;if(d<0.0)return;float root=sqrt(d),t0=(-b-root)/(2.0*a),t1=(-b+root)/(2.0*a);if(t0>0.0&&t0<1.0)addCut(curvePoint(q0,q1,t0).y,y0,y1,cuts,count);if(t1>0.0&&t1<1.0)addCut(curvePoint(q0,q1,t1).y,y0,y1,cuts,count);
}
float clampedCurveIntegral(vec4 q0,vec4 q1,float y0,float y1,float x0,float x1){float x=curveX(q0,q1,0.5*(y0+y1));if(x<=x0)return x0*(y1-y0);if(x>=x1)return x1*(y1-y0);return integralXdy(q0,q1,y0,y1);}
float stripArea(vec4 l0,vec4 l1,vec4 r0,vec4 r1,float y0,float y1,float x0,float x1){
    float cuts[10];int count=2;cuts[0]=y0;cuts[1]=y1;addXRoots(l0,l1,x0,y0,y1,cuts,count);addXRoots(l0,l1,x1,y0,y1,cuts,count);addXRoots(r0,r1,x0,y0,y1,cuts,count);addXRoots(r0,r1,x1,y0,y1,cuts,count);
    for(int i=1;i<10;i++){if(i>=count)break;float value=cuts[i];int j=i-1;for(;j>=0;j--){if(cuts[j]<=value)break;cuts[j+1]=cuts[j];}cuts[j+1]=value;}
    float area=0.0;for(int i=0;i<9;i++){if(i+1>=count)break;float ya=cuts[i],yb=cuts[i+1],ym=0.5*(ya+yb);vec4 left0=l0,left1=l1,right0=r0,right1=r1;if(curveX(left0,left1,ym)>curveX(right0,right1,ym)){left0=r0;left1=r1;right0=l0;right1=l1;}area+=max(clampedCurveIntegral(right0,right1,ya,yb,x0,x1)-clampedCurveIntegral(left0,left1,ya,yb,x0,x1),0.0);}return area;
}
float exactLeafArea(vec4 query,uint packedMeta){
    uint start=packedMeta&((1u<<22u)-1u),count=packedMeta>>22u;float area=0.0;
    for(uint i=0u;i<count;i++){uint base=loadIndex(start+i)*5u;vec4 bounds=loadStrip(base+4u);float y0=max(query.y,bounds.x),y1=min(query.w,bounds.y);if(y0>=y1||query.z<=bounds.z||query.x>=bounds.w)continue;area+=stripArea(loadStrip(base),loadStrip(base+1u),loadStrip(base+2u),loadStrip(base+3u),y0,y1,query.x,query.z);}
    return area;
}
#endif
float residualArea(vec4 query,vec4 bounds,float coverage,uint packedCentroid){
    vec2 extent=bounds.zw-bounds.xy;
    vec2 lo=clamp((query.xy-bounds.xy)/extent,vec2(0.0),vec2(1.0));
    vec2 hi=clamp((query.zw-bounds.xy)/extent,vec2(0.0),vec2(1.0));
    vec2 span=max(hi-lo,vec2(0.0));float normalizedArea=span.x*span.y;
#ifdef MOMENT_QUERY
    vec2 centerOfEnergy=vec2(float(packedCentroid&65535u),float(packedCentroid>>16u))/65535.0;
    vec2 slope=12.0*coverage*(centerOfEnergy-vec2(0.5));
    vec2 centeredIntegral=0.5*(hi*hi-lo*lo)-0.5*span;
    float estimate=coverage*normalizedArea+slope.x*centeredIntegral.x*span.y+slope.y*centeredIntegral.y*span.x;
    return clamp(estimate,0.0,normalizedArea)*extent.x*extent.y;
#else
    return coverage*normalizedArea*extent.x*extent.y;
#endif
}
float integratedTree(vec2 center,vec2 footprint){
    vec4 query=vec4(center-0.5*footprint,center+0.5*footprint);
    float queryArea=max(footprint.x*footprint.y,1e-12),sum=0.0;
    uint nodeStack[32];vec4 boundsStack[32];int stackSize=1;
    nodeStack[0]=v_root;boundsStack[0]=vec4(0.0,0.0,1.0,1.0);
    for(int visit=0;visit<96;visit++){
        if(stackSize<=0)break;
        stackSize--;uint nodeIndex=nodeStack[stackSize];vec4 bounds=boundsStack[stackSize];
        vec2 middle=0.5*(bounds.xy+bounds.zw);uvec4 node=loadNode(nodeIndex);
#ifdef MOMENT_QUERY
        uvec4 moments=loadMoments(nodeIndex);
#endif
        for(int quadrant=0;quadrant<4;quadrant++){
            bool right=(quadrant&1)!=0,top=(quadrant&2)!=0;
            vec4 childBounds=vec4(right?middle.x:bounds.x,top?middle.y:bounds.y,right?bounds.z:middle.x,top?bounds.w:middle.y);
            float overlap=intersectionArea(query,childBounds);if(overlap<=0.0)continue;
            uint code=selectChild(node,uint(quadrant));float coverage=coverageOf(code);
            vec2 childExtent=childBounds.zw-childBounds.xy;float childArea=childExtent.x*childExtent.y;
            bool contained=overlap>=childArea-1e-10,leaf=(code&LEAF_BIT)!=0u;
            uint encodedMoment=0u;
#ifdef MOMENT_QUERY
            encodedMoment=selectChild(moments,uint(quadrant));
#endif
            uint encodedResidual=0u;
#ifdef CURVE_RESIDUAL_QUERY
            if(leaf&&(code&INDEX_MASK)!=0u)encodedResidual=loadIndex((code&INDEX_MASK)-1u);
#endif
            bool subpixel=all(lessThanEqual(childExtent,footprint*0.5));
            if(contained)sum+=coverage*overlap;
#ifdef CURVE_RESIDUAL_QUERY
            else if(subpixel)sum+=residualArea(query,childBounds,coverage,encodedMoment);
            else if(leaf&&encodedResidual!=0u)sum+=exactLeafArea(vec4(max(query.xy,childBounds.xy),min(query.zw,childBounds.zw)),encodedResidual);
            else if(leaf||stackSize>=31||visit>=95)sum+=residualArea(query,childBounds,coverage,encodedMoment);
#else
            else if(leaf||subpixel||stackSize>=31||visit>=95)sum+=residualArea(query,childBounds,coverage,encodedMoment);
#endif
            else{nodeStack[stackSize]=code&INDEX_MASK;boundsStack[stackSize]=childBounds;stackSize++;}
        }
    }
    return clamp(sum/queryArea,0.0,1.0);
}
void main(){
    vec2 footprint=abs(dFdx(v_uv))+abs(dFdy(v_uv));
#if defined(INTEGRATED_QUERY) || defined(MOMENT_QUERY) || defined(CURVE_RESIDUAL_QUERY)
    float alpha=integratedTree(v_uv,footprint)*v_color.a;
#else
    float level=clamp(-log2(max(max(footprint.x,footprint.y),1e-8))+1.0,0.0,8.0);
    int coarse=int(floor(level)),fine=min(coarse+1,8);
    float alpha=mix(filteredLevel(v_uv,coarse),filteredLevel(v_uv,fine),fract(level))*v_color.a;
#endif
    color=vec4(v_color.rgb*alpha,alpha);
}"#;
    unsafe {
        let define = match query_mode {
            QueryMode::Haar => "",
            QueryMode::Integrated => "\n#define INTEGRATED_QUERY",
            QueryMode::Moments => "\n#define MOMENT_QUERY",
            QueryMode::CurveResidual => "\n#define CURVE_RESIDUAL_QUERY",
        };
        let fragment = FRAGMENT_SOURCE.replacen(
            "#version 330 core",
            &format!("#version 330 core{define}"),
            1,
        );
        let program = gl.create_program().map_err(anyhow::Error::msg)?;
        for (kind, source) in [
            (glow::VERTEX_SHADER, VERTEX),
            (glow::FRAGMENT_SHADER, fragment.as_str()),
        ] {
            let shader = gl.create_shader(kind).map_err(anyhow::Error::msg)?;
            gl.shader_source(shader, source);
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                let log = gl.get_shader_info_log(shader);
                gl.delete_shader(shader);
                gl.delete_program(program);
                bail!("analytic Haar shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("analytic Haar shader link failed: {log}");
        }
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use analytic_outline::Segment;

    use super::*;

    #[test]
    fn packed_children_preserve_coverage_and_index() {
        let code = encode_child(0.375, Some(12345));
        assert_eq!(code & INDEX_MASK, 12345);
        assert_eq!(code & LEAF_BIT, 0);
        assert!((decode_coverage(code) - 0.375).abs() <= 1.0 / COVERAGE_MASK as f32);
        assert_ne!(encode_child(1.0, None) & LEAF_BIT, 0);
    }

    #[test]
    fn tree_refines_only_a_rectangle_boundary() {
        let area = GlyphArea::from_segments(&[
            Segment::line([0.0, 0.0], [1.0, 0.0]),
            Segment::line([1.0, 0.0], [1.0, 1.0]),
            Segment::line([1.0, 1.0], [0.0, 1.0]),
            Segment::line([0.0, 1.0], [0.0, 0.0]),
        ]);
        let mut nodes = Vec::new();
        build_node(
            &area,
            [-0.25, -0.25, 1.25, 1.25],
            0,
            MAX_DEPTH,
            false,
            false,
            0,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut nodes,
        )
        .unwrap();
        assert!(
            nodes.len() < 4096,
            "tree unexpectedly dense: {}",
            nodes.len()
        );
        let root_average = nodes[0]
            .children
            .iter()
            .map(|code| decode_coverage(*code))
            .sum::<f32>()
            / 4.0;
        assert!((root_average - 4.0 / 9.0).abs() < 0.002);
    }
}
