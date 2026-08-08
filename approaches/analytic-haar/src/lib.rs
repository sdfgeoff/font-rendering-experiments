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
    ResourceLedger, affine_model_rows, layout_scene, orthographic_camera,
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
    Spline,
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
    model_rows: [f32; 12],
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
            for location in 0..6 {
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
                model_rows: affine_model_rows(glyph.model),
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

/// Compact-support linear B-spline reconstruction over exact dyadic areas.
pub struct SplineAreaTreeRenderer(AnalyticHaarRenderer);

impl SplineAreaTreeRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(AnalyticHaarRenderer::new_with_query_mode(
            gl,
            font,
            layout,
            QueryMode::Spline,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Spline area tree",
            description: "Sparse exact-area tree with analytic compact-support tent filtering",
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

impl Renderer for SplineAreaTreeRenderer {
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
    const VERTEX: &str = include_str!("../shaders/tree.vert");
    const FRAGMENT_SOURCE: &str = include_str!("../shaders/tree.frag");
    unsafe {
        let (name, defines): (&str, &[&str]) = match query_mode {
            QueryMode::Haar => ("analytic Haar tree", &[]),
            QueryMode::Spline => ("spline area tree", &["#define SPLINE_QUERY"]),
            QueryMode::Integrated => ("integrated area tree", &["#define INTEGRATED_QUERY"]),
            QueryMode::Moments => ("moment area tree", &["#define MOMENT_QUERY"]),
            QueryMode::CurveResidual => (
                "curve-residual area tree",
                &["#define CURVE_RESIDUAL_QUERY"],
            ),
        };
        let fragment = gl_shader::with_defines(FRAGMENT_SOURCE, defines);
        gl_shader::create_program(
            gl,
            name,
            &[
                gl_shader::ShaderSource::new(
                    glow::VERTEX_SHADER,
                    "vertex",
                    "approaches/analytic-haar/shaders/tree.vert",
                    VERTEX,
                ),
                gl_shader::ShaderSource::new(
                    glow::FRAGMENT_SHADER,
                    "fragment",
                    "approaches/analytic-haar/shaders/tree.frag",
                    &fragment,
                ),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use analytic_outline::Segment;

    use super::*;

    fn tent(x: f64) -> f64 {
        (1.0 - x.abs()).max(0.0)
    }

    fn tent_antiderivative(x: f64) -> f64 {
        if x <= -1.0 {
            0.0
        } else if x < 0.0 {
            0.5 * (x + 1.0).powi(2)
        } else if x < 1.0 {
            1.0 - 0.5 * (1.0 - x).powi(2)
        } else {
            1.0
        }
    }

    fn tent_average_weight(lo: f64, hi: f64, center: f64) -> f64 {
        (tent_antiderivative(hi - center) - tent_antiderivative(lo - center)) / (hi - lo)
    }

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

    #[test]
    fn tent_antiderivative_matches_dense_numerical_integration() {
        for (lo, hi) in [(-1.5, -0.2), (-0.8, 0.3), (-0.25, 0.75), (0.2, 1.4)] {
            let analytic = tent_antiderivative(hi) - tent_antiderivative(lo);
            let samples = 200_000;
            let step = (hi - lo) / samples as f64;
            let numerical = (0..samples)
                .map(|sample| tent(lo + (sample as f64 + 0.5) * step) * step)
                .sum::<f64>();
            assert!((analytic - numerical).abs() < 1.0e-10);
        }
    }

    #[test]
    fn four_tents_reproduce_a_constant_for_sub_two_cell_footprints() {
        for (lo, hi) in [
            (-0.7_f64, 0.1_f64),
            (0.2, 1.7),
            (2.499, 3.501),
            (8.1, 9.999),
        ] {
            let first = (lo - 0.5).floor() as i32;
            let weight = (0..4)
                .map(|offset| tent_average_weight(lo, hi, f64::from(first + offset) + 0.5))
                .sum::<f64>();
            assert!((weight - 1.0).abs() < 1.0e-12, "[{lo}, {hi}] => {weight}");
        }
    }

    #[test]
    fn tent_footprint_weights_are_symmetric() {
        let lo = 3.1;
        let hi = 3.9;
        let center = 3.5;
        assert!(
            (tent_average_weight(lo, hi, center - 1.0) - tent_average_weight(lo, hi, center + 1.0))
                .abs()
                < 1.0e-12
        );
    }
}
