//! Fixed-cost analytic area/centroid mip grids for TTF glyphs.

use std::{
    collections::{HashMap, HashSet},
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use analytic_outline::{GlyphArea, OutlineStore};
use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use gl_timer::GpuTimer;
use glow::{HasContext as _, PixelUnpackData};
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

const GRID_SIZE: usize = 64;
const LEVELS: usize = 7;

#[derive(Clone, Copy, Debug)]
struct Cell {
    coverage: f64,
    centroid: [f64; 2],
    second: [f64; 3],
    third: [f64; 4],
}

impl Default for Cell {
    fn default() -> Self {
        Self {
            coverage: 0.0,
            centroid: [0.5, 0.5],
            second: [0.0; 3],
            third: [0.0; 4],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reconstruction {
    Linear,
    Edge,
    Quadratic,
    FullQuadratic,
    PackedFullQuadratic,
    Cubic,
}

#[derive(Clone, Copy, Debug)]
struct GlyphGrid {
    bounds: [f32; 4],
    layer: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    bounds: [f32; 4],
    metadata: [f32; 4],
    model: [f32; 16],
    color: [f32; 4],
}

pub struct MomentGridRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    texture: glow::Texture,
    second_texture: Option<glow::Texture>,
    third_texture: Option<glow::Texture>,
    grids: HashMap<u16, GlyphGrid>,
    built_glyphs: HashSet<u16>,
    chains: Vec<Vec<Vec<Cell>>>,
    instances: Vec<Instance>,
    texture_bytes: usize,
    reconstruction: Reconstruction,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl MomentGridRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_with_reconstruction(gl, font, layout, Reconstruction::Linear)
    }

    fn new_with_reconstruction(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        reconstruction: Reconstruction,
    ) -> Result<Self> {
        let (program, vao, instance_buffer, texture, second_texture, third_texture) = unsafe {
            let program = create_program(&gl, reconstruction)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let instance_buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let texture = gl.create_texture().map_err(anyhow::Error::msg)?;
            let second_texture = if matches!(
                reconstruction,
                Reconstruction::FullQuadratic | Reconstruction::Cubic
            ) {
                Some(gl.create_texture().map_err(anyhow::Error::msg)?)
            } else {
                None
            };
            let third_texture = if reconstruction == Reconstruction::Cubic {
                Some(gl.create_texture().map_err(anyhow::Error::msg)?)
            } else {
                None
            };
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
            gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(texture));
            gl.tex_parameter_i32(
                glow::TEXTURE_2D_ARRAY,
                glow::TEXTURE_MIN_FILTER,
                glow::NEAREST as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D_ARRAY,
                glow::TEXTURE_MAG_FILTER,
                glow::NEAREST as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D_ARRAY,
                glow::TEXTURE_MAX_LEVEL,
                (LEVELS - 1) as i32,
            );
            if let Some(second_texture) = second_texture {
                gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(second_texture));
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D_ARRAY,
                    glow::TEXTURE_MIN_FILTER,
                    glow::NEAREST as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D_ARRAY,
                    glow::TEXTURE_MAG_FILTER,
                    glow::NEAREST as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D_ARRAY,
                    glow::TEXTURE_MAX_LEVEL,
                    (LEVELS - 1) as i32,
                );
            }
            if let Some(third_texture) = third_texture {
                gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(third_texture));
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D_ARRAY,
                    glow::TEXTURE_MIN_FILTER,
                    glow::NEAREST as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D_ARRAY,
                    glow::TEXTURE_MAG_FILTER,
                    glow::NEAREST as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D_ARRAY,
                    glow::TEXTURE_MAX_LEVEL,
                    (LEVELS - 1) as i32,
                );
            }
            (
                program,
                vao,
                instance_buffer,
                texture,
                second_texture,
                third_texture,
            )
        };
        let mut renderer = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            texture,
            second_texture,
            third_texture,
            grids: HashMap::new(),
            built_glyphs: HashSet::new(),
            chains: Vec::new(),
            instances: Vec::new(),
            texture_bytes: 0,
            reconstruction,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Moment grid",
            description: "Fixed-cost analytic area/centroid mip grid",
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
                let layer = self.chains.len();
                self.chains.push(build_chain(
                    &area,
                    rect,
                    match self.reconstruction {
                        Reconstruction::Cubic => 3,
                        Reconstruction::Quadratic
                        | Reconstruction::FullQuadratic
                        | Reconstruction::PackedFullQuadratic => 2,
                        Reconstruction::Linear | Reconstruction::Edge => 1,
                    },
                ));
                self.grids.insert(
                    glyph_id,
                    GlyphGrid {
                        bounds: [
                            rect[0] as f32,
                            rect[1] as f32,
                            (rect[2] - rect[0]) as f32,
                            (rect[3] - rect[1]) as f32,
                        ],
                        layer,
                    },
                );
            }
            self.upload()?;
        }
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    fn upload(&mut self) -> Result<()> {
        let layers = self.chains.len().max(1);
        self.texture_bytes = 0;
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D_ARRAY, Some(self.texture));
            self.gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            for level in 0..LEVELS {
                let size = GRID_SIZE >> level;
                if self.reconstruction == Reconstruction::PackedFullQuadratic {
                    let mut packed = vec![0_u16; size * size * layers * 3];
                    for (layer, chain) in self.chains.iter().enumerate() {
                        for (index, cell) in chain[level].iter().enumerate() {
                            let target = (layer * size * size + index) * 3;
                            packed[target] = u16::from(quantize(cell.coverage))
                                | (u16::from(quantize(cell.centroid[0])) << 8);
                            packed[target + 1] = u16::from(quantize(cell.centroid[1]))
                                | (u16::from(quantize(cell.second[0] * 4.0)) << 8);
                            packed[target + 2] = u16::from(quantize(cell.second[1] * 4.0))
                                | (u16::from(quantize(cell.second[2] * 2.0 + 0.5)) << 8);
                        }
                    }
                    self.gl.tex_image_3d(
                        glow::TEXTURE_2D_ARRAY,
                        level as i32,
                        glow::RGB16UI as i32,
                        size as i32,
                        size as i32,
                        layers as i32,
                        0,
                        glow::RGB_INTEGER,
                        glow::UNSIGNED_SHORT,
                        PixelUnpackData::Slice(Some(bytemuck::cast_slice(&packed))),
                    );
                    self.texture_bytes += packed.len() * size_of::<u16>();
                    continue;
                }
                let channels = if self.reconstruction == Reconstruction::Quadratic {
                    4
                } else {
                    3
                };
                let mut bytes = vec![0_u8; size * size * layers * channels];
                for (layer, chain) in self.chains.iter().enumerate() {
                    for (index, cell) in chain[level].iter().enumerate() {
                        let target = (layer * size * size + index) * channels;
                        bytes[target] = quantize(cell.coverage);
                        bytes[target + 1] = quantize(cell.centroid[0]);
                        bytes[target + 2] = quantize(cell.centroid[1]);
                        if self.reconstruction == Reconstruction::Quadratic {
                            bytes[target + 3] = quantize((cell.second[0] + cell.second[1]) * 2.0);
                        }
                    }
                }
                self.gl.tex_image_3d(
                    glow::TEXTURE_2D_ARRAY,
                    level as i32,
                    if self.reconstruction == Reconstruction::Quadratic {
                        glow::RGBA8 as i32
                    } else {
                        glow::RGB8 as i32
                    },
                    size as i32,
                    size as i32,
                    layers as i32,
                    0,
                    if self.reconstruction == Reconstruction::Quadratic {
                        glow::RGBA
                    } else {
                        glow::RGB
                    },
                    glow::UNSIGNED_BYTE,
                    PixelUnpackData::Slice(Some(&bytes)),
                );
                self.texture_bytes += bytes.len();

                if let Some(second_texture) = self.second_texture {
                    let mut second_bytes = vec![0_u8; size * size * layers * 3];
                    for (layer, chain) in self.chains.iter().enumerate() {
                        for (index, cell) in chain[level].iter().enumerate() {
                            let target = (layer * size * size + index) * 3;
                            second_bytes[target] = quantize(cell.second[0] * 4.0);
                            second_bytes[target + 1] = quantize(cell.second[1] * 4.0);
                            second_bytes[target + 2] = quantize(cell.second[2] * 2.0 + 0.5);
                        }
                    }
                    self.gl
                        .bind_texture(glow::TEXTURE_2D_ARRAY, Some(second_texture));
                    self.gl.tex_image_3d(
                        glow::TEXTURE_2D_ARRAY,
                        level as i32,
                        glow::RGB8 as i32,
                        size as i32,
                        size as i32,
                        layers as i32,
                        0,
                        glow::RGB,
                        glow::UNSIGNED_BYTE,
                        PixelUnpackData::Slice(Some(&second_bytes)),
                    );
                    self.texture_bytes += second_bytes.len();
                    self.gl
                        .bind_texture(glow::TEXTURE_2D_ARRAY, Some(self.texture));
                }
                if let Some(third_texture) = self.third_texture {
                    let mut third_bytes = vec![0_u8; size * size * layers * 4];
                    for (layer, chain) in self.chains.iter().enumerate() {
                        for (index, cell) in chain[level].iter().enumerate() {
                            let target = (layer * size * size + index) * 4;
                            for component in 0..4 {
                                third_bytes[target + component] =
                                    quantize(cell.third[component] * 4.0 + 0.5);
                            }
                        }
                    }
                    self.gl
                        .bind_texture(glow::TEXTURE_2D_ARRAY, Some(third_texture));
                    self.gl.tex_image_3d(
                        glow::TEXTURE_2D_ARRAY,
                        level as i32,
                        glow::RGBA8 as i32,
                        size as i32,
                        size as i32,
                        layers as i32,
                        0,
                        glow::RGBA,
                        glow::UNSIGNED_BYTE,
                        PixelUnpackData::Slice(Some(&third_bytes)),
                    );
                    self.texture_bytes += third_bytes.len();
                    self.gl
                        .bind_texture(glow::TEXTURE_2D_ARRAY, Some(self.texture));
                }
            }
        }
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        self.instances.reserve(scene.glyphs.len());
        for glyph in &scene.glyphs {
            let Some(grid) = self.grids.get(&glyph.glyph_id) else {
                continue;
            };
            self.instances.push(Instance {
                bounds: grid.bounds,
                metadata: [grid.layer as f32, 0.0, 0.0, 0.0],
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
            "analytic moment-grid texture array",
            self.texture_bytes,
        );
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "moment-grid instances",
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
                .bind_texture(glow::TEXTURE_2D_ARRAY, Some(self.texture));
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_grid") {
                self.gl.uniform_1_i32(Some(&location), 0);
            }
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_packed_grid") {
                self.gl.uniform_1_i32(Some(&location), 0);
            }
            if let Some(second_texture) = self.second_texture {
                self.gl.active_texture(glow::TEXTURE1);
                self.gl
                    .bind_texture(glow::TEXTURE_2D_ARRAY, Some(second_texture));
                if let Some(location) = self.gl.get_uniform_location(self.program, "u_second") {
                    self.gl.uniform_1_i32(Some(&location), 1);
                }
            }
            if let Some(third_texture) = self.third_texture {
                self.gl.active_texture(glow::TEXTURE2);
                self.gl
                    .bind_texture(glow::TEXTURE_2D_ARRAY, Some(third_texture));
                if let Some(location) = self.gl.get_uniform_location(self.program, "u_third") {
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
}

impl Renderer for MomentGridRenderer {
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

impl Drop for MomentGridRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.texture);
            if let Some(second_texture) = self.second_texture {
                self.gl.delete_texture(second_texture);
            }
            if let Some(third_texture) = self.third_texture {
                self.gl.delete_texture(third_texture);
            }
        }
    }
}

/// Reconstructs each moment cell as an area-matched oriented half-plane.
pub struct MomentEdgeGridRenderer(MomentGridRenderer);

impl MomentEdgeGridRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(MomentGridRenderer::new_with_reconstruction(
            gl,
            font,
            layout,
            Reconstruction::Edge,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Moment edge grid",
            description: "Area-matched half-plane reconstruction from analytic moments",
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
}

impl Renderer for MomentEdgeGridRenderer {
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

/// Reconstructs a quadratic density matching zeroth, first, and radial second moments.
pub struct SecondMomentGridRenderer(MomentGridRenderer);

impl SecondMomentGridRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(MomentGridRenderer::new_with_reconstruction(
            gl,
            font,
            layout,
            Reconstruction::Quadratic,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Second-moment grid",
            description: "Quadratic density fitted to exact zeroth, first, and radial moments",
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
}

impl Renderer for SecondMomentGridRenderer {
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

/// Reconstructs a general quadratic density from the full symmetric moment tensor.
pub struct FullMomentGridRenderer(MomentGridRenderer);

impl FullMomentGridRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(MomentGridRenderer::new_with_reconstruction(
            gl,
            font,
            layout,
            Reconstruction::FullQuadratic,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Full-moment grid",
            description: "Anisotropic quadratic density fitted to the exact second-moment tensor",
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
}

impl Renderer for FullMomentGridRenderer {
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

/// Packs all six full-moment channels into one integer texture fetch.
pub struct PackedMomentGridRenderer(MomentGridRenderer);

impl PackedMomentGridRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(MomentGridRenderer::new_with_reconstruction(
            gl,
            font,
            layout,
            Reconstruction::PackedFullQuadratic,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Packed full-moment grid",
            description: "One-fetch RGB16UI encoding of the complete analytic moment tensor",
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
}

impl Renderer for PackedMomentGridRenderer {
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

/// Reconstructs a complete cubic density from exact moments through degree three.
pub struct CubicMomentGridRenderer(MomentGridRenderer);

impl CubicMomentGridRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(MomentGridRenderer::new_with_reconstruction(
            gl,
            font,
            layout,
            Reconstruction::Cubic,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Cubic-moment grid",
            description: "Complete closed-form cubic density fitted to ten exact area moments",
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
}

impl Renderer for CubicMomentGridRenderer {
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

fn build_chain(area: &GlyphArea, rect: [f64; 4], moment_order: u8) -> Vec<Vec<Cell>> {
    let width = rect[2] - rect[0];
    let height = rect[3] - rect[1];
    let mut base = Vec::with_capacity(GRID_SIZE * GRID_SIZE);
    for y in 0..GRID_SIZE {
        for x in 0..GRID_SIZE {
            let bounds = [
                rect[0] + width * x as f64 / GRID_SIZE as f64,
                rect[1] + height * y as f64 / GRID_SIZE as f64,
                rect[0] + width * (x + 1) as f64 / GRID_SIZE as f64,
                rect[1] + height * (y + 1) as f64 / GRID_SIZE as f64,
            ];
            let moments = match moment_order {
                3 => area.covered_third_moments(bounds),
                2 => area.covered_second_moments(bounds),
                _ => area.covered_moments(bounds),
            };
            let cell_area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]);
            let coverage = (moments.area / cell_area).clamp(0.0, 1.0);
            let centroid = if moments.area > cell_area * 1.0e-12 {
                [
                    ((moments.x / moments.area - bounds[0]) / (bounds[2] - bounds[0]))
                        .clamp(0.0, 1.0),
                    ((moments.y / moments.area - bounds[1]) / (bounds[3] - bounds[1]))
                        .clamp(0.0, 1.0),
                ]
            } else {
                [0.5, 0.5]
            };
            let center = [0.5 * (bounds[0] + bounds[2]), 0.5 * (bounds[1] + bounds[3])];
            let centered_xx =
                moments.xx - 2.0 * center[0] * moments.x + center[0].powi(2) * moments.area;
            let centered_yy =
                moments.yy - 2.0 * center[1] * moments.y + center[1].powi(2) * moments.area;
            let centered_xy = moments.xy - center[0] * moments.y - center[1] * moments.x
                + center[0] * center[1] * moments.area;
            let centered_xxx = moments.xxx - 3.0 * center[0] * moments.xx
                + 3.0 * center[0].powi(2) * moments.x
                - center[0].powi(3) * moments.area;
            let centered_yyy = moments.yyy - 3.0 * center[1] * moments.yy
                + 3.0 * center[1].powi(2) * moments.y
                - center[1].powi(3) * moments.area;
            let centered_xxy = moments.xxy - center[1] * moments.xx - 2.0 * center[0] * moments.xy
                + 2.0 * center[0] * center[1] * moments.x
                + center[0].powi(2) * moments.y
                - center[0].powi(2) * center[1] * moments.area;
            let centered_xyy = moments.xyy - center[0] * moments.yy - 2.0 * center[1] * moments.xy
                + 2.0 * center[0] * center[1] * moments.y
                + center[1].powi(2) * moments.x
                - center[0] * center[1].powi(2) * moments.area;
            let cell_width = bounds[2] - bounds[0];
            let cell_height = bounds[3] - bounds[1];
            base.push(Cell {
                coverage,
                centroid,
                second: [
                    (centered_xx / cell_width.powi(2) / cell_area).clamp(0.0, 0.25),
                    (centered_yy / cell_height.powi(2) / cell_area).clamp(0.0, 0.25),
                    (centered_xy / (cell_width * cell_height) / cell_area).clamp(-0.25, 0.25),
                ],
                third: if moment_order >= 3 {
                    [
                        centered_xxx / cell_width.powi(3) / cell_area,
                        centered_yyy / cell_height.powi(3) / cell_area,
                        centered_xxy / (cell_width.powi(2) * cell_height) / cell_area,
                        centered_xyy / (cell_width * cell_height.powi(2)) / cell_area,
                    ]
                    .map(|value| value.clamp(-0.125, 0.125))
                } else {
                    [0.0; 4]
                },
            });
        }
    }
    let mut chain = vec![base];
    for level in 1..LEVELS {
        let child_size = GRID_SIZE >> (level - 1);
        let size = child_size / 2;
        let child = &chain[level - 1];
        let mut parent = vec![Cell::default(); size * size];
        for y in 0..size {
            for x in 0..size {
                let mut energy = 0.0;
                let mut first = [0.0; 2];
                let mut second = [0.0; 3];
                let mut third = [0.0; 4];
                for quadrant in 0..4 {
                    let right = quadrant & 1;
                    let top = (quadrant >> 1) & 1;
                    let value = child[(2 * y + top) * child_size + 2 * x + right];
                    energy += value.coverage;
                    first[0] += value.coverage * (0.5 * right as f64 + 0.5 * value.centroid[0]);
                    first[1] += value.coverage * (0.5 * top as f64 + 0.5 * value.centroid[1]);
                    let sign_x = if right == 0 { -1.0 } else { 1.0 };
                    let sign_y = if top == 0 { -1.0 } else { 1.0 };
                    second[0] += 0.25 * value.second[0]
                        + 0.25 * sign_x * value.coverage * (value.centroid[0] - 0.5)
                        + 0.0625 * value.coverage;
                    second[1] += 0.25 * value.second[1]
                        + 0.25 * sign_y * value.coverage * (value.centroid[1] - 0.5)
                        + 0.0625 * value.coverage;
                    second[2] += 0.25 * value.second[2]
                        + 0.125 * sign_y * value.coverage * (value.centroid[0] - 0.5)
                        + 0.125 * sign_x * value.coverage * (value.centroid[1] - 0.5)
                        + 0.0625 * sign_x * sign_y * value.coverage;
                    let centered_first = [
                        value.coverage * (value.centroid[0] - 0.5),
                        value.coverage * (value.centroid[1] - 0.5),
                    ];
                    third[0] += 0.125 * value.third[0]
                        + 0.1875 * sign_x * value.second[0]
                        + 0.09375 * centered_first[0]
                        + 0.015625 * sign_x * value.coverage;
                    third[1] += 0.125 * value.third[1]
                        + 0.1875 * sign_y * value.second[1]
                        + 0.09375 * centered_first[1]
                        + 0.015625 * sign_y * value.coverage;
                    third[2] += 0.125 * value.third[2]
                        + 0.0625 * sign_y * value.second[0]
                        + 0.125 * sign_x * value.second[2]
                        + 0.0625 * sign_x * sign_y * centered_first[0]
                        + 0.03125 * centered_first[1]
                        + 0.015625 * sign_y * value.coverage;
                    third[3] += 0.125 * value.third[3]
                        + 0.0625 * sign_x * value.second[1]
                        + 0.125 * sign_y * value.second[2]
                        + 0.0625 * sign_x * sign_y * centered_first[1]
                        + 0.03125 * centered_first[0]
                        + 0.015625 * sign_x * value.coverage;
                }
                parent[y * size + x] = Cell {
                    coverage: 0.25 * energy,
                    centroid: if energy > 1.0e-12 {
                        [first[0] / energy, first[1] / energy]
                    } else {
                        [0.5, 0.5]
                    },
                    second: [0.25 * second[0], 0.25 * second[1], 0.25 * second[2]],
                    third: [
                        0.25 * third[0],
                        0.25 * third[1],
                        0.25 * third[2],
                        0.25 * third[3],
                    ],
                };
            }
        }
        chain.push(parent);
    }
    chain
}

fn quantize(value: f64) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_bounds;
layout(location=1) in vec4 i_metadata;
layout(location=2) in vec4 i_model0;
layout(location=3) in vec4 i_model1;
layout(location=4) in vec4 i_model2;
layout(location=5) in vec4 i_model3;
layout(location=6) in vec4 i_color;
uniform mat4 u_view;
uniform mat4 u_projection;
out vec2 v_uv;
out vec4 v_color;
flat out int v_layer;
const vec2 CORNERS[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
void main(){
    vec2 corner=CORNERS[gl_VertexID];vec2 p=i_bounds.xy+corner*i_bounds.zw;
    mat4 model=mat4(i_model0,i_model1,i_model2,i_model3);
    gl_Position=u_projection*u_view*model*vec4(p,0.0,1.0);
    v_uv=corner;v_color=i_color;v_layer=int(i_metadata.x+0.5);
}"#;

const FRAGMENT: &str = r#"#version 330 core
#ifdef PACKED_FULL_MOMENT
uniform usampler2DArray u_packed_grid;
#else
uniform sampler2DArray u_grid;
#endif
#if defined(FULL_SECOND_MOMENT) || defined(CUBIC_MOMENT)
uniform sampler2DArray u_second;
#endif
#ifdef CUBIC_MOMENT
uniform sampler2DArray u_third;
#endif
in vec2 v_uv;
in vec4 v_color;
flat in int v_layer;
out vec4 color;
float projectedCdf(float z,vec2 coefficient){
    float a=max(coefficient.x,coefficient.y),b=min(coefficient.x,coefficient.y);
    if(a<1e-8)return float(z>=0.0);
    if(b<1e-8)return clamp(z/a+0.5,0.0,1.0);
    float edge=b/(2.0*a),limit=0.5*(a+b);
    if(z<=-limit)return 0.0;if(z>=limit)return 1.0;
    if(z< -0.5*(a-b)){float q=z+limit;return q*q/(2.0*a*b);}
    if(z> 0.5*(a-b)){float q=limit-z;return 1.0-q*q/(2.0*a*b);}
    return clamp(z/a+0.5,edge,1.0-edge);
}
float projectedInverse(float coverage,vec2 coefficient){
    float a=max(coefficient.x,coefficient.y),b=min(coefficient.x,coefficient.y);
    if(a<1e-8)return 0.0;if(b<1e-8)return a*(coverage-0.5);
    float edge=b/(2.0*a),limit=0.5*(a+b);
    if(coverage<edge)return -limit+sqrt(max(2.0*a*b*coverage,0.0));
    if(coverage>1.0-edge)return limit-sqrt(max(2.0*a*b*(1.0-coverage),0.0));
    return a*(coverage-0.5);
}
float halfPlaneResidual(vec2 lo,vec2 hi,vec4 moments){
    vec2 span=max(hi-lo,vec2(0.0));float area=span.x*span.y;
    if(moments.x<=0.0)return 0.0;if(moments.x>=1.0)return area;
    vec2 direction=moments.yz-vec2(0.5);
    if(length(direction)<1.0/255.0)return moments.x*area;
    vec2 normal=-normalize(direction);
    float threshold=projectedInverse(moments.x,abs(normal));
    vec2 center=0.5*(lo+hi);
    float localThreshold=threshold-dot(normal,center-vec2(0.5));
    return projectedCdf(localThreshold,abs(normal*span))*area;
}
float intersectionMoment(vec4 query,ivec2 cell,int dimension,int level){
    if(any(lessThan(cell,ivec2(0)))||any(greaterThanEqual(cell,ivec2(dimension))))return 0.0;
    vec4 bounds=vec4(vec2(cell)/float(dimension),vec2(cell+ivec2(1))/float(dimension));
    vec2 extent=bounds.zw-bounds.xy;
    vec2 lo=clamp((query.xy-bounds.xy)/extent,vec2(0.0),vec2(1.0));
    vec2 hi=clamp((query.zw-bounds.xy)/extent,vec2(0.0),vec2(1.0));
    vec2 span=max(hi-lo,vec2(0.0));float area=span.x*span.y;
    if(area<=0.0)return 0.0;
#ifdef PACKED_FULL_MOMENT
    uvec3 packedValues=texelFetch(u_packed_grid,ivec3(cell,v_layer),level).rgb;
    vec4 moments=vec4(float(packedValues.x&255u),float((packedValues.x>>8)&255u),float(packedValues.y&255u),0.0)/255.0;
    vec3 second=vec3(0.25*float((packedValues.y>>8)&255u)/255.0,0.25*float(packedValues.z&255u)/255.0,0.5*float((packedValues.z>>8)&255u)/255.0-0.25);
#else
    vec4 moments=texelFetch(u_grid,ivec3(cell,v_layer),level);
#endif
#ifdef EDGE_RECONSTRUCTION
    return halfPlaneResidual(lo,hi,moments)*extent.x*extent.y;
#else
    vec2 slope=12.0*moments.x*(moments.yz-vec2(0.5));
    vec2 centeredIntegral=0.5*(hi*hi-lo*lo)-0.5*span;
    float estimate=moments.x*area+slope.x*centeredIntegral.x*span.y+slope.y*centeredIntegral.y*span.x;
#ifdef SECOND_MOMENT
    vec2 centeredLo=lo-vec2(0.5),centeredHi=hi-vec2(0.5);
    vec2 secondIntegral=(centeredHi*centeredHi*centeredHi-centeredLo*centeredLo*centeredLo)/3.0;
    float radialIntegral=secondIntegral.x*span.y+secondIntegral.y*span.x-area/6.0;
    float curvature=90.0*(0.5*moments.w-moments.x/6.0);
    estimate+=curvature*radialIntegral;
#endif
#if defined(FULL_SECOND_MOMENT) || defined(PACKED_FULL_MOMENT) || defined(CUBIC_MOMENT)
#if defined(FULL_SECOND_MOMENT) || defined(CUBIC_MOMENT)
    vec3 encodedSecond=texelFetch(u_second,ivec3(cell,v_layer),level).rgb;
    vec3 second=vec3(0.25*encodedSecond.xy,0.5*encodedSecond.z-0.25);
#endif
    vec2 centeredLo=lo-vec2(0.5),centeredHi=hi-vec2(0.5);
    vec2 secondIntegral=(centeredHi*centeredHi*centeredHi-centeredLo*centeredLo*centeredLo)/3.0;
    vec2 quadraticIntegral=vec2(secondIntegral.x*span.y,secondIntegral.y*span.x)-area/12.0;
    vec2 curvature=180.0*(second.xy-vec2(moments.x/12.0));
    float crossCurvature=144.0*second.z;
    estimate+=dot(curvature,quadraticIntegral)+crossCurvature*centeredIntegral.x*centeredIntegral.y;
#endif
#ifdef CUBIC_MOMENT
    vec4 third=0.25*texelFetch(u_third,ivec3(cell,v_layer),level)-vec4(0.125);
    vec2 first=moments.x*(moments.yz-vec2(0.5));
    vec2 fourthIntegral=(centeredHi*centeredHi*centeredHi*centeredHi-centeredLo*centeredLo*centeredLo*centeredLo)/4.0;
    vec2 legendre3Integral=fourthIntegral-0.15*centeredIntegral;
    vec2 legendre2Integral=secondIntegral-span/12.0;
    vec2 cubic=2800.0*(third.xy-0.15*first);
    vec2 mixed=2160.0*(third.zw-vec2(first.y,first.x)/12.0);
    estimate+=cubic.x*legendre3Integral.x*span.y+cubic.y*legendre3Integral.y*span.x;
    estimate+=mixed.x*legendre2Integral.x*centeredIntegral.y+mixed.y*centeredIntegral.x*legendre2Integral.y;
#endif
    return clamp(estimate,0.0,area)*extent.x*extent.y;
#endif
}
void main(){
    vec2 footprint=abs(dFdx(v_uv))+abs(dFdy(v_uv));
    float maximum=max(footprint.x,footprint.y);
    int level=int(clamp(floor(log2(max(maximum*64.0,1.0)))-1.0,0.0,6.0));
    int dimension=64>>level;vec4 query=vec4(v_uv-0.5*footprint,v_uv+0.5*footprint);
    ivec2 first=ivec2(floor(query.xy*float(dimension)));float sum=0.0;
    for(int y=0;y<5;y++)for(int x=0;x<5;x++)sum+=intersectionMoment(query,first+ivec2(x,y),dimension,level);
    float alpha=clamp(sum/max(footprint.x*footprint.y,1e-12),0.0,1.0)*v_color.a;
    color=vec4(v_color.rgb*alpha,alpha);
}"#;

unsafe fn create_program(
    gl: &glow::Context,
    reconstruction: Reconstruction,
) -> Result<glow::Program> {
    unsafe {
        let define = match reconstruction {
            Reconstruction::Linear => "",
            Reconstruction::Edge => "\n#define EDGE_RECONSTRUCTION",
            Reconstruction::Quadratic => "\n#define SECOND_MOMENT",
            Reconstruction::FullQuadratic => "\n#define FULL_SECOND_MOMENT",
            Reconstruction::PackedFullQuadratic => "\n#define PACKED_FULL_MOMENT",
            Reconstruction::Cubic => "\n#define CUBIC_MOMENT",
        };
        let fragment = FRAGMENT.replacen(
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
                bail!("moment-grid shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("moment-grid shader link failed: {log}");
        }
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use analytic_outline::Segment;

    #[test]
    fn hierarchy_preserves_rectangle_energy_and_centroid() {
        let area = GlyphArea::from_segments(&[
            Segment::line([0.0, 0.0], [1.0, 0.0]),
            Segment::line([1.0, 0.0], [1.0, 1.0]),
            Segment::line([1.0, 1.0], [0.0, 1.0]),
            Segment::line([0.0, 1.0], [0.0, 0.0]),
        ]);
        let chain = build_chain(&area, [-0.5, -0.5, 1.5, 1.5], 3);
        let root = chain.last().unwrap()[0];
        assert!((root.coverage - 0.25).abs() < 1.0e-9);
        assert!((root.centroid[0] - 0.5).abs() < 1.0e-9);
        assert!((root.centroid[1] - 0.5).abs() < 1.0e-9);
        assert!((root.second[0] - 1.0 / 192.0).abs() < 1.0e-8);
        assert!((root.second[1] - 1.0 / 192.0).abs() < 1.0e-8);
        assert!(root.second[2].abs() < 1.0e-8);
        assert!(root.third.iter().all(|value| value.abs() < 1.0e-8));
    }
}
