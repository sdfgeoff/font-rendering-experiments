//! Fixed-resolution alpha-atlas baseline.
//!
//! Glyphs are rasterized once at 48 px and scaled as quads. This is deliberately
//! fast and compact, but loses detail far away from its design resolution.

use std::{
    collections::HashMap,
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use fontdue::{Font, FontSettings, Metrics};
use gl_timer::GpuTimer;
use glow::{HasContext, PixelUnpackData};
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, affine_model_rows, layout_scene, orthographic_camera,
};

mod scale_cache;
pub use scale_cache::ScaleCacheRenderer;

const BITMAP_DESIGN_PX: f32 = 48.0;
const BITMAP_ATLAS_WIDTH: usize = 1024;
const PYRAMID_DESIGN_PX: f32 = 192.0;
const PYRAMID_ATLAS_WIDTH: usize = 2048;
const PYRAMID_PADDING: usize = 32;
// Keep enough transparent support around each glyph for the SAT's box filter.
// The SDF atlas uses 12 pixels at 96 px; this is the equivalent margin at the
// SAT atlas's 192 px design size.
const SUMMED_AREA_TABLE_PADDING: usize = 24;

#[derive(Clone, Copy)]
struct Variant {
    design_px: f32,
    atlas_width: usize,
    padding: usize,
    mipmapped: bool,
    summed_area_table: bool,
    ewa: bool,
    affine_quadrature: bool,
}

macro_rules! impl_scene_renderer {
    ($type:ty) => {
        impl Renderer for $type {
            fn info(&self) -> RendererInfo {
                <$type>::info()
            }
            fn update_scene(&mut self, scene: &GlyphScene) {
                <$type>::update_scene(self, scene);
            }
            fn render(&mut self, frame: RenderFrame) -> FrameMetrics {
                <$type>::render_frame(self, frame)
            }
        }
    };
}

impl_scene_renderer!(BitmapRenderer);
impl_scene_renderer!(CoveragePyramidRenderer);
impl_scene_renderer!(EwaCoverageRenderer);
impl_scene_renderer!(AffineCoverageRenderer);
impl_scene_renderer!(SummedAreaTableRenderer);

const BITMAP_VARIANT: Variant = Variant {
    design_px: BITMAP_DESIGN_PX,
    atlas_width: BITMAP_ATLAS_WIDTH,
    padding: 1,
    mipmapped: false,
    summed_area_table: false,
    ewa: false,
    affine_quadrature: false,
};
const PYRAMID_VARIANT: Variant = Variant {
    design_px: PYRAMID_DESIGN_PX,
    atlas_width: PYRAMID_ATLAS_WIDTH,
    padding: PYRAMID_PADDING,
    mipmapped: true,
    summed_area_table: false,
    ewa: false,
    affine_quadrature: false,
};
const EWA_VARIANT: Variant = Variant {
    design_px: PYRAMID_DESIGN_PX,
    atlas_width: PYRAMID_ATLAS_WIDTH,
    padding: PYRAMID_PADDING,
    mipmapped: true,
    summed_area_table: false,
    ewa: true,
    affine_quadrature: false,
};
const AFFINE_QUADRATURE_VARIANT: Variant = Variant {
    design_px: PYRAMID_DESIGN_PX,
    atlas_width: PYRAMID_ATLAS_WIDTH,
    padding: PYRAMID_PADDING,
    mipmapped: true,
    summed_area_table: false,
    ewa: false,
    affine_quadrature: true,
};
const SUMMED_AREA_TABLE_VARIANT: Variant = Variant {
    design_px: PYRAMID_DESIGN_PX,
    atlas_width: PYRAMID_ATLAS_WIDTH,
    padding: SUMMED_AREA_TABLE_PADDING,
    mipmapped: false,
    summed_area_table: true,
    ewa: false,
    affine_quadrature: false,
};

#[derive(Clone, Copy, Debug)]
struct AtlasGlyph {
    metrics: Metrics,
    uv: [f32; 4],
    padded_uv: [f32; 4],
}

struct Atlas {
    pixels: Vec<u8>,
    width: usize,
    height: usize,
    glyphs: HashMap<u16, AtlasGlyph>,
}

impl Atlas {
    fn build(
        font_data: &FontData,
        glyph_ids: impl IntoIterator<Item = u16>,
        design_px: f32,
        atlas_width: usize,
        padding: usize,
    ) -> Result<Self> {
        let font = Font::from_bytes(font_data.bytes(), FontSettings::default())
            .map_err(|error| anyhow::anyhow!(error))?;
        let mut unique: Vec<u16> = glyph_ids.into_iter().collect();
        unique.sort_unstable();
        unique.dedup();
        let mut rasterized = Vec::with_capacity(unique.len());
        let mut x = padding;
        let mut y = padding;
        let mut row_height = 0usize;

        for id in unique {
            let (metrics, bitmap) = font.rasterize_indexed(id, design_px);
            if metrics.width + padding * 2 > atlas_width {
                bail!("glyph {id} is wider than the bitmap atlas");
            }
            if x + metrics.width + padding > atlas_width {
                x = padding;
                y += row_height + padding * 2;
                row_height = 0;
            }
            rasterized.push((id, metrics, bitmap, x, y));
            x += metrics.width + padding * 2;
            row_height = row_height.max(metrics.height);
        }
        let height = (y + row_height + padding).max(2).next_power_of_two();
        let mut pixels = vec![0; atlas_width * height];
        let mut glyphs = HashMap::with_capacity(rasterized.len());
        for (id, metrics, bitmap, glyph_x, glyph_y) in rasterized {
            for row in 0..metrics.height {
                let source = row * metrics.width;
                let destination = (glyph_y + row) * atlas_width + glyph_x;
                pixels[destination..destination + metrics.width]
                    .copy_from_slice(&bitmap[source..source + metrics.width]);
            }
            glyphs.insert(
                id,
                AtlasGlyph {
                    metrics,
                    uv: [
                        glyph_x as f32 / atlas_width as f32,
                        glyph_y as f32 / height as f32,
                        (glyph_x + metrics.width) as f32 / atlas_width as f32,
                        (glyph_y + metrics.height) as f32 / height as f32,
                    ],
                    padded_uv: [
                        (glyph_x - padding) as f32 / atlas_width as f32,
                        (glyph_y - padding) as f32 / height as f32,
                        (glyph_x + metrics.width + padding) as f32 / atlas_width as f32,
                        (glyph_y + metrics.height + padding) as f32 / height as f32,
                    ],
                },
            );
        }
        Ok(Self {
            pixels,
            width: atlas_width,
            height,
            glyphs,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    rect: [f32; 4],
    uv: [f32; 4],
    model_rows: [f32; 12],
    color: [f32; 4],
}

pub struct BitmapRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    texture: glow::Texture,
    atlas: Atlas,
    instances: Vec<Instance>,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
    design_px: f32,
    atlas_width: usize,
    padding: usize,
    mipmapped: bool,
    summed_area_table: bool,
    units_per_em: f32,
    padded_quads: bool,
}

impl BitmapRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_variant(gl, font, layout, BITMAP_VARIANT)
    }

    fn new_variant(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        variant: Variant,
    ) -> Result<Self> {
        Self::new_variant_shader(gl, font, layout, variant, None)
    }

    /// Reuse the coverage pyramid's atlas and scene submission for an experimental
    /// fragment shader. Padded quads include the transparent guard in the draw so
    /// that explicit pixel-footprint filters can contribute beyond glyph bounds.
    pub fn new_coverage_shaders(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        name: &str,
        vertex_path: &str,
        vertex: &str,
        fragment_path: &str,
        fragment: &str,
    ) -> Result<Self> {
        Self::new_variant_shader(
            gl,
            font,
            layout,
            PYRAMID_VARIANT,
            Some((name, vertex_path, vertex, fragment_path, fragment)),
        )
    }

    fn new_variant_shader(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        variant: Variant,
        custom_shader: Option<(&str, &str, &str, &str, &str)>,
    ) -> Result<Self> {
        let atlas = Atlas::build(
            font,
            layout.glyphs.iter().map(|glyph| glyph.glyph_id),
            variant.design_px,
            variant.atlas_width,
            variant.padding,
        )?;
        let (program, vao, instance_buffer, texture) = unsafe {
            let program = if let Some((name, vertex_path, vertex, path, source)) = custom_shader {
                create_named_program_with_vertex(&gl, name, path, source, vertex_path, vertex)?
            } else if variant.affine_quadrature {
                create_affine_quadrature_program(&gl)?
            } else if variant.ewa {
                create_ewa_program(&gl)?
            } else if variant.summed_area_table {
                create_summed_area_table_program(&gl)?
            } else if variant.mipmapped {
                create_pyramid_program(&gl)?
            } else {
                create_program(&gl)?
            };
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let instance_buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let texture = gl.create_texture().map_err(anyhow::Error::msg)?;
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
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                if variant.mipmapped {
                    glow::LINEAR_MIPMAP_LINEAR as i32
                } else {
                    glow::LINEAR as i32
                },
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::LINEAR as i32,
            );
            upload_atlas(&gl, &atlas, variant.mipmapped, variant.summed_area_table);
            (program, vao, instance_buffer, texture)
        };
        let timer = Mutex::new(GpuTimer::new(gl.clone()));
        let mut renderer = Self {
            gl,
            program,
            vao,
            instance_buffer,
            texture,
            atlas,
            instances: Vec::new(),
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
            timer,
            design_px: variant.design_px,
            atlas_width: variant.atlas_width,
            padding: variant.padding,
            mipmapped: variant.mipmapped,
            summed_area_table: variant.summed_area_table,
            units_per_em: f32::from(font.summary().units_per_em),
            padded_quads: custom_shader.is_some(),
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Bitmap atlas",
            description: "48 px grayscale atlas; fastest baseline, resolution-dependent",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        if layout
            .glyphs
            .iter()
            .any(|glyph| !self.atlas.glyphs.contains_key(&glyph.glyph_id))
        {
            self.atlas = Atlas::build(
                font,
                layout.glyphs.iter().map(|glyph| glyph.glyph_id),
                self.design_px,
                self.atlas_width,
                self.padding,
            )?;
            unsafe {
                self.gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
                upload_atlas(
                    &self.gl,
                    &self.atlas,
                    self.mipmapped,
                    self.summed_area_table,
                );
            }
        }
        self.units_per_em = f32::from(font.summary().units_per_em);
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        self.instances.reserve(scene.glyphs.len());
        for glyph in &scene.glyphs {
            let Some(atlas_glyph) = self.atlas.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            if atlas_glyph.metrics.width == 0 || atlas_glyph.metrics.height == 0 {
                continue;
            }
            let design_to_units = self.units_per_em / self.design_px;
            let filter_padding = if self.summed_area_table || self.padded_quads {
                self.padding as f32
            } else {
                0.0
            };
            self.instances.push(Instance {
                rect: [
                    (atlas_glyph.metrics.xmin as f32 - filter_padding) * design_to_units,
                    (atlas_glyph.metrics.ymin as f32
                        + atlas_glyph.metrics.height as f32
                        + filter_padding)
                        * design_to_units,
                    (atlas_glyph.metrics.width as f32 + 2.0 * filter_padding) * design_to_units,
                    -(atlas_glyph.metrics.height as f32 + 2.0 * filter_padding) * design_to_units,
                ],
                uv: if self.summed_area_table || self.padded_quads {
                    atlas_glyph.padded_uv
                } else {
                    atlas_glyph.uv
                },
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
            "bitmap alpha atlas",
            if self.summed_area_table {
                (self.atlas.width + 1) * (self.atlas.height + 1) * size_of::<f32>()
            } else if self.mipmapped {
                mip_byte_len(self.atlas.width, self.atlas.height)
            } else {
                self.atlas.pixels.len()
            },
        );
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "bitmap instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.render_frame(RenderFrame {
            camera: orthographic_camera([
                viewport_points[0].max(1.0) as u32,
                viewport_points[1].max(1.0) as u32,
            ]),
            viewport_px: [
                viewport_points[0].max(1.0) as u32,
                viewport_points[1].max(1.0) as u32,
            ],
        })
    }

    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        let started = Instant::now();
        let mut timer = self.timer.lock().expect("GPU timer lock poisoned");
        timer.begin();
        unsafe {
            self.gl.use_program(Some(self.program));
            self.gl.bind_vertex_array(Some(self.vao));
            self.gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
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
            glyphs: self.instances.len(),
            draw_calls: 1,
            triangles: self.instances.len() * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
            gpu_elapsed: timer.latest(),
        }
    }

    pub fn gpu_bytes(&self) -> usize {
        self.ledger.gpu_bytes()
    }
}

pub struct CoveragePyramidRenderer {
    inner: BitmapRenderer,
}

pub struct EwaCoverageRenderer {
    inner: BitmapRenderer,
}

pub struct AffineCoverageRenderer {
    inner: BitmapRenderer,
}

impl AffineCoverageRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: BitmapRenderer::new_variant(gl, font, layout, AFFINE_QUADRATURE_VARIANT)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Affine coverage quadrature",
            description: "192 px coverage pyramid integrated over the pixel parallelogram",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.inner.prepare(font, layout)
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.inner.render(viewport_points)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.inner.update_scene(scene);
    }

    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.inner.render_frame(frame)
    }

    pub fn gpu_bytes(&self) -> usize {
        self.inner.gpu_bytes()
    }
}

impl EwaCoverageRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: BitmapRenderer::new_variant(gl, font, layout, EWA_VARIANT)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "EWA coverage",
            description: "192 px coverage pyramid with bounded elliptical filtering",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.inner.prepare(font, layout)
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.inner.render(viewport_points)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.inner.update_scene(scene);
    }

    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.inner.render_frame(frame)
    }

    pub fn gpu_bytes(&self) -> usize {
        self.inner.gpu_bytes()
    }
}

impl CoveragePyramidRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: BitmapRenderer::new_variant(gl, font, layout, PYRAMID_VARIANT)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Coverage pyramid",
            description: "192 px alpha pyramid; trilinear prefiltered minification",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.inner.prepare(font, layout)
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.inner.render(viewport_points)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.inner.update_scene(scene);
    }

    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.inner.render_frame(frame)
    }

    pub fn gpu_bytes(&self) -> usize {
        self.inner.gpu_bytes()
    }
}

pub struct SummedAreaTableRenderer {
    inner: BitmapRenderer,
}

impl SummedAreaTableRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: BitmapRenderer::new_variant(gl, font, layout, SUMMED_AREA_TABLE_VARIANT)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Summed Area Table",
            description: "R32F summed-area alpha; exact arbitrary-ratio minification",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.inner.prepare(font, layout)
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.inner.render(viewport_points)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.inner.update_scene(scene);
    }

    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.inner.render_frame(frame)
    }

    pub fn gpu_bytes(&self) -> usize {
        self.inner.gpu_bytes()
    }
}

impl Drop for BitmapRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.texture);
        }
    }
}

fn mip_byte_len(mut width: usize, mut height: usize) -> usize {
    let mut bytes = 0;
    loop {
        bytes += width * height;
        if width == 1 && height == 1 {
            return bytes;
        }
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
}

fn summed_area_pixels(atlas: &Atlas) -> Vec<f32> {
    let width = atlas.width + 1;
    let height = atlas.height + 1;
    let mut summed = vec![0.0_f32; width * height];
    for y in 1..height {
        let mut row_sum = 0.0;
        for x in 1..width {
            row_sum += f32::from(atlas.pixels[(y - 1) * atlas.width + x - 1]) / 255.0;
            summed[y * width + x] = summed[(y - 1) * width + x] + row_sum;
        }
    }
    summed
}

unsafe fn upload_atlas(
    gl: &glow::Context,
    atlas: &Atlas,
    mipmapped: bool,
    summed_area_table: bool,
) {
    unsafe {
        if summed_area_table {
            let width = atlas.width + 1;
            let height = atlas.height + 1;
            let summed = summed_area_pixels(atlas);
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::R32F as i32,
                width as i32,
                height as i32,
                0,
                glow::RED,
                glow::FLOAT,
                PixelUnpackData::Slice(Some(bytemuck::cast_slice(&summed))),
            );
            return;
        }
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::R8 as i32,
            atlas.width as i32,
            atlas.height as i32,
            0,
            glow::RED,
            glow::UNSIGNED_BYTE,
            PixelUnpackData::Slice(Some(&atlas.pixels)),
        );
        if mipmapped {
            gl.generate_mipmap(glow::TEXTURE_2D);
        }
    }
}

unsafe fn create_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create_named_program(
            gl,
            "bitmap",
            "approaches/bitmap/shaders/bitmap.frag",
            include_str!("../shaders/bitmap.frag"),
        )
    }
}

unsafe fn create_pyramid_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create_named_program(
            gl,
            "coverage pyramid",
            "approaches/bitmap/shaders/coverage-pyramid.frag",
            include_str!("../shaders/coverage-pyramid.frag"),
        )
    }
}

unsafe fn create_ewa_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create_named_program(
            gl,
            "EWA coverage",
            "approaches/bitmap/shaders/ewa-coverage.frag",
            include_str!("../shaders/ewa-coverage.frag"),
        )
    }
}

unsafe fn create_affine_quadrature_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create_named_program(
            gl,
            "affine coverage quadrature",
            "approaches/bitmap/shaders/affine-coverage.frag",
            include_str!("../shaders/affine-coverage.frag"),
        )
    }
}

unsafe fn create_summed_area_table_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create_named_program(
            gl,
            "summed area table",
            "approaches/bitmap/shaders/summed-area-table.frag",
            include_str!("../shaders/summed-area-table.frag"),
        )
    }
}

unsafe fn create_named_program(
    gl: &glow::Context,
    name: &str,
    fragment_path: &str,
    fragment: &str,
) -> Result<glow::Program> {
    unsafe {
        create_named_program_with_vertex(
            gl,
            name,
            fragment_path,
            fragment,
            "approaches/bitmap/shaders/scene.vert",
            include_str!("../shaders/scene.vert"),
        )
    }
}

unsafe fn create_named_program_with_vertex(
    gl: &glow::Context,
    name: &str,
    fragment_path: &str,
    fragment: &str,
    vertex_path: &str,
    vertex: &str,
) -> Result<glow::Program> {
    unsafe {
        gl_shader::create_program(
            gl,
            name,
            &[
                gl_shader::ShaderSource::new(glow::VERTEX_SHADER, "vertex", vertex_path, vertex),
                gl_shader::ShaderSource::new(
                    glow::FRAGMENT_SHADER,
                    "fragment",
                    fragment_path,
                    fragment,
                ),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_is_power_of_two_and_deduplicates() {
        let path = [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        .into_iter()
        .find(|path| std::path::Path::new(path).is_file());
        let Some(path) = path else { return };
        let font = FontData::load(path, 0).unwrap();
        let atlas = Atlas::build(&font, [36, 36, 37], BITMAP_DESIGN_PX, 1024, 1).unwrap();
        assert_eq!(atlas.glyphs.len(), 2);
        assert!(atlas.height.is_power_of_two());
        assert_eq!(atlas.pixels.len(), atlas.width * atlas.height);
    }

    #[test]
    fn summed_area_has_zero_border_and_exact_prefixes() {
        let atlas = Atlas {
            pixels: vec![255, 0, 128, 255],
            width: 2,
            height: 2,
            glyphs: HashMap::new(),
        };
        let summed = summed_area_pixels(&atlas);
        assert_eq!(&summed[..3], &[0.0, 0.0, 0.0]);
        assert_eq!(summed[3], 0.0);
        assert_eq!(summed[4], 1.0);
        assert_eq!(summed[5], 1.0);
        assert_eq!(summed[6], 0.0);
        assert!((summed[7] - (1.0 + 128.0 / 255.0)).abs() < 1.0e-6);
        assert!((summed[8] - (2.0 + 128.0 / 255.0)).abs() < 1.0e-6);
    }

    #[test]
    fn mip_accounting_includes_every_level() {
        assert_eq!(mip_byte_len(4, 2), 8 + 2 + 1);
        assert_eq!(mip_byte_len(1, 4), 4 + 2 + 1);
    }

    #[test]
    fn ewa_footprint_eigenvalues_recover_rotated_axes() {
        let (sin, cos) = 0.7_f32.sin_cos();
        let major = 8.0;
        let minor = 2.0;
        let dx = [major * cos, major * sin];
        let dy = [-minor * sin, minor * cos];
        let a = dx[0] * dx[0] + dy[0] * dy[0];
        let b = dx[0] * dx[1] + dy[0] * dy[1];
        let c = dx[1] * dx[1] + dy[1] * dy[1];
        let discriminant = ((a - c) * (a - c) + 4.0 * b * b).sqrt();
        let recovered_major = (0.5 * (a + c + discriminant)).sqrt();
        let recovered_minor = (0.5 * (a + c - discriminant)).sqrt();
        assert!((recovered_major - major).abs() < 1.0e-5);
        assert!((recovered_minor - minor).abs() < 1.0e-5);
        assert!((recovered_minor.log2() - 1.0).abs() < 1.0e-5);
        assert!((recovered_minor.log2() - 1.0).max(0.0) < 1.0e-5);
    }
}
