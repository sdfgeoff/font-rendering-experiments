//! Cell-seeded analytic coverage (CSAC).
//!
//! CSAC retains exact outline curves, but avoids scanning a glyph's complete
//! outline at every fragment. Each glyph has a small 4×4 grid. A cell stores
//! its center winding and a list of nearby edges. The shader transports the
//! seed winding to the fragment along a short segment and evaluates analytic
//! distance only for that local list.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Instant,
};

use analytic_outline::{GlyphOutline, OutlineStore, Segment};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use gl_timer::GpuTimer;
use glow::{HasContext as _, PixelUnpackData};
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

const GRID: usize = 4;
const TEXTURE_WIDTH: usize = 1024;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Cell {
    winding: f32,
    index_start: f32,
    index_count: f32,
    _reserved: f32,
}

#[derive(Clone, Copy)]
struct AcceleratedGlyph {
    outline: GlyphOutline,
    metadata_index: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuGlyph {
    bounds: [f32; 4],
    acceleration: [f32; 4],
}

struct AccelerationStore {
    outline: OutlineStore,
    glyphs: HashMap<u16, AcceleratedGlyph>,
    cells: Vec<Cell>,
    indices: Vec<f32>,
    gpu_glyphs: Vec<GpuGlyph>,
    average_candidates: f32,
    max_candidates: usize,
}

impl AccelerationStore {
    fn build(font: &FontData, glyph_ids: impl IntoIterator<Item = u16>) -> Self {
        let ids: Vec<u16> = glyph_ids.into_iter().collect();
        let outline = OutlineStore::build(font, ids.iter().copied());
        let mut glyphs = HashMap::new();
        let mut cells = Vec::new();
        let mut indices = Vec::new();
        let mut gpu_glyphs = Vec::new();
        let mut total_candidates = 0usize;
        let mut max_candidates = 0usize;

        for id in ids {
            if glyphs.contains_key(&id) {
                continue;
            }
            let Some(glyph) = outline.glyphs.get(&id).copied() else {
                continue;
            };
            let cell_start = cells.len();
            let cell_width = glyph.bounds[2].max(1.0) / GRID as f32;
            let cell_height = glyph.bounds[3].max(1.0) / GRID as f32;
            // Covers an adjacent cell and the AA fringe even at the 6 px test size.
            let margin = cell_width.max(cell_height) * 0.55;
            for y in 0..GRID {
                for x in 0..GRID {
                    let min = [
                        glyph.bounds[0] + x as f32 * cell_width,
                        glyph.bounds[1] + y as f32 * cell_height,
                    ];
                    let max = [min[0] + cell_width, min[1] + cell_height];
                    let center = [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5];
                    let index_start = indices.len();
                    for local_index in 0..glyph.segment_count {
                        let global_index = glyph.segment_start + local_index;
                        let bounds = outline.segments[global_index].control_bounds();
                        if bounds[2] >= min[0] - margin
                            && bounds[0] <= max[0] + margin
                            && bounds[3] >= min[1] - margin
                            && bounds[1] <= max[1] + margin
                        {
                            indices.push(global_index as f32);
                        }
                    }
                    let count = indices.len() - index_start;
                    total_candidates += count;
                    max_candidates = max_candidates.max(count);
                    cells.push(Cell {
                        winding: winding_at(
                            center,
                            &outline.segments
                                [glyph.segment_start..glyph.segment_start + glyph.segment_count],
                        ) as f32,
                        index_start: index_start as f32,
                        index_count: count as f32,
                        _reserved: 0.0,
                    });
                }
            }
            glyphs.insert(
                id,
                AcceleratedGlyph {
                    outline: glyph,
                    metadata_index: gpu_glyphs.len(),
                },
            );
            gpu_glyphs.push(GpuGlyph {
                bounds: glyph.bounds,
                acceleration: [cell_start as f32, 0.0, 0.0, 0.0],
            });
        }
        let average_candidates = if cells.is_empty() {
            0.0
        } else {
            total_candidates as f32 / cells.len() as f32
        };
        Self {
            outline,
            glyphs,
            cells,
            indices,
            gpu_glyphs,
            average_candidates,
            max_candidates,
        }
    }
}

fn winding_at(point: [f32; 2], segments: &[Segment]) -> i32 {
    let mut winding = 0;
    for segment in segments {
        let p0 = segment.p0();
        let p2 = segment.p2();
        if segment.is_quadratic() {
            let p1 = segment.control();
            let a = p0[1] - 2.0 * p1[1] + p2[1];
            let b = 2.0 * (p1[1] - p0[1]);
            let c = p0[1] - point[1];
            for t in quadratic_roots(a, b, c).into_iter().flatten() {
                if (0.0..1.0).contains(&t) {
                    let u = 1.0 - t;
                    let x = u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0];
                    let derivative = 2.0 * (a * t + p1[1] - p0[1]);
                    if x > point[0] && derivative.abs() > 1.0e-6 {
                        winding += if derivative > 0.0 { 1 } else { -1 };
                    }
                }
            }
        } else {
            let dy = p2[1] - p0[1];
            if dy.abs() > 1.0e-6 {
                let t = (point[1] - p0[1]) / dy;
                if (0.0..1.0).contains(&t) && p0[0] + t * (p2[0] - p0[0]) > point[0] {
                    winding += if dy > 0.0 { 1 } else { -1 };
                }
            }
        }
    }
    winding
}

fn quadratic_roots(a: f32, b: f32, c: f32) -> [Option<f32>; 2] {
    if a.abs() < 1.0e-8 {
        return if b.abs() < 1.0e-8 {
            [None, None]
        } else {
            [Some(-c / b), None]
        };
    }
    let discriminant = b * b - 4.0 * a * c;
    if discriminant < 0.0 {
        return [None, None];
    }
    let root = discriminant.sqrt();
    [
        Some((-b - root) / (2.0 * a)),
        (discriminant > 1.0e-8).then_some((-b + root) / (2.0 * a)),
    ]
}

#[derive(Clone, Copy, Debug)]
pub struct AccelerationStats {
    pub segments: usize,
    pub cells: usize,
    pub indices: usize,
    pub average_candidates: f32,
    pub max_candidates: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    metadata: [f32; 4],
    model_rows: [f32; 12],
    color: [f32; 4],
}

fn affine_model_rows(model: [f32; 16]) -> [f32; 12] {
    [
        model[0], model[4], model[8], model[12], model[1], model[5], model[9], model[13], model[2],
        model[6], model[10], model[14],
    ]
}

pub struct HybridRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    buffer: glow::Buffer,
    textures: [glow::Texture; 4],
    store: AccelerationStore,
    instances: Vec<Instance>,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl HybridRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_variant(gl, font, layout, false)
    }

    fn new_variant(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        axial: bool,
    ) -> Result<Self> {
        let store =
            AccelerationStore::build(font, layout.glyphs.iter().map(|glyph| glyph.glyph_id));
        let (program, vao, buffer, textures) = unsafe {
            let program = if axial {
                create_axial_program(&gl)?
            } else {
                create_program(&gl)?
            };
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let textures = [
                gl.create_texture().map_err(anyhow::Error::msg)?,
                gl.create_texture().map_err(anyhow::Error::msg)?,
                gl.create_texture().map_err(anyhow::Error::msg)?,
                gl.create_texture().map_err(anyhow::Error::msg)?,
            ];
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer));
            for location in 0..5 {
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
            (program, vao, buffer, textures)
        };
        let timer = Mutex::new(GpuTimer::new(gl.clone()));
        let mut renderer = Self {
            gl,
            program,
            vao,
            buffer,
            textures,
            store,
            instances: Vec::new(),
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
            timer,
        };
        renderer.upload_acceleration();
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Cell-seeded analytic",
            description: "Local curve lists plus exact seeded winding and analytic AA",
            resolution_independent: true,
        }
    }

    pub fn acceleration_stats(&self) -> AccelerationStats {
        AccelerationStats {
            segments: self.store.outline.segments.len(),
            cells: self.store.cells.len(),
            indices: self.store.indices.len(),
            average_candidates: self.store.average_candidates,
            max_candidates: self.store.max_candidates,
        }
    }

    fn upload_acceleration(&mut self) {
        let segment_floats: &[f32] = bytemuck::cast_slice(&self.store.outline.segments);
        let cell_floats: &[f32] = bytemuck::cast_slice(&self.store.cells);
        let segment_bytes = self.upload_float_texture(0, segment_floats);
        let cell_bytes = self.upload_float_texture(1, cell_floats);
        let index_bytes = self.upload_float_texture(2, &self.store.indices);
        let glyph_floats: &[f32] = bytemuck::cast_slice(&self.store.gpu_glyphs);
        let glyph_bytes = self.upload_float_texture(3, glyph_floats);
        self.ledger
            .set(ResourceKind::Texture, "CSAC segments", segment_bytes);
        self.ledger
            .set(ResourceKind::Texture, "CSAC cell seeds", cell_bytes);
        self.ledger
            .set(ResourceKind::Texture, "CSAC local indices", index_bytes);
        self.ledger
            .set(ResourceKind::Texture, "CSAC glyph metadata", glyph_bytes);
    }

    fn upload_float_texture(&self, texture_index: usize, source: &[f32]) -> usize {
        let texel_count = source.len().div_ceil(4).max(1);
        let width = texel_count.next_power_of_two().min(TEXTURE_WIDTH);
        let height = texel_count.div_ceil(width);
        let mut texels = vec![0.0f32; width * height * 4];
        texels[..source.len()].copy_from_slice(source);
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.textures[texture_index]));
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
                PixelUnpackData::Slice(Some(bytemuck::cast_slice(&texels))),
            );
        }
        texels.len() * size_of::<f32>()
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        if layout
            .glyphs
            .iter()
            .any(|glyph| !self.store.outline.built_glyphs.contains(&glyph.glyph_id))
        {
            let ids = self
                .store
                .outline
                .built_glyphs
                .iter()
                .copied()
                .chain(layout.glyphs.iter().map(|glyph| glyph.glyph_id));
            self.store = AccelerationStore::build(font, ids);
            self.upload_acceleration();
        }
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        for glyph in &scene.glyphs {
            let Some(accelerated) = self.store.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            if accelerated.outline.segment_count == 0 {
                continue;
            }
            self.instances.push(Instance {
                metadata: [accelerated.metadata_index as f32, 0.0, 0.0, 0.0],
                model_rows: affine_model_rows(glyph.model),
                color: glyph.color,
            });
        }
        unsafe {
            self.gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.buffer));
            self.gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&self.instances),
                glow::DYNAMIC_DRAW,
            );
        }
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "CSAC instances",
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
            for (unit, texture) in self.textures.iter().enumerate() {
                self.gl.active_texture(glow::TEXTURE0 + unit as u32);
                self.gl.bind_texture(glow::TEXTURE_2D, Some(*texture));
            }
            for (name, unit) in [
                ("u_segments", 0),
                ("u_cells", 1),
                ("u_indices", 2),
                ("u_glyphs", 3),
            ] {
                if let Some(location) = self.gl.get_uniform_location(self.program, name) {
                    self.gl.uniform_1_i32(Some(&location), unit);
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

/// Cell-seeded winding with exact one-dimensional pixel coverage along both
/// axes. It reuses CSAC's local curve lists but avoids closest-point cubics.
pub struct CellAxialRenderer {
    inner: HybridRenderer,
}

impl CellAxialRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: HybridRenderer::new_variant(gl, font, layout, true)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Cell-axial coverage",
            description: "Cell-local curves with seeded winding and exact axial pixel integrals",
            resolution_independent: true,
        }
    }

    pub fn acceleration_stats(&self) -> AccelerationStats {
        self.inner.acceleration_stats()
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

impl Drop for HybridRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.buffer);
            for texture in self.textures {
                self.gl.delete_texture(texture);
            }
        }
    }
}

impl Renderer for HybridRenderer {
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

impl Renderer for CellAxialRenderer {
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

unsafe fn create_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create_named_program(
            gl,
            "cell-seeded analytic coverage",
            "approaches/hybrid/shaders/csac.frag",
            FRAGMENT,
        )
    }
}

unsafe fn create_axial_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create_named_program(
            gl,
            "cell-axial coverage",
            "approaches/hybrid/shaders/cell-axial.frag",
            CELL_AXIAL_FRAGMENT,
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
        gl_shader::create_program(
            gl,
            name,
            &[
                gl_shader::ShaderSource::new(
                    glow::VERTEX_SHADER,
                    "vertex",
                    "approaches/hybrid/shaders/coverage.vert",
                    VERTEX,
                ),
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

const VERTEX: &str = include_str!("../shaders/coverage.vert");

const FRAGMENT: &str = include_str!("../shaders/csac.frag");

const CELL_AXIAL_FRAGMENT: &str = include_str!("../shaders/cell-axial.frag");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn winding_handles_holes() {
        let square = |min: f32, max: f32, clockwise: bool| {
            let points = if clockwise {
                [[min, min], [min, max], [max, max], [max, min]]
            } else {
                [[min, min], [max, min], [max, max], [min, max]]
            };
            (0..4)
                .map(|i| Segment::line(points[i], points[(i + 1) % 4]))
                .collect::<Vec<_>>()
        };
        let mut segments = square(0.0, 10.0, false);
        segments.extend(square(3.0, 7.0, true));
        assert_ne!(winding_at([1.0, 1.0], &segments), 0);
        assert_eq!(winding_at([5.0, 5.0], &segments), 0);
    }

    #[test]
    fn acceleration_reduces_typical_candidate_count() {
        let path = [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        .into_iter()
        .find(|path| std::path::Path::new(path).is_file());
        let Some(path) = path else { return };
        let font = FontData::load(path, 0).unwrap();
        let ids = "B8Sg@"
            .chars()
            .filter_map(|c| font.face().glyph_index(c).map(|id| id.0));
        let store = AccelerationStore::build(&font, ids);
        let average_segments = store.outline.segments.len() as f32 / store.glyphs.len() as f32;
        assert!(store.average_candidates < average_segments);
    }
}
