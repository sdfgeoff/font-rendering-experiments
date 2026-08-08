//! Slug band renderer, adapted from Eric Lengyel's public reference shaders.
//!
//! Each glyph uses one tight quad. Horizontal and vertical object-space bands
//! select sorted lists of original quadratic outline curves. The fragment
//! shader analytically integrates coverage along both pixel axes and combines
//! the two estimates using the reference Slug weighting rule.
//!
//! Algorithm: <https://jcgt.org/published/0006/02/02/>
//! Reference shaders: <https://github.com/EricLengyel/Slug>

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
    ResourceLedger, affine_model_rows, layout_scene, orthographic_camera,
};

const TEXTURE_WIDTH: usize = 1024;
const BAND_COUNT: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BandMeta {
    index_start: f32,
    index_count: f32,
}

#[derive(Clone, Copy)]
struct BandedGlyph {
    metadata_index: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuGlyph {
    bounds: [f32; 4],
    bands: [f32; 4],
}

struct BandStore {
    outline: OutlineStore,
    glyphs: HashMap<u16, BandedGlyph>,
    bands: Vec<BandMeta>,
    indices: Vec<f32>,
    gpu_glyphs: Vec<GpuGlyph>,
}

impl BandStore {
    fn build(font: &FontData, glyph_ids: impl IntoIterator<Item = u16>) -> Self {
        let mut ids: Vec<u16> = glyph_ids.into_iter().collect();
        ids.sort_unstable();
        ids.dedup();
        let outline = OutlineStore::build(font, ids.iter().copied());
        let epsilon = f32::from(font.summary().units_per_em) / 1024.0;
        let mut glyphs = HashMap::with_capacity(ids.len());
        let mut bands = Vec::new();
        let mut indices = Vec::new();
        let mut gpu_glyphs = Vec::new();

        for id in ids {
            let Some(glyph) = outline.glyphs.get(&id).copied() else {
                continue;
            };
            if glyph.segment_count == 0 {
                continue;
            }
            let horizontal_start = bands.len();
            build_axis_bands(
                &outline,
                glyph,
                Axis::Horizontal,
                epsilon,
                &mut bands,
                &mut indices,
            );
            let vertical_start = bands.len();
            build_axis_bands(
                &outline,
                glyph,
                Axis::Vertical,
                epsilon,
                &mut bands,
                &mut indices,
            );
            glyphs.insert(
                id,
                BandedGlyph {
                    metadata_index: gpu_glyphs.len(),
                },
            );
            gpu_glyphs.push(GpuGlyph {
                bounds: glyph.bounds,
                bands: [
                    horizontal_start as f32,
                    vertical_start as f32,
                    BAND_COUNT as f32,
                    0.0,
                ],
            });
        }
        Self {
            outline,
            glyphs,
            bands,
            indices,
            gpu_glyphs,
        }
    }
}

#[derive(Clone, Copy)]
enum Axis {
    Horizontal,
    Vertical,
}

fn build_axis_bands(
    store: &OutlineStore,
    glyph: GlyphOutline,
    axis: Axis,
    epsilon: f32,
    bands: &mut Vec<BandMeta>,
    indices: &mut Vec<f32>,
) {
    let dimension = match axis {
        Axis::Horizontal => glyph.bounds[3],
        Axis::Vertical => glyph.bounds[2],
    }
    .max(1.0);
    let origin = match axis {
        Axis::Horizontal => glyph.bounds[1],
        Axis::Vertical => glyph.bounds[0],
    };
    let segments = &store.segments[glyph.segment_start..glyph.segment_start + glyph.segment_count];

    for band in 0..BAND_COUNT {
        let band_min = origin + dimension * band as f32 / BAND_COUNT as f32;
        let band_max = origin + dimension * (band + 1) as f32 / BAND_COUNT as f32;
        let mut selected: Vec<(usize, f32)> = segments
            .iter()
            .enumerate()
            .filter_map(|(local_index, segment)| {
                let bounds = segment.control_bounds();
                let (segment_min, segment_max, sort_key, parallel) = match axis {
                    Axis::Horizontal => (
                        bounds[1],
                        bounds[3],
                        bounds[2],
                        is_axis_parallel(*segment, Axis::Horizontal),
                    ),
                    Axis::Vertical => (
                        bounds[0],
                        bounds[2],
                        bounds[3],
                        is_axis_parallel(*segment, Axis::Vertical),
                    ),
                };
                (!parallel
                    && segment_max >= band_min - epsilon
                    && segment_min <= band_max + epsilon)
                    .then_some((glyph.segment_start + local_index, sort_key))
            })
            .collect();
        selected.sort_by(|a, b| b.1.total_cmp(&a.1));
        let index_start = indices.len();
        indices.extend(selected.into_iter().map(|(index, _)| index as f32));
        bands.push(BandMeta {
            index_start: index_start as f32,
            index_count: (indices.len() - index_start) as f32,
        });
    }
}

fn is_axis_parallel(segment: Segment, axis: Axis) -> bool {
    let p0 = segment.p0();
    let p1 = segment.control();
    let p2 = segment.p2();
    match axis {
        Axis::Horizontal => p0[1] == p1[1] && p1[1] == p2[1],
        Axis::Vertical => p0[0] == p1[0] && p1[0] == p2[0],
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    metadata: [f32; 4],
    model_rows: [f32; 12],
    color: [f32; 4],
}

pub struct SlugRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    buffer: glow::Buffer,
    textures: [glow::Texture; 4],
    store: BandStore,
    instances: Vec<Instance>,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl SlugRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let store = BandStore::build(font, layout.glyphs.iter().map(|glyph| glyph.glyph_id));
        let (program, vao, buffer, textures) = unsafe {
            let program = create_program(&gl)?;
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
            for texture in textures {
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
        renderer.upload_store();
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Slug bands",
            description: "Paper/reference-guided two-axis analytic curve bands",
            resolution_independent: true,
        }
    }

    fn upload_store(&mut self) {
        upload_texture(
            &self.gl,
            self.textures[0],
            glow::RGBA32F,
            glow::RGBA,
            bytemuck::cast_slice(&self.store.outline.segments),
            &mut self.ledger,
            "Slug curves",
        );
        upload_texture(
            &self.gl,
            self.textures[1],
            glow::RG32F,
            glow::RG,
            bytemuck::cast_slice(&self.store.bands),
            &mut self.ledger,
            "Slug bands",
        );
        upload_texture(
            &self.gl,
            self.textures[2],
            glow::R32F,
            glow::RED,
            bytemuck::cast_slice(&self.store.indices),
            &mut self.ledger,
            "Slug indices",
        );
        upload_texture(
            &self.gl,
            self.textures[3],
            glow::RGBA32F,
            glow::RGBA,
            bytemuck::cast_slice(&self.store.gpu_glyphs),
            &mut self.ledger,
            "Slug glyph metadata",
        );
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
            self.store = BandStore::build(font, ids);
            self.upload_store();
        }
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        for glyph in &scene.glyphs {
            let Some(banded) = self.store.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            self.instances.push(Instance {
                metadata: [banded.metadata_index as f32, 0.0, 0.0, 0.0],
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
            "Slug instances",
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
                ("u_curves", 0),
                ("u_bands", 1),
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

    pub fn cubic_segment_count(&self) -> usize {
        self.store.outline.cubic_segments
    }
}

fn upload_texture(
    gl: &glow::Context,
    texture: glow::Texture,
    internal_format: u32,
    format: u32,
    source: &[u8],
    ledger: &mut ResourceLedger,
    label: &'static str,
) {
    let components = match format {
        glow::RGBA => 4,
        glow::RG => 2,
        _ => 1,
    };
    let texel_count = (source.len() / (components * size_of::<f32>())).max(1);
    let width = texel_count.next_power_of_two().min(TEXTURE_WIDTH);
    let height = texel_count.div_ceil(width);
    let mut bytes = vec![0_u8; width * height * components * size_of::<f32>()];
    bytes[..source.len()].copy_from_slice(source);
    unsafe {
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            internal_format as i32,
            width as i32,
            height as i32,
            0,
            format,
            glow::FLOAT,
            PixelUnpackData::Slice(Some(&bytes)),
        );
    }
    ledger.set(ResourceKind::Texture, label, bytes.len());
}

impl Drop for SlugRenderer {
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

impl Renderer for SlugRenderer {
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
        gl_shader::create_program(
            gl,
            "Slug bands",
            &[
                gl_shader::ShaderSource::new(
                    glow::VERTEX_SHADER,
                    "vertex",
                    "approaches/slug/shaders/coverage.vert",
                    VERTEX,
                ),
                gl_shader::ShaderSource::new(
                    glow::FRAGMENT_SHADER,
                    "fragment",
                    "approaches/slug/shaders/coverage.frag",
                    FRAGMENT,
                ),
            ],
        )
    }
}

const VERTEX: &str = include_str!("../shaders/coverage.vert");

const FRAGMENT: &str = include_str!("../shaders/coverage.frag");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bands_partition_outline_work() {
        let path = [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        .into_iter()
        .find(|path| std::path::Path::new(path).is_file());
        let Some(path) = path else { return };
        let font = FontData::load(path, 0).unwrap();
        let glyph_id = font.face().glyph_index('O').unwrap().0;
        let store = BandStore::build(&font, [glyph_id]);
        let glyph = store.outline.glyphs[&glyph_id];
        assert_eq!(store.bands.len(), BAND_COUNT * 2);
        assert!(store.bands.iter().all(|band| {
            band.index_start >= 0.0
                && band.index_count >= 0.0
                && band.index_start as usize + band.index_count as usize <= store.indices.len()
        }));
        assert!(
            store
                .bands
                .iter()
                .any(|band| (band.index_count as usize) < glyph.segment_count),
            "at least one band should reject unrelated curves"
        );
    }
}
