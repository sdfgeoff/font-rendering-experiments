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

use crate::{
    affine_model_rows, collect_segments,
    scanline::{Strip, build_strips},
};

const GRID: usize = 8;

#[derive(Clone, Copy)]
struct Range {
    start: usize,
    count: usize,
}

#[derive(Clone, Copy)]
struct Program {
    bounds: [f32; 4],
    cell_start: usize,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    bounds: [f32; 4],
    metadata: [f32; 4],
    model_rows: [f32; 12],
    color: [f32; 4],
}

pub struct StripCellRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    strip_texture: glow::Texture,
    cell_texture: glow::Texture,
    index_texture: glow::Texture,
    strips_by_glyph: HashMap<u16, Vec<Strip>>,
    strip_ranges: HashMap<u16, Range>,
    strips: Vec<Strip>,
    programs: HashMap<u16, Program>,
    instances: Vec<Instance>,
    rendered_glyphs: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl StripCellRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let (program, vao, instance_buffer, strip_texture, cell_texture, index_texture) = unsafe {
            let program = create_program(&gl)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let strips = gl.create_texture().map_err(anyhow::Error::msg)?;
            let cells = gl.create_texture().map_err(anyhow::Error::msg)?;
            let indices = gl.create_texture().map_err(anyhow::Error::msg)?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer));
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
            (program, vao, buffer, strips, cells, indices)
        };
        let mut result = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            strip_texture,
            cell_texture,
            index_texture,
            strips_by_glyph: HashMap::new(),
            strip_ranges: HashMap::new(),
            strips: Vec::new(),
            programs: HashMap::new(),
            instances: Vec::new(),
            rendered_glyphs: 0,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
        };
        result.prepare(font, layout)?;
        Ok(result)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Strip cells",
            description: "Random-access cell programs over analytic scanline strips",
            resolution_independent: true,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let mut changed = false;
        for glyph in &layout.glyphs {
            if let std::collections::hash_map::Entry::Vacant(entry) =
                self.strips_by_glyph.entry(glyph.glyph_id)
            {
                entry.insert(build_strips(&collect_segments(font, glyph.glyph_id)));
                changed = true;
            }
        }
        if changed {
            self.rebuild_strips()?;
        }

        let mut minimum_px = HashMap::<u16, f32>::new();
        for glyph in &layout.glyphs {
            minimum_px
                .entry(glyph.glyph_id)
                .and_modify(|px| *px = px.min(glyph.px))
                .or_insert(glyph.px);
        }
        let units = f32::from(font.summary().units_per_em);
        let (programs, cells, indices) = self.build_cells(&minimum_px, units);
        self.programs = programs;
        self.upload_programs(&cells, &indices)?;

        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        for glyph in &scene.glyphs {
            let Some(program) = self.programs.get(&glyph.glyph_id) else {
                continue;
            };
            self.instances.push(Instance {
                bounds: program.bounds,
                metadata: [program.cell_start as f32, 0.0, 0.0, 0.0],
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
            "strip-cell instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    fn rebuild_strips(&mut self) -> Result<()> {
        self.strips.clear();
        self.strip_ranges.clear();
        let mut ids: Vec<_> = self.strips_by_glyph.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            let start = self.strips.len();
            self.strips.extend_from_slice(&self.strips_by_glyph[&id]);
            self.strip_ranges.insert(
                id,
                Range {
                    start,
                    count: self.strips.len() - start,
                },
            );
        }
        let mut data = vec![0.0; self.strips.len().max(1) * 20];
        for (index, strip) in self.strips.iter().enumerate() {
            let base = index * 20;
            data[base..base + 4].copy_from_slice(&[
                strip.left.p0[0],
                strip.left.p0[1],
                strip.left.p1[0],
                strip.left.p1[1],
            ]);
            data[base + 4..base + 8].copy_from_slice(&[
                strip.left.p2[0],
                strip.left.p2[1],
                f32::from(strip.left.quadratic),
                0.0,
            ]);
            data[base + 8..base + 12].copy_from_slice(&[
                strip.right.p0[0],
                strip.right.p0[1],
                strip.right.p1[0],
                strip.right.p1[1],
            ]);
            data[base + 12..base + 16].copy_from_slice(&[
                strip.right.p2[0],
                strip.right.p2[1],
                f32::from(strip.right.quadratic),
                0.0,
            ]);
            data[base + 16..base + 20].copy_from_slice(&[
                strip.y_min,
                strip.y_max,
                strip.x_min,
                strip.x_max,
            ]);
        }
        upload_rgba(&self.gl, self.strip_texture, &data)?;
        self.ledger.set(
            ResourceKind::Texture,
            "strip-cell analytic strips",
            data.len() * size_of::<f32>(),
        );
        Ok(())
    }

    fn build_cells(
        &self,
        minimum_px: &HashMap<u16, f32>,
        units: f32,
    ) -> (HashMap<u16, Program>, Vec<[f32; 4]>, Vec<f32>) {
        let mut programs = HashMap::new();
        let mut cells = Vec::new();
        let mut indices = Vec::new();
        let mut ids: Vec<_> = minimum_px.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            let range = self.strip_ranges[&id];
            if range.count == 0 {
                continue;
            }
            let strips = &self.strips[range.start..range.start + range.count];
            let bounds = strip_bounds(strips);
            let guard = units / (2.0 * minimum_px[&id].max(0.25));
            let lists = cell_lists(strips, bounds, guard);
            let cell_start = cells.len();
            for list in lists {
                let offset = indices.len();
                indices.extend(list.into_iter().map(|local| (range.start + local) as f32));
                cells.push([offset as f32, (indices.len() - offset) as f32, 0.0, 0.0]);
            }
            programs.insert(id, Program { bounds, cell_start });
        }
        if cells.is_empty() {
            cells.push([0.0; 4]);
        }
        if indices.is_empty() {
            indices.push(0.0);
        }
        (programs, cells, indices)
    }

    fn upload_programs(&mut self, cells: &[[f32; 4]], indices: &[f32]) -> Result<()> {
        upload_rgba(&self.gl, self.cell_texture, bytemuck::cast_slice(cells))?;
        let mut packed = vec![0.0; indices.len().max(1) * 4];
        for (target, &index) in packed.chunks_exact_mut(4).zip(indices) {
            target[0] = index;
        }
        upload_rgba(&self.gl, self.index_texture, &packed)?;
        self.ledger.set(
            ResourceKind::Texture,
            "strip-cell programs",
            size_of_val(cells) + size_of_val(&packed),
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
            for (unit, texture, name) in [
                (glow::TEXTURE0, self.strip_texture, "u_strips"),
                (glow::TEXTURE1, self.cell_texture, "u_cells"),
                (glow::TEXTURE2, self.index_texture, "u_indices"),
            ] {
                self.gl.active_texture(unit);
                self.gl.bind_texture(glow::TEXTURE_2D, Some(texture));
                if let Some(location) = self.gl.get_uniform_location(self.program, name) {
                    self.gl
                        .uniform_1_i32(Some(&location), (unit - glow::TEXTURE0) as i32);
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

impl Drop for StripCellRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.strip_texture);
            self.gl.delete_texture(self.cell_texture);
            self.gl.delete_texture(self.index_texture);
        }
    }
}

impl Renderer for StripCellRenderer {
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

fn strip_bounds(strips: &[Strip]) -> [f32; 4] {
    strips.iter().fold(
        [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ],
        |bounds, strip| {
            [
                bounds[0].min(strip.x_min),
                bounds[1].min(strip.y_min),
                bounds[2].max(strip.x_max),
                bounds[3].max(strip.y_max),
            ]
        },
    )
}

fn cell_lists(strips: &[Strip], bounds: [f32; 4], guard: f32) -> Vec<Vec<usize>> {
    let cell_width = ((bounds[2] - bounds[0]) / GRID as f32).max(1.0e-5);
    let cell_height = ((bounds[3] - bounds[1]) / GRID as f32).max(1.0e-5);
    let mut result = vec![Vec::new(); GRID * GRID];
    for (index, strip) in strips.iter().enumerate() {
        let x0 = (((strip.x_min - guard - bounds[0]) / cell_width).floor() as i32)
            .clamp(0, GRID as i32 - 1) as usize;
        let x1 = (((strip.x_max + guard - bounds[0]) / cell_width).floor() as i32)
            .clamp(0, GRID as i32 - 1) as usize;
        let y0 = (((strip.y_min - guard - bounds[1]) / cell_height).floor() as i32)
            .clamp(0, GRID as i32 - 1) as usize;
        let y1 = (((strip.y_max + guard - bounds[1]) / cell_height).floor() as i32)
            .clamp(0, GRID as i32 - 1) as usize;
        for y in y0..=y1 {
            for x in x0..=x1 {
                result[y * GRID + x].push(index);
            }
        }
    }
    result
}

fn upload_rgba(gl: &glow::Context, texture: glow::Texture, data: &[f32]) -> Result<()> {
    let texels = (data.len() / 4).max(1);
    let width = texels.next_power_of_two().min(2048);
    let height = texels.div_ceil(width);
    let mut padded = data.to_vec();
    padded.resize(width * height * 4, 0.0);
    unsafe {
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
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::RGBA32F as i32,
            width as i32,
            height as i32,
            0,
            glow::RGBA,
            glow::FLOAT,
            glow::PixelUnpackData::Slice(Some(bytemuck::cast_slice(&padded))),
        );
    }
    Ok(())
}

const VERTEX: &str = include_str!("../shaders/strip-cells.vert");

const FRAGMENT: &str = include_str!("../shaders/strip-cells.frag");

unsafe fn create_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        crate::create_shader_program(
            gl,
            "strip cells",
            "approaches/direct-outline/shaders/strip-cells.vert",
            VERTEX,
            "approaches/direct-outline/shaders/strip-cells.frag",
            FRAGMENT,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Segment;

    fn line(a: [f32; 2], b: [f32; 2]) -> Segment {
        Segment {
            p0: a,
            p1: b,
            p2: b,
            quadratic: false,
        }
    }

    #[test]
    fn distant_cells_do_not_reference_strip() {
        let strip = Strip {
            left: line([0.0, 0.0], [0.0, 10.0]),
            right: line([2.0, 0.0], [2.0, 10.0]),
            y_min: 0.0,
            y_max: 10.0,
            x_min: 0.0,
            x_max: 2.0,
        };
        let lists = cell_lists(&[strip], [0.0, 0.0, 16.0, 16.0], 0.0);
        assert!(lists[0].contains(&0));
        assert!(!lists[7].contains(&0));
        assert!(!lists[7 * GRID + 7].contains(&0));
    }
}
