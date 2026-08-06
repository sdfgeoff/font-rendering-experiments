use std::{
    collections::HashMap,
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::Result;
use gl_timer::GpuTimer;
use glow::HasContext as _;
#[cfg(test)]
use text_render_core::LayoutTransform;
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

use crate::{
    collect_segments,
    scanline::{Strip, build_strips},
};

#[derive(Clone, Copy)]
struct Range {
    start: usize,
    count: usize,
}

const INTERVAL_LEVELS: usize = 6;
const INTERVAL_NODES: usize = (1 << INTERVAL_LEVELS) - 1;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    bounds: [f32; 4],
    strip_range: [f32; 4],
    model: [f32; 16],
    color: [f32; 4],
}

pub struct ProjectiveStripRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    transformed_program: Option<glow::Program>,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    strip_texture: glow::Texture,
    interval_texture: Option<glow::Texture>,
    strips_by_glyph: HashMap<u16, Vec<Strip>>,
    bounds_by_glyph: HashMap<u16, [f32; 4]>,
    ranges: HashMap<u16, Range>,
    interval_bases: HashMap<u16, usize>,
    strips: Vec<Strip>,
    instances: Vec<Instance>,
    units_per_em: f32,
    ledger: ResourceLedger,
    prepare_micros: u128,
    scene_axis_aligned: bool,
    timer: Mutex<GpuTimer>,
}

impl ProjectiveStripRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_with_shaders(
            gl,
            font,
            layout,
            VERTEX,
            FRAGMENT,
            None,
            "projective-strip",
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_shaders(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        vertex: &str,
        fragment: &str,
        transformed_fragment: Option<&str>,
        shader_name: &str,
        interval_index: bool,
    ) -> Result<Self> {
        let (program, transformed_program, vao, instance_buffer, strip_texture, interval_texture) = unsafe {
            let program = create_program(&gl, vertex, fragment, shader_name)?;
            let transformed_program = transformed_fragment
                .map(|fragment| {
                    create_program(&gl, vertex, fragment, &format!("{shader_name}-transformed"))
                })
                .transpose()?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let texture = gl.create_texture().map_err(anyhow::Error::msg)?;
            let interval_texture = if interval_index {
                Some(gl.create_texture().map_err(anyhow::Error::msg)?)
            } else {
                None
            };
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer));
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
            (
                program,
                transformed_program,
                vao,
                buffer,
                texture,
                interval_texture,
            )
        };
        let mut result = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            transformed_program,
            vao,
            instance_buffer,
            strip_texture,
            interval_texture,
            strips_by_glyph: HashMap::new(),
            bounds_by_glyph: HashMap::new(),
            ranges: HashMap::new(),
            interval_bases: HashMap::new(),
            strips: Vec::new(),
            instances: Vec::new(),
            units_per_em: f32::from(font.summary().units_per_em),
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
            scene_axis_aligned: true,
        };
        result.prepare(font, layout)?;
        Ok(result)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Scanline strips",
            description: "analytic curve-bounded strips evaluated through one transformed quad per glyph",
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
                if let Some(bounds) = font
                    .face()
                    .glyph_bounding_box(ttf_parser::GlyphId(glyph.glyph_id))
                {
                    self.bounds_by_glyph.insert(
                        glyph.glyph_id,
                        [
                            f32::from(bounds.x_min),
                            f32::from(bounds.y_min),
                            f32::from(bounds.x_max),
                            f32::from(bounds.y_max),
                        ],
                    );
                }
                changed = true;
            }
        }
        if changed {
            self.rebuild_texture()?;
        }

        self.units_per_em = f32::from(font.summary().units_per_em);
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        self.scene_axis_aligned = true;
        for glyph in &scene.glyphs {
            let Some(range) = self.ranges.get(&glyph.glyph_id).copied() else {
                continue;
            };
            if range.count == 0 {
                continue;
            }
            let Some(bounds) = self.bounds_by_glyph.get(&glyph.glyph_id).copied() else {
                continue;
            };
            let expansion = self.units_per_em * 0.02;
            self.scene_axis_aligned &= model_preserves_screen_axes(&glyph.model);
            self.instances.push(Instance {
                bounds: [
                    bounds[0] - expansion,
                    bounds[1] - expansion,
                    bounds[2] + expansion,
                    bounds[3] + expansion,
                ],
                strip_range: [
                    range.start as f32,
                    range.count as f32,
                    self.interval_bases
                        .get(&glyph.glyph_id)
                        .copied()
                        .unwrap_or(0) as f32,
                    0.0,
                ],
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
            ResourceKind::VertexBuffer,
            "projective glyph instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    fn rebuild_texture(&mut self) -> Result<()> {
        self.strips.clear();
        self.ranges.clear();
        let mut ids: Vec<_> = self.strips_by_glyph.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            let start = self.strips.len();
            self.strips.extend_from_slice(&self.strips_by_glyph[&id]);
            self.ranges.insert(
                id,
                Range {
                    start,
                    count: self.strips.len() - start,
                },
            );
        }
        let texels = (self.strips.len() * 5).max(1);
        let width = texels.next_power_of_two().min(2048);
        let height = texels.div_ceil(width);
        let mut data = vec![0.0f32; width * height * 4];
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
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.strip_texture));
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
            "projective analytic strips",
            data.len() * size_of::<f32>(),
        );
        if self.interval_texture.is_some() {
            self.rebuild_interval_texture()?;
        }
        Ok(())
    }

    fn rebuild_interval_texture(&mut self) -> Result<()> {
        let Some(texture) = self.interval_texture else {
            return Ok(());
        };
        self.interval_bases.clear();
        let mut data = Vec::<f32>::new();
        let mut ids: Vec<_> = self.ranges.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            let range = self.ranges[&id];
            let Some(bounds) = self.bounds_by_glyph.get(&id).copied() else {
                continue;
            };
            let expansion = self.units_per_em * 0.02;
            let y_min = bounds[1] - expansion;
            let y_max = bounds[3] + expansion;
            let y_extent = (y_max - y_min).max(1.0e-6);
            let base = data.len();
            self.interval_bases.insert(id, base);
            data.resize(base + INTERVAL_NODES * 2, 0.0);
            let strips = &self.strips_by_glyph[&id];
            for level in 0..INTERVAL_LEVELS {
                let bins = 1 << level;
                let width = y_extent / bins as f32;
                for bin in 0..bins {
                    let node = bins - 1 + bin;
                    let query_min = y_min + (bin as f32 - 0.5) * width;
                    let query_max = y_min + (bin as f32 + 1.5) * width;
                    let start = data.len();
                    for (local_index, strip) in strips.iter().enumerate() {
                        if strip.y_max >= query_min && strip.y_min <= query_max {
                            data.push((range.start + local_index) as f32);
                        }
                    }
                    data[base + node * 2] = start as f32;
                    data[base + node * 2 + 1] = (data.len() - start) as f32;
                }
            }
        }
        if data.is_empty() {
            data.push(0.0);
        }
        let width = data.len().next_power_of_two().min(2048);
        let height = data.len().div_ceil(width);
        data.resize(width * height, 0.0);
        unsafe {
            self.gl.bind_texture(glow::TEXTURE_2D, Some(texture));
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
                glow::R32F as i32,
                width as i32,
                height as i32,
                0,
                glow::RED,
                glow::FLOAT,
                glow::PixelUnpackData::Slice(Some(bytemuck::cast_slice(&data))),
            );
        }
        self.ledger.set(
            ResourceKind::Texture,
            "strip interval index",
            data.len() * size_of::<f32>(),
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
        let program = if self.scene_axis_aligned && camera_preserves_screen_axes(&frame.camera) {
            self.program
        } else {
            self.transformed_program.unwrap_or(self.program)
        };
        unsafe {
            self.gl.use_program(Some(program));
            self.gl.bind_vertex_array(Some(self.vao));
            self.gl.active_texture(glow::TEXTURE0);
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.strip_texture));
            if let Some(location) = self.gl.get_uniform_location(program, "u_strips") {
                self.gl.uniform_1_i32(Some(&location), 0);
            }
            if let Some(interval_texture) = self.interval_texture {
                self.gl.active_texture(glow::TEXTURE1);
                self.gl
                    .bind_texture(glow::TEXTURE_2D, Some(interval_texture));
                if let Some(location) = self.gl.get_uniform_location(program, "u_intervals") {
                    self.gl.uniform_1_i32(Some(&location), 1);
                }
            }
            for (name, matrix) in [
                ("u_view", &frame.camera.view),
                ("u_projection", &frame.camera.projection),
            ] {
                if let Some(location) = self.gl.get_uniform_location(program, name) {
                    self.gl
                        .uniform_matrix_4_f32_slice(Some(&location), false, matrix);
                }
            }
            if let Some(location) = self.gl.get_uniform_location(program, "u_viewport") {
                self.gl.uniform_2_f32(
                    Some(&location),
                    frame.viewport_px[0].max(1) as f32,
                    frame.viewport_px[1].max(1) as f32,
                );
            }
            self.gl.draw_arrays_instanced(
                glow::TRIANGLES,
                0,
                6,
                i32::try_from(self.instances.len()).unwrap_or(i32::MAX),
            );
            self.gl.active_texture(glow::TEXTURE0);
        }
        timer.end();
        FrameMetrics {
            cpu_prepare: std::time::Duration::from_micros(self.prepare_micros as u64),
            cpu_submit: started.elapsed(),
            glyphs: self.instances.len(),
            draw_calls: u32::from(!self.instances.is_empty()),
            triangles: self.instances.len() * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
            gpu_elapsed: timer.latest(),
        }
    }
}

impl Drop for ProjectiveStripRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            if let Some(program) = self.transformed_program {
                self.gl.delete_program(program);
            }
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.strip_texture);
            if let Some(texture) = self.interval_texture {
                self.gl.delete_texture(texture);
            }
        }
    }
}

impl Renderer for ProjectiveStripRenderer {
    fn info(&self) -> RendererInfo {
        Self::info()
    }
    fn update_scene(&mut self, scene: &GlyphScene) {
        Self::update_scene(self, scene);
    }
    fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        Self::prepare(self, font, layout)
    }
    fn render(&mut self, frame: RenderFrame) -> FrameMetrics {
        self.render_frame(frame)
    }
}

fn model_preserves_screen_axes(model: &[f32; 16]) -> bool {
    const EPSILON: f32 = 1.0e-7;
    [model[1], model[2], model[3], model[4], model[6], model[7]]
        .iter()
        .all(|value| value.abs() < EPSILON)
}

fn camera_preserves_screen_axes(camera: &text_render_core::Camera) -> bool {
    const EPSILON: f32 = 1.0e-7;
    let view_projection = multiply_matrices(camera.projection, camera.view);
    [
        view_projection[1],
        view_projection[3],
        view_projection[4],
        view_projection[7],
    ]
    .iter()
    .all(|value| value.abs() < EPSILON)
}

fn multiply_matrices(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    let mut result = [0.0; 16];
    for column in 0..4 {
        for row in 0..4 {
            for k in 0..4 {
                result[column * 4 + row] += a[k * 4 + row] * b[column * 4 + k];
            }
        }
    }
    result
}

pub struct ExactAreaStripRenderer(ProjectiveStripRenderer);

impl ExactAreaStripRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let box_fragment = EXACT_AREA_FRAGMENT.replacen(
            "#version 330 core",
            "#version 330 core\n#define BOX_ONLY",
            1,
        );
        Ok(Self(ProjectiveStripRenderer::new_with_shaders(
            gl,
            font,
            layout,
            EXACT_AREA_VERTEX,
            &box_fragment,
            Some(EXACT_AREA_FRAGMENT),
            "exact-area-strip",
            false,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Exact strip area",
            description: "Closed-form coverage for affine curve strips; perspective fallback",
            resolution_independent: true,
        }
    }

    pub fn render(&self, viewport: [f32; 2]) -> FrameMetrics {
        self.0.render(viewport)
    }
}

impl Renderer for ExactAreaStripRenderer {
    fn info(&self) -> RendererInfo {
        Self::info()
    }
    fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.0.prepare(font, layout)
    }
    fn update_scene(&mut self, scene: &GlyphScene) {
        self.0.update_scene(scene);
    }
    fn render(&mut self, frame: RenderFrame) -> FrameMetrics {
        self.0.render_frame(frame)
    }
}

/// Exact strip integration accelerated by a conservative multilevel y-interval index.
pub struct IntervalStripRenderer(ProjectiveStripRenderer);

impl IntervalStripRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let box_fragment = EXACT_AREA_FRAGMENT.replacen(
            "#version 330 core",
            "#version 330 core\n#define BOX_ONLY\n#define INTERVAL_INDEX",
            1,
        );
        let transformed_fragment = EXACT_AREA_FRAGMENT.replacen(
            "#version 330 core",
            "#version 330 core\n#define INTERVAL_INDEX",
            1,
        );
        Ok(Self(ProjectiveStripRenderer::new_with_shaders(
            gl,
            font,
            layout,
            EXACT_AREA_VERTEX,
            &box_fragment,
            Some(&transformed_fragment),
            "interval-strip",
            true,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Interval-indexed strips",
            description: "Exact curve-strip area with conservative derivative-selected interval bins",
            resolution_independent: true,
        }
    }

    pub fn render(&self, viewport: [f32; 2]) -> FrameMetrics {
        self.0.render(viewport)
    }
}

impl Renderer for IntervalStripRenderer {
    fn info(&self) -> RendererInfo {
        Self::info()
    }
    fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.0.prepare(font, layout)
    }
    fn update_scene(&mut self, scene: &GlyphScene) {
        self.0.update_scene(scene);
    }
    fn render(&mut self, frame: RenderFrame) -> FrameMetrics {
        self.0.render_frame(frame)
    }
}

#[cfg(test)]
fn identity() -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

#[cfg(test)]
fn multiply(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    multiply_matrices(a, b)
}

#[cfg(test)]
fn scale(value: f32) -> [f32; 16] {
    let mut result = identity();
    result[0] = value;
    result[5] = value;
    result[10] = value;
    result
}

#[cfg(test)]
fn rotation_x(radians: f32) -> [f32; 16] {
    let (sin, cos) = radians.sin_cos();
    [
        1.0, 0.0, 0.0, 0.0, 0.0, cos, sin, 0.0, 0.0, -sin, cos, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

#[cfg(test)]
fn rotation_y(radians: f32) -> [f32; 16] {
    let (sin, cos) = radians.sin_cos();
    [
        cos, 0.0, -sin, 0.0, 0.0, 1.0, 0.0, 0.0, sin, 0.0, cos, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

#[cfg(test)]
fn rotation_z(radians: f32) -> [f32; 16] {
    let (sin, cos) = radians.sin_cos();
    [
        cos, sin, 0.0, 0.0, -sin, cos, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

#[cfg(test)]
fn scene_matrices(
    transform: LayoutTransform,
    layout_size: [f32; 2],
    viewport: [f32; 2],
) -> ([f32; 16], [f32; 16], [f32; 16]) {
    let camera_distance = 4.0;
    let fov = 45.0_f32.to_radians();
    let aspect = viewport[0].max(1.0) / viewport[1].max(1.0);
    let visible_height = 2.0 * camera_distance * (fov * 0.5).tan();
    let visible_width = visible_height * aspect;
    let fit = (visible_width * 0.78 / layout_size[0].max(1.0))
        .min(visible_height * 0.78 / layout_size[1].max(1.0));
    let orientation = match transform {
        LayoutTransform::Identity => identity(),
        LayoutTransform::Rotation2D { radians } => rotation_z(radians),
        LayoutTransform::Perspective3D {
            pitch_radians,
            yaw_radians,
        } => multiply(rotation_y(yaw_radians), rotation_x(pitch_radians)),
    };
    let model = multiply(orientation, scale(fit));
    let mut view = identity();
    view[14] = -camera_distance;
    let near = 0.1;
    let far = 100.0;
    let f = 1.0 / (fov * 0.5).tan();
    let projection = [
        f / aspect,
        0.0,
        0.0,
        0.0,
        0.0,
        f,
        0.0,
        0.0,
        0.0,
        0.0,
        (far + near) / (near - far),
        -1.0,
        0.0,
        0.0,
        2.0 * far * near / (near - far),
        0.0,
    ];
    (model, view, projection)
}

const VERTEX: &str = include_str!("../shaders/projective.vert");

const EXACT_AREA_VERTEX: &str = include_str!("../shaders/exact-area.vert");

const FRAGMENT: &str = include_str!("../shaders/projective.frag");

const EXACT_AREA_FRAGMENT: &str = include_str!("../shaders/exact-area.frag");

unsafe fn create_program(
    gl: &glow::Context,
    vertex: &str,
    fragment: &str,
    shader_name: &str,
) -> Result<glow::Program> {
    unsafe {
        let exact = vertex == EXACT_AREA_VERTEX;
        crate::create_shader_program(
            gl,
            shader_name,
            if exact {
                "approaches/direct-outline/shaders/exact-area.vert"
            } else {
                "approaches/direct-outline/shaders/projective.vert"
            },
            vertex,
            if exact {
                "approaches/direct-outline/shaders/exact-area.frag"
            } else {
                "approaches/direct-outline/shaders/projective.frag"
            },
            fragment,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perspective_scene_uses_a_real_projection_matrix() {
        let (_, view, projection) = scene_matrices(
            LayoutTransform::Perspective3D {
                pitch_radians: -0.3,
                yaw_radians: 0.5,
            },
            [400.0, 200.0],
            [800.0, 600.0],
        );
        assert_eq!(view[14], -4.0);
        assert_eq!(projection[11], -1.0);
        assert_eq!(projection[15], 0.0);
    }

    #[test]
    fn shader_variant_selection_distinguishes_rotated_footprints() {
        assert!(model_preserves_screen_axes(&identity()));
        assert!(!model_preserves_screen_axes(&rotation_z(0.37)));
        assert!(camera_preserves_screen_axes(&orthographic_camera([
            800, 600
        ])));

        let (model, _, _) = scene_matrices(
            LayoutTransform::Perspective3D {
                pitch_radians: -0.3,
                yaw_radians: 0.5,
            },
            [400.0, 200.0],
            [800.0, 600.0],
        );
        assert!(!model_preserves_screen_axes(&model));

        let orthographic = orthographic_camera([800, 600]);
        assert!(!camera_preserves_screen_axes(&text_render_core::Camera {
            view: rotation_z(0.2),
            projection: orthographic.projection,
        }));
    }
}
