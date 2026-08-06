use std::{
    collections::HashMap,
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::{Result, bail};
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

const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_bounds;
layout(location=1) in vec4 i_strip_range;
layout(location=2) in vec4 i_model0;
layout(location=3) in vec4 i_model1;
layout(location=4) in vec4 i_model2;
layout(location=5) in vec4 i_model3;
layout(location=6) in vec4 i_color;
uniform mat4 u_view;
uniform mat4 u_projection;
out vec2 v_font_pos;
out vec4 v_color;
flat out int v_strip_start;
flat out int v_strip_count;
void main(){
    const vec2 corners[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
    vec2 corner=corners[gl_VertexID];
    v_font_pos=mix(i_bounds.xy,i_bounds.zw,corner);
    v_strip_start=int(i_strip_range.x+0.5);
    v_strip_count=int(i_strip_range.y+0.5);
    mat4 model=mat4(i_model0,i_model1,i_model2,i_model3);
    gl_Position=u_projection*u_view*model*vec4(v_font_pos,0.0,1.0);
    v_color=i_color;
}"#;

const EXACT_AREA_VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_bounds;
layout(location=1) in vec4 i_strip_range;
layout(location=2) in vec4 i_model0;
layout(location=3) in vec4 i_model1;
layout(location=4) in vec4 i_model2;
layout(location=5) in vec4 i_model3;
layout(location=6) in vec4 i_color;
uniform mat4 u_view;
uniform mat4 u_projection;
uniform vec2 u_viewport;
out vec2 v_font_pos;
out vec4 v_color;
flat out int v_strip_start;
flat out int v_strip_count;
flat out int v_interval_base;
flat out vec2 v_y_bounds;
flat out float v_affine;
void main(){
    const vec2 corners[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
    vec2 corner=corners[gl_VertexID];
    vec2 base=mix(i_bounds.xy,i_bounds.zw,corner);
    v_strip_start=int(i_strip_range.x+0.5);
    v_strip_count=int(i_strip_range.y+0.5);
    v_interval_base=int(i_strip_range.z+0.5);
    v_y_bounds=i_bounds.yw;
    mat4 model=mat4(i_model0,i_model1,i_model2,i_model3);
    mat4 mvp=u_projection*u_view*model;
    v_affine=float(length(vec2(mvp[0].w,mvp[1].w))<1e-7);
    vec4 clip=mvp*vec4(base,0.0,1.0);
    vec4 clipX=mvp*vec4(base+vec2(1.0,0.0),0.0,1.0);
    vec4 clipY=mvp*vec4(base+vec2(0.0,1.0),0.0,1.0);
    vec2 pixelsX=(clipX.xy/clipX.w-clip.xy/clip.w)*u_viewport*0.5;
    vec2 pixelsY=(clipY.xy/clipY.w-clip.xy/clip.w)*u_viewport*0.5;
    vec2 padding=vec2(0.75/max(length(pixelsX),1e-6),0.75/max(length(pixelsY),1e-6));
    v_font_pos=base+(corner*2.0-1.0)*padding;
    gl_Position=mvp*vec4(v_font_pos,0.0,1.0);
    v_color=i_color;
}"#;

const FRAGMENT: &str = r#"#version 330 core
uniform sampler2D u_strips;
in vec2 v_font_pos;
in vec4 v_color;
flat in int v_strip_start;
flat in int v_strip_count;
out vec4 color;
vec4 loadTexel(int n){int width=textureSize(u_strips,0).x;return texelFetch(u_strips,ivec2(n%width,n/width),0);}
vec2 quadratic(vec2 a,vec2 b,vec2 c,float t){return mix(mix(a,b,t),mix(b,c,t),t);}
float curveX(vec4 q0,vec4 q1,float y){
    vec2 a=q0.xy,b=q0.zw,c=q1.xy;
    if(q1.z<0.5){float denominator=c.y-a.y;return abs(denominator)<1e-7?a.x:mix(a,c,(y-a.y)/denominator).x;}
    float qa=a.y-2.0*b.y+c.y,qb=2.0*(b.y-a.y),qc=a.y-y,t;
    if(abs(qa)<1e-7)t=-qc/qb;
    else{float root=sqrt(max(qb*qb-4.0*qa*qc,0.0));float t0=(-qb-root)/(2.0*qa),t1=(-qb+root)/(2.0*qa);t=(t0>=-0.0001&&t0<=1.0001)?t0:t1;}
    return quadratic(a,b,c,t).x;
}
float insideGlyph(vec2 p){
    float inside=0.0;
    for(int i=0;i<v_strip_count;i++){
        int base=(v_strip_start+i)*5;
        vec4 bounds=loadTexel(base+4);
        if(p.y<bounds.x||p.y>bounds.y||p.x<bounds.z||p.x>bounds.w)continue;
        vec4 l0=loadTexel(base),l1=loadTexel(base+1),r0=loadTexel(base+2),r1=loadTexel(base+3);
        float xl=curveX(l0,l1,p.y),xr=curveX(r0,r1,p.y);
        if(xl>xr){float swap=xl;xl=xr;xr=swap;}
        inside=max(inside,float(p.x>=xl&&p.x<=xr));
    }
    return inside;
}
void main(){
    vec2 dx=dFdx(v_font_pos),dy=dFdy(v_font_pos);
    float alpha=0.0;
    for(int y=0;y<4;y++)for(int x=0;x<4;x++){
        vec2 offset=(vec2(x,y)+vec2(0.5))/4.0-vec2(0.5);
        alpha+=insideGlyph(v_font_pos+dx*offset.x+dy*offset.y);
    }
    alpha=alpha/16.0*v_color.a;
    color=vec4(v_color.rgb*alpha,alpha);
}"#;

const EXACT_AREA_FRAGMENT: &str = r#"#version 330 core
uniform sampler2D u_strips;
#ifdef INTERVAL_INDEX
uniform sampler2D u_intervals;
#endif
in vec2 v_font_pos;
in vec4 v_color;
flat in int v_strip_start;
flat in int v_strip_count;
flat in int v_interval_base;
flat in vec2 v_y_bounds;
flat in float v_affine;
out vec4 color;
vec4 loadTexel(int n){int width=textureSize(u_strips,0).x;return texelFetch(u_strips,ivec2(n%width,n/width),0);}
#ifdef INTERVAL_INDEX
float loadInterval(int n){int width=textureSize(u_intervals,0).x;return texelFetch(u_intervals,ivec2(n%width,n/width),0).r;}
ivec2 intervalRange(float centerY,float footprintHeight){
    float extent=max(v_y_bounds.y-v_y_bounds.x,1e-6);
    float span=max(footprintHeight/extent,1e-9);
    int level=int(clamp(floor(log2(1.0/span)),0.0,5.0));
    int bins=1<<level;
    int bin=int(clamp(floor((centerY-v_y_bounds.x)/extent*float(bins)),0.0,float(bins-1)));
    int node=bins-1+bin;
    return ivec2(loadInterval(v_interval_base+node*2)+0.5,loadInterval(v_interval_base+node*2+1)+0.5);
}
#endif
vec2 curvePoint(vec4 q0,vec4 q1,float t){
    vec2 a=q0.xy,c=q1.xy;
    if(q1.z<0.5)return mix(a,c,t);
    return mix(mix(a,q0.zw,t),mix(q0.zw,c,t),t);
}
float curveTAtY(vec4 q0,vec4 q1,float y){
    vec2 a=q0.xy,b=q0.zw,c=q1.xy;
    if(q1.z<0.5)return clamp((y-a.y)/(c.y-a.y),0.0,1.0);
    float qa=a.y-2.0*b.y+c.y,qb=2.0*(b.y-a.y),qc=a.y-y,t;
    if(abs(qa)<1e-7)t=-qc/qb;
    else{float root=sqrt(max(qb*qb-4.0*qa*qc,0.0));float t0=(-qb-root)/(2.0*qa),t1=(-qb+root)/(2.0*qa);t=(t0>=-0.0001&&t0<=1.0001)?t0:t1;}
    return clamp(t,0.0,1.0);
}
float curveX(vec4 q0,vec4 q1,float y){return curvePoint(q0,q1,curveTAtY(q0,q1,y)).x;}
float integralXdyAt(vec4 q0,vec4 q1,float t){
    vec2 p0=q0.xy,p2=q1.xy;
    if(q1.z<0.5){float dx=p2.x-p0.x,dy=p2.y-p0.y;return dy*(p0.x*t+0.5*dx*t*t);}
    vec2 p1=q0.zw;
    float ax=p0.x-2.0*p1.x+p2.x,bx=2.0*(p1.x-p0.x);
    float ay=p0.y-2.0*p1.y+p2.y,by=2.0*(p1.y-p0.y);
    float c0=p0.x*by;
    float c1=2.0*p0.x*ay+bx*by;
    float c2=2.0*bx*ay+ax*by;
    float c3=2.0*ax*ay;
    float t2=t*t,t3=t2*t,t4=t2*t2;
    return c0*t+0.5*c1*t2+(c2/3.0)*t3+0.25*c3*t4;
}
float integralXdy(vec4 q0,vec4 q1,float y0,float y1){
    float t0=curveTAtY(q0,q1,y0),t1=curveTAtY(q0,q1,y1);
    return integralXdyAt(q0,q1,t1)-integralXdyAt(q0,q1,t0);
}
void addCut(float y,float y0,float y1,inout float cuts[10],inout int count){
    if(y<=y0+1e-5||y>=y1-1e-5||count>=10)return;
    for(int i=0;i<count;i++)if(abs(cuts[i]-y)<1e-4)return;
    cuts[count++]=y;
}
void addXRoots(vec4 q0,vec4 q1,float edge,float y0,float y1,inout float cuts[10],inout int count){
    vec2 p0=q0.xy,p1=q0.zw,p2=q1.xy;
    if(q1.z<0.5){
        float denominator=p2.x-p0.x;
        if(abs(denominator)>1e-7){float t=(edge-p0.x)/denominator;if(t>0.0&&t<1.0)addCut(curvePoint(q0,q1,t).y,y0,y1,cuts,count);}
        return;
    }
    float a=p0.x-2.0*p1.x+p2.x,b=2.0*(p1.x-p0.x),c=p0.x-edge;
    if(abs(a)<1e-7){if(abs(b)>1e-7){float t=-c/b;if(t>0.0&&t<1.0)addCut(curvePoint(q0,q1,t).y,y0,y1,cuts,count);}return;}
    float discriminant=b*b-4.0*a*c;
    if(discriminant<0.0)return;
    float root=sqrt(discriminant),t0=(-b-root)/(2.0*a),t1=(-b+root)/(2.0*a);
    if(t0>0.0&&t0<1.0)addCut(curvePoint(q0,q1,t0).y,y0,y1,cuts,count);
    if(t1>0.0&&t1<1.0)addCut(curvePoint(q0,q1,t1).y,y0,y1,cuts,count);
}
float clampedCurveIntegral(vec4 q0,vec4 q1,float y0,float y1,float x0,float x1){
    float x=curveX(q0,q1,0.5*(y0+y1));
    if(x<=x0)return x0*(y1-y0);
    if(x>=x1)return x1*(y1-y0);
    return integralXdy(q0,q1,y0,y1);
}
float stripArea(vec4 l0,vec4 l1,vec4 r0,vec4 r1,float y0,float y1,float x0,float x1){
    float cuts[10];int count=2;cuts[0]=y0;cuts[1]=y1;
    addXRoots(l0,l1,x0,y0,y1,cuts,count);addXRoots(l0,l1,x1,y0,y1,cuts,count);
    addXRoots(r0,r1,x0,y0,y1,cuts,count);addXRoots(r0,r1,x1,y0,y1,cuts,count);
    for(int i=1;i<10;i++){if(i>=count)break;float value=cuts[i];int j=i-1;for(;j>=0;j--){if(cuts[j]<=value)break;cuts[j+1]=cuts[j];}cuts[j+1]=value;}
    float area=0.0;
    for(int i=0;i<9;i++){if(i+1>=count)break;float ya=cuts[i],yb=cuts[i+1],ym=0.5*(ya+yb);
        vec4 left0=l0,left1=l1,right0=r0,right1=r1;
        if(curveX(left0,left1,ym)>curveX(right0,right1,ym)){left0=r0;left1=r1;right0=l0;right1=l1;}
        float left=clampedCurveIntegral(left0,left1,ya,yb,x0,x1);
        float right=clampedCurveIntegral(right0,right1,ya,yb,x0,x1);
        area+=max(right-left,0.0);
    }
    return area;
}
#ifndef BOX_ONLY
vec2 edgeLine(vec2 a,vec2 b){float m=(b.x-a.x)/(b.y-a.y);return vec2(m,a.x-m*a.y);}
float lineX(vec2 line,float y){return line.x*y+line.y;}
float lineIntegral(vec2 line,float y0,float y1){return 0.5*line.x*(y1*y1-y0*y0)+line.y*(y1-y0);}
void pixelLines(vec2 c0,vec2 c1,vec2 c2,vec2 c3,float y,out vec2 left,out vec2 right){
    vec2 corners[4]=vec2[4](c0,c1,c2,c3);float leftX=1e30,rightX=-1e30;left=vec2(0);right=vec2(0);
    for(int i=0;i<4;i++){vec2 a=corners[i],b=corners[(i+1)%4];if((a.y>y)==(b.y>y))continue;vec2 line=edgeLine(a,b);float x=lineX(line,y);
        if(x<leftX){leftX=x;left=line;}if(x>rightX){rightX=x;right=line;}
    }
}
void addLineRoots(vec4 q0,vec4 q1,vec2 line,float y0,float y1,inout float cuts[10],inout int count){
    vec2 p0=q0.xy,p1=q0.zw,p2=q1.xy;
    float z0=p0.x-line.x*p0.y-line.y,z2=p2.x-line.x*p2.y-line.y;
    if(q1.z<0.5){float denominator=z2-z0;if(abs(denominator)>1e-7){float t=-z0/denominator;if(t>0.0&&t<1.0)addCut(curvePoint(q0,q1,t).y,y0,y1,cuts,count);}return;}
    float z1=p1.x-line.x*p1.y-line.y,a=z0-2.0*z1+z2,b=2.0*(z1-z0),c=z0;
    if(abs(a)<1e-7){if(abs(b)>1e-7){float t=-c/b;if(t>0.0&&t<1.0)addCut(curvePoint(q0,q1,t).y,y0,y1,cuts,count);}return;}
    float discriminant=b*b-4.0*a*c;if(discriminant<0.0)return;float root=sqrt(discriminant),t0=(-b-root)/(2.0*a),t1=(-b+root)/(2.0*a);
    if(t0>0.0&&t0<1.0)addCut(curvePoint(q0,q1,t0).y,y0,y1,cuts,count);if(t1>0.0&&t1<1.0)addCut(curvePoint(q0,q1,t1).y,y0,y1,cuts,count);
}
float clampedSlantedIntegral(vec4 q0,vec4 q1,float y0,float y1,vec2 left,vec2 right){
    float y=0.5*(y0+y1),x=curveX(q0,q1,y);if(x<=lineX(left,y))return lineIntegral(left,y0,y1);if(x>=lineX(right,y))return lineIntegral(right,y0,y1);return integralXdy(q0,q1,y0,y1);
}
float slantedStripArea(vec4 l0,vec4 l1,vec4 r0,vec4 r1,float y0,float y1,vec2 leftEdge,vec2 rightEdge){
    float cuts[10];int count=2;cuts[0]=y0;cuts[1]=y1;
    addLineRoots(l0,l1,leftEdge,y0,y1,cuts,count);addLineRoots(l0,l1,rightEdge,y0,y1,cuts,count);
    addLineRoots(r0,r1,leftEdge,y0,y1,cuts,count);addLineRoots(r0,r1,rightEdge,y0,y1,cuts,count);
    for(int i=1;i<10;i++){if(i>=count)break;float value=cuts[i];int j=i-1;for(;j>=0;j--){if(cuts[j]<=value)break;cuts[j+1]=cuts[j];}cuts[j+1]=value;}
    float area=0.0;for(int i=0;i<9;i++){if(i+1>=count)break;float ya=cuts[i],yb=cuts[i+1],ym=0.5*(ya+yb);vec4 left0=l0,left1=l1,right0=r0,right1=r1;
        if(curveX(left0,left1,ym)>curveX(right0,right1,ym)){left0=r0;left1=r1;right0=l0;right1=l1;}
        area+=max(clampedSlantedIntegral(right0,right1,ya,yb,leftEdge,rightEdge)-clampedSlantedIntegral(left0,left1,ya,yb,leftEdge,rightEdge),0.0);
    }return area;
}
float affineCoverage(vec2 center,vec2 dx,vec2 dy){
    vec2 c0=center-0.5*dx-0.5*dy,c1=center+0.5*dx-0.5*dy,c2=center+0.5*dx+0.5*dy,c3=center-0.5*dx+0.5*dy;
    float pixelArea=abs(dx.x*dy.y-dx.y*dy.x),area=0.0;
    float pixelMinY=min(min(c0.y,c1.y),min(c2.y,c3.y)),pixelMaxY=max(max(c0.y,c1.y),max(c2.y,c3.y));
    float pixelMinX=min(min(c0.x,c1.x),min(c2.x,c3.x)),pixelMaxX=max(max(c0.x,c1.x),max(c2.x,c3.x));
    int candidateStart=v_strip_start,candidateCount=v_strip_count;
#ifdef INTERVAL_INDEX
    ivec2 candidates=intervalRange(center.y,pixelMaxY-pixelMinY);candidateStart=candidates.x;candidateCount=candidates.y;
#endif
    for(int i=0;i<candidateCount;i++){
#ifdef INTERVAL_INDEX
        int stripIndex=int(loadInterval(candidateStart+i)+0.5);
#else
        int stripIndex=candidateStart+i;
#endif
        int base=stripIndex*5;vec4 bounds=loadTexel(base+4);float y0=max(pixelMinY,bounds.x),y1=min(pixelMaxY,bounds.y);
        if(y0>=y1||pixelMaxX<=bounds.z||pixelMinX>=bounds.w)continue;float bands[10];int bandCount=2;bands[0]=y0;bands[1]=y1;
        addCut(c0.y,y0,y1,bands,bandCount);addCut(c1.y,y0,y1,bands,bandCount);addCut(c2.y,y0,y1,bands,bandCount);addCut(c3.y,y0,y1,bands,bandCount);
        for(int k=1;k<10;k++){if(k>=bandCount)break;float value=bands[k];int j=k-1;for(;j>=0;j--){if(bands[j]<=value)break;bands[j+1]=bands[j];}bands[j+1]=value;}
        vec4 l0=loadTexel(base),l1=loadTexel(base+1),r0=loadTexel(base+2),r1=loadTexel(base+3);
        for(int k=0;k<5;k++){if(k+1>=bandCount)break;float ya=bands[k],yb=bands[k+1];vec2 leftEdge,rightEdge;pixelLines(c0,c1,c2,c3,0.5*(ya+yb),leftEdge,rightEdge);
            area+=slantedStripArea(l0,l1,r0,r1,ya,yb,leftEdge,rightEdge);
        }
    }return clamp(area/max(pixelArea,1e-12),0.0,1.0);
}
#endif
float exactCoverage(vec2 center,vec2 dx,vec2 dy){
    float xRadius=0.5*abs(dx.x),yRadius=0.5*abs(dy.y);
    float x0=center.x-xRadius,x1=center.x+xRadius,y0=center.y-yRadius,y1=center.y+yRadius;
    float area=0.0;
    int candidateStart=v_strip_start,candidateCount=v_strip_count;
#ifdef INTERVAL_INDEX
    ivec2 candidates=intervalRange(center.y,2.0*yRadius);candidateStart=candidates.x;candidateCount=candidates.y;
#endif
    for(int i=0;i<candidateCount;i++){
#ifdef INTERVAL_INDEX
        int stripIndex=int(loadInterval(candidateStart+i)+0.5);
#else
        int stripIndex=candidateStart+i;
#endif
        int base=stripIndex*5;vec4 bounds=loadTexel(base+4);
        float ya=max(y0,bounds.x),yb=min(y1,bounds.y);
        if(ya>=yb||x1<=bounds.z||x0>=bounds.w)continue;
        area+=stripArea(loadTexel(base),loadTexel(base+1),loadTexel(base+2),loadTexel(base+3),ya,yb,x0,x1);
    }
    return clamp(area/max(abs(dx.x*dy.y),1e-12),0.0,1.0);
}
#ifndef BOX_ONLY
float sampledInside(vec2 p){
    float inside=0.0;
    int candidateStart=v_strip_start,candidateCount=v_strip_count;
#ifdef INTERVAL_INDEX
    ivec2 candidates=intervalRange(p.y,0.0);candidateStart=candidates.x;candidateCount=candidates.y;
#endif
    for(int i=0;i<candidateCount;i++){
#ifdef INTERVAL_INDEX
        int stripIndex=int(loadInterval(candidateStart+i)+0.5);
#else
        int stripIndex=candidateStart+i;
#endif
        int base=stripIndex*5;vec4 bounds=loadTexel(base+4);
        if(p.y<bounds.x||p.y>bounds.y||p.x<bounds.z||p.x>bounds.w)continue;
        vec4 l0=loadTexel(base),l1=loadTexel(base+1),r0=loadTexel(base+2),r1=loadTexel(base+3);
        float xl=curveX(l0,l1,p.y),xr=curveX(r0,r1,p.y);if(xl>xr){float swap=xl;xl=xr;xr=swap;}
        inside=max(inside,float(p.x>=xl&&p.x<=xr));
    }
    return inside;
}
#endif
void main(){
    vec2 dx=dFdx(v_font_pos),dy=dFdy(v_font_pos);float alpha=0.0;
#ifdef BOX_ONLY
    alpha=exactCoverage(v_font_pos,dx,dy);
#else
    bool axisAligned=abs(dx.y)<=max(abs(dx.x),1e-6)*1e-4&&abs(dy.x)<=max(abs(dy.y),1e-6)*1e-4;
    if(axisAligned)alpha=exactCoverage(v_font_pos,dx,dy);
    else if(v_affine>0.5)alpha=affineCoverage(v_font_pos,dx,dy);
    else for(int y=0;y<4;y++)for(int x=0;x<4;x++){vec2 offset=(vec2(x,y)+vec2(0.5))/4.0-vec2(0.5);alpha+=sampledInside(v_font_pos+dx*offset.x+dy*offset.y)/16.0;}
#endif
    alpha*=v_color.a;color=vec4(v_color.rgb*alpha,alpha);
}"#;

unsafe fn create_program(
    gl: &glow::Context,
    vertex: &str,
    fragment: &str,
    shader_name: &str,
) -> Result<glow::Program> {
    unsafe {
        let program = gl.create_program().map_err(anyhow::Error::msg)?;
        for (kind, source) in [
            (glow::VERTEX_SHADER, vertex),
            (glow::FRAGMENT_SHADER, fragment),
        ] {
            let shader = gl.create_shader(kind).map_err(anyhow::Error::msg)?;
            gl.shader_source(shader, source);
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                let log = gl.get_shader_info_log(shader);
                gl.delete_shader(shader);
                gl.delete_program(program);
                bail!("{shader_name} shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("{shader_name} shader link failed: {log}");
        }
        Ok(program)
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
