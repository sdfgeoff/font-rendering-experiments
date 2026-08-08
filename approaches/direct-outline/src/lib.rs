//! One-draw, atlas-free evaluation of original TTF outline segments.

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
use ttf_parser::OutlineBuilder;

mod bvh;
pub use bvh::{BvhOutlineRenderer, CompactFluxBvhRenderer, FluxBvhRenderer};
mod edge_flux;
pub use edge_flux::PolygonFluxRenderer;
pub use edge_flux::{EdgeFluxRenderer, HalfEdgeFluxRenderer, PackedEdgeFluxRenderer};
mod scanline;
pub use scanline::ScanlineStripRenderer;
mod programs;
pub use programs::StripCellRenderer;
mod projective;
pub use projective::{ExactAreaStripRenderer, IntervalStripRenderer, ProjectiveStripRenderer};

#[derive(Clone, Copy)]
enum Command {
    Move([f32; 2]),
    Line([f32; 2]),
    Quadratic([f32; 2], [f32; 2]),
    Cubic([f32; 2], [f32; 2], [f32; 2]),
    Close,
}

#[derive(Default)]
struct Collector {
    commands: Vec<Command>,
}

impl OutlineBuilder for Collector {
    fn move_to(&mut self, x: f32, y: f32) {
        self.commands.push(Command::Move([x, y]));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.commands.push(Command::Line([x, y]));
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.commands.push(Command::Quadratic([x1, y1], [x, y]));
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.commands
            .push(Command::Cubic([x1, y1], [x2, y2], [x, y]));
    }
    fn close(&mut self) {
        self.commands.push(Command::Close);
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Segment {
    pub(crate) p0: [f32; 2],
    pub(crate) p1: [f32; 2],
    pub(crate) p2: [f32; 2],
    pub(crate) quadratic: bool,
}

#[derive(Clone, Copy)]
struct GlyphRange {
    offset: usize,
    count: usize,
    bounds: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    bounds: [f32; 4],
    range: [f32; 4],
    model_rows: [f32; 12],
    color: [f32; 4],
}

pub(crate) fn affine_model_rows(model: [f32; 16]) -> [f32; 12] {
    debug_assert!(model[3].abs() < 1.0e-6);
    debug_assert!(model[7].abs() < 1.0e-6);
    debug_assert!(model[11].abs() < 1.0e-6);
    debug_assert!((model[15] - 1.0).abs() < 1.0e-6);
    [
        model[0], model[4], model[8], model[12], model[1], model[5], model[9], model[13], model[2],
        model[6], model[10], model[14],
    ]
}

fn cubic_point(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], t: f32) -> [f32; 2] {
    let u = 1.0 - t;
    [
        u * u * u * p0[0] + 3.0 * u * u * t * p1[0] + 3.0 * u * t * t * p2[0] + t * t * t * p3[0],
        u * u * u * p0[1] + 3.0 * u * u * t * p1[1] + 3.0 * u * t * t * p2[1] + t * t * t * p3[1],
    ]
}

pub(crate) fn collect_segments(font: &FontData, glyph_id: u16) -> Vec<Segment> {
    let mut collector = Collector::default();
    if font
        .face()
        .outline_glyph(ttf_parser::GlyphId(glyph_id), &mut collector)
        .is_none()
    {
        return Vec::new();
    }
    let mut result = Vec::new();
    let mut current = None;
    let mut start = None;
    for command in collector.commands {
        match command {
            Command::Move(p) => {
                current = Some(p);
                start = Some(p);
            }
            Command::Line(p) => {
                if let Some(p0) = current {
                    result.push(Segment {
                        p0,
                        p1: p,
                        p2: p,
                        quadratic: false,
                    });
                }
                current = Some(p);
            }
            Command::Quadratic(p1, p2) => {
                if let Some(p0) = current {
                    result.push(Segment {
                        p0,
                        p1,
                        p2,
                        quadratic: true,
                    });
                }
                current = Some(p2);
            }
            Command::Cubic(c1, c2, p3) => {
                if let Some(p0) = current {
                    let mut a = p0;
                    for step in 1..=8 {
                        let t0 = (step - 1) as f32 / 8.0;
                        let t1 = step as f32 / 8.0;
                        let b = cubic_point(p0, c1, c2, p3, (t0 + t1) * 0.5);
                        let c = cubic_point(p0, c1, c2, p3, t1);
                        let control = [
                            2.0 * b[0] - 0.5 * (a[0] + c[0]),
                            2.0 * b[1] - 0.5 * (a[1] + c[1]),
                        ];
                        result.push(Segment {
                            p0: a,
                            p1: control,
                            p2: c,
                            quadratic: true,
                        });
                        a = c;
                    }
                }
                current = Some(p3);
            }
            Command::Close => {
                if let (Some(p0), Some(p1)) = (current, start) {
                    if p0 != p1 {
                        result.push(Segment {
                            p0,
                            p1,
                            p2: p1,
                            quadratic: false,
                        });
                    }
                }
                current = None;
                start = None;
            }
        }
    }
    result
}

pub struct DirectOutlineRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    segment_texture: glow::Texture,
    ranges: HashMap<u16, GlyphRange>,
    segments: Vec<Segment>,
    instances: Vec<Instance>,
    rendered_glyphs: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl DirectOutlineRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let (program, vao, instance_buffer, segment_texture) = unsafe {
            let program = create_program(&gl)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let texture = gl.create_texture().map_err(anyhow::Error::msg)?;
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
            (program, vao, buffer, texture)
        };
        let mut result = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            segment_texture,
            ranges: HashMap::new(),
            segments: Vec::new(),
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
            name: "Direct outline",
            description: "One quad per glyph; fragment shader evaluates original outline segments",
            resolution_independent: true,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let mut changed = false;
        for glyph in &layout.glyphs {
            if !self.ranges.contains_key(&glyph.glyph_id) {
                let glyph_segments = collect_segments(font, glyph.glyph_id);
                let bounds = font
                    .face()
                    .glyph_bounding_box(ttf_parser::GlyphId(glyph.glyph_id))
                    .map(|b| {
                        [
                            f32::from(b.x_min),
                            f32::from(b.y_min),
                            f32::from(b.x_max),
                            f32::from(b.y_max),
                        ]
                    })
                    .unwrap_or([0.0; 4]);
                let range = GlyphRange {
                    offset: self.segments.len(),
                    count: glyph_segments.len(),
                    bounds,
                };
                self.segments.extend(glyph_segments);
                self.ranges.insert(glyph.glyph_id, range);
                changed = true;
            }
        }
        if changed {
            self.upload_segments()?;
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
            if range.count == 0 {
                continue;
            }
            self.instances.push(Instance {
                bounds: range.bounds,
                range: [range.offset as f32, range.count as f32, 0.0, 0.0],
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
            "direct instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    fn upload_segments(&mut self) -> Result<()> {
        let texels = (self.segments.len() * 2).max(1);
        let width = texels.next_power_of_two().min(2048);
        let height = texels.div_ceil(width);
        let mut data = vec![0.0f32; width * height * 4];
        for (index, segment) in self.segments.iter().enumerate() {
            let a = index * 8;
            data[a..a + 4].copy_from_slice(&[
                segment.p0[0],
                segment.p0[1],
                segment.p1[0],
                segment.p1[1],
            ]);
            data[a + 4..a + 8].copy_from_slice(&[
                segment.p2[0],
                segment.p2[1],
                if segment.quadratic { 1.0 } else { 0.0 },
                0.0,
            ]);
        }
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.segment_texture));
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
            "direct segments",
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
        unsafe {
            self.gl.use_program(Some(self.program));
            self.gl.bind_vertex_array(Some(self.vao));
            self.gl
                .bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_buffer));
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
                .bind_texture(glow::TEXTURE_2D, Some(self.segment_texture));
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_segments") {
                self.gl.uniform_1_i32(Some(&location), 0);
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

impl Drop for DirectOutlineRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.segment_texture);
        }
    }
}

impl Renderer for DirectOutlineRenderer {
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

const VERTEX: &str = include_str!("../shaders/direct.vert");

const FRAGMENT: &str = include_str!("../shaders/direct.frag");

unsafe fn create_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create_shader_program(
            gl,
            "direct outline",
            "approaches/direct-outline/shaders/direct.vert",
            VERTEX,
            "approaches/direct-outline/shaders/direct.frag",
            FRAGMENT,
        )
    }
}

pub(crate) unsafe fn create_shader_program(
    gl: &glow::Context,
    name: &str,
    vertex_path: &str,
    vertex: &str,
    fragment_path: &str,
    fragment: &str,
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
