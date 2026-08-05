//! Atlas-free chord fills corrected by implicit quadratic triangles.

use std::{
    collections::HashMap,
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::{Result, bail};
use gl_timer::GpuTimer;
use glow::HasContext as _;
use lyon_path::{Path, math::point};
use lyon_tessellation::{BuffersBuilder, FillOptions, FillTessellator, FillVertex, VertexBuffers};
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};
use ttf_parser::OutlineBuilder;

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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 2],
    implicit: [f32; 2],
    normal: [f32; 2],
    side: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    model: [f32; 16],
    color: [f32; 4],
}

#[derive(Clone, Copy)]
struct CurveTriangle {
    points: [[f32; 2]; 3],
    subtract: bool,
}

struct GlyphGeometry {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    fill_count: usize,
    add_start: usize,
    add_count: usize,
    subtract_start: usize,
    subtract_count: usize,
    line_add_start: usize,
    line_add_count: usize,
    line_subtract_start: usize,
    line_subtract_count: usize,
}

#[derive(Clone, Copy)]
struct Range {
    vertex_start: i32,
    index_start: i32,
    fill_count: i32,
    add_start: i32,
    add_count: i32,
    subtract_start: i32,
    subtract_count: i32,
    line_add_start: i32,
    line_add_count: i32,
    line_subtract_start: i32,
    line_subtract_count: i32,
}

struct Draw {
    range: Range,
    instance_start: usize,
    instance_count: usize,
}

fn cubic_point(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], t: f32) -> [f32; 2] {
    let u = 1.0 - t;
    [
        u * u * u * p0[0] + 3.0 * u * u * t * p1[0] + 3.0 * u * t * t * p2[0] + t * t * t * p3[0],
        u * u * u * p0[1] + 3.0 * u * u * t * p1[1] + 3.0 * u * t * t * p2[1] + t * t * t * p3[1],
    ]
}

fn push_curve(triangles: &mut Vec<CurveTriangle>, p0: [f32; 2], p1: [f32; 2], p2: [f32; 2]) {
    let cross = (p2[0] - p0[0]) * (p1[1] - p0[1]) - (p2[1] - p0[1]) * (p1[0] - p0[0]);
    if cross.abs() > 1.0e-4 {
        triangles.push(CurveTriangle {
            points: [p0, p1, p2],
            subtract: cross < 0.0,
        });
    }
}

fn build_glyph(font: &FontData, glyph_id: u16) -> Result<GlyphGeometry> {
    let mut collector = Collector::default();
    if font
        .face()
        .outline_glyph(ttf_parser::GlyphId(glyph_id), &mut collector)
        .is_none()
    {
        return Ok(GlyphGeometry {
            vertices: vec![],
            indices: vec![],
            fill_count: 0,
            add_start: 0,
            add_count: 0,
            subtract_start: 0,
            subtract_count: 0,
            line_add_start: 0,
            line_add_count: 0,
            line_subtract_start: 0,
            line_subtract_count: 0,
        });
    }
    let mut builder = Path::builder();
    let mut current = None;
    let mut contour_start = None;
    let mut curves = Vec::new();
    let mut lines = Vec::new();
    for command in collector.commands {
        match command {
            Command::Move(p) => {
                builder.begin(point(p[0], p[1]));
                current = Some(p);
                contour_start = Some(p);
            }
            Command::Line(p) => {
                if let Some(start) = current {
                    lines.push([start, p]);
                }
                builder.line_to(point(p[0], p[1]));
                current = Some(p);
            }
            Command::Quadratic(control, end) => {
                if let Some(start) = current {
                    push_curve(&mut curves, start, control, end);
                    lines.push([start, end]);
                }
                builder.line_to(point(end[0], end[1]));
                current = Some(end);
            }
            Command::Cubic(c1, c2, end) => {
                if let Some(start) = current {
                    let mut previous = start;
                    for step in 1..=8 {
                        let t0 = (step - 1) as f32 / 8.0;
                        let t1 = step as f32 / 8.0;
                        let a = cubic_point(start, c1, c2, end, t0);
                        let b = cubic_point(start, c1, c2, end, (t0 + t1) * 0.5);
                        let c = cubic_point(start, c1, c2, end, t1);
                        let control = [
                            2.0 * b[0] - 0.5 * (a[0] + c[0]),
                            2.0 * b[1] - 0.5 * (a[1] + c[1]),
                        ];
                        push_curve(&mut curves, previous, control, c);
                        lines.push([previous, c]);
                        builder.line_to(point(c[0], c[1]));
                        previous = c;
                    }
                }
                current = Some(end);
            }
            Command::Close => {
                if let (Some(start), Some(end)) = (contour_start, current)
                    && start != end
                {
                    lines.push([end, start]);
                }
                builder.close();
                current = None;
                contour_start = None;
            }
        }
    }
    let mut mesh: VertexBuffers<Vertex, u32> = VertexBuffers::new();
    FillTessellator::new()
        .tessellate_path(
            &builder.build(),
            &FillOptions::default(),
            &mut BuffersBuilder::new(&mut mesh, |v: FillVertex<'_>| Vertex {
                position: [v.position().x, v.position().y],
                implicit: [0.0, 0.0],
                normal: [0.0, 0.0],
                side: 0.0,
            }),
        )
        .map_err(|e| anyhow::anyhow!("could not tessellate chord glyph {glyph_id}: {e:?}"))?;
    let fill_count = mesh.indices.len();
    let append =
        |subtract: bool, vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>| -> Result<usize> {
            let start = indices.len();
            for curve in curves.iter().filter(|curve| curve.subtract == subtract) {
                let base = u32::try_from(vertices.len())?;
                vertices.extend([
                    Vertex {
                        position: curve.points[0],
                        implicit: [0.0, 0.0],
                        normal: [0.0, 0.0],
                        side: 0.0,
                    },
                    Vertex {
                        position: curve.points[1],
                        implicit: [0.5, 0.0],
                        normal: [0.0, 0.0],
                        side: 0.0,
                    },
                    Vertex {
                        position: curve.points[2],
                        implicit: [1.0, 1.0],
                        normal: [0.0, 0.0],
                        side: 0.0,
                    },
                ]);
                indices.extend([base, base + 1, base + 2]);
            }
            Ok(indices.len() - start)
        };
    let add_start = mesh.indices.len();
    let add_count = append(false, &mut mesh.vertices, &mut mesh.indices)?;
    let subtract_start = mesh.indices.len();
    let subtract_count = append(true, &mut mesh.vertices, &mut mesh.indices)?;
    let append_lines = |inside: bool,
                        vertices: &mut Vec<Vertex>,
                        indices: &mut Vec<u32>|
     -> Result<usize> {
        let start = indices.len();
        let outer_side = if inside { 1.0 } else { -1.0 };
        for [p0, p1] in &lines {
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let length = (dx * dx + dy * dy).sqrt();
            if length <= 1.0e-4 {
                continue;
            }
            let normal = [dy / length, -dx / length];
            let base = u32::try_from(vertices.len())?;
            for (position, side) in [(*p0, 0.0), (*p1, 0.0), (*p1, outer_side), (*p0, outer_side)] {
                vertices.push(Vertex {
                    position,
                    implicit: [0.0, 0.0],
                    normal,
                    side,
                });
            }
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Ok(indices.len() - start)
    };
    let line_add_start = mesh.indices.len();
    let line_add_count = append_lines(false, &mut mesh.vertices, &mut mesh.indices)?;
    let line_subtract_start = mesh.indices.len();
    let line_subtract_count = append_lines(true, &mut mesh.vertices, &mut mesh.indices)?;
    Ok(GlyphGeometry {
        vertices: mesh.vertices,
        indices: mesh.indices,
        fill_count,
        add_start,
        add_count,
        subtract_start,
        subtract_count,
        line_add_start,
        line_add_count,
        line_subtract_start,
        line_subtract_count,
    })
}

pub struct ImplicitQuadraticRenderer {
    gl: Arc<glow::Context>,
    fill_program: glow::Program,
    curve_program: glow::Program,
    line_add_program: glow::Program,
    line_subtract_program: glow::Program,
    vao: glow::VertexArray,
    vertex_buffer: glow::Buffer,
    index_buffer: glow::Buffer,
    instance_buffer: glow::Buffer,
    glyphs: HashMap<u16, GlyphGeometry>,
    ranges: HashMap<u16, Range>,
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    instances: Vec<Instance>,
    draws: Vec<Draw>,
    rendered_glyphs: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl ImplicitQuadraticRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_with_curve_shader(gl, font, layout, CURVE_FRAGMENT)
    }

    fn new_with_curve_shader(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        curve_fragment: &str,
    ) -> Result<Self> {
        let (
            fill_program,
            curve_program,
            line_add_program,
            line_subtract_program,
            vao,
            vertex_buffer,
            index_buffer,
            instance_buffer,
        ) = unsafe {
            let fill = create_program(&gl, FILL_FRAGMENT)?;
            let curve = create_program(&gl, curve_fragment)?;
            let line_add = create_program(&gl, LINE_ADD_FRAGMENT)?;
            let line_subtract = create_program(&gl, LINE_SUBTRACT_FRAGMENT)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let vb = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let ib = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let instances = gl.create_buffer().map_err(anyhow::Error::msg)?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vb));
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ib));
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, size_of::<Vertex>() as i32, 0);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 2, glow::FLOAT, false, size_of::<Vertex>() as i32, 8);
            gl.enable_vertex_attrib_array(3);
            gl.vertex_attrib_pointer_f32(3, 2, glow::FLOAT, false, size_of::<Vertex>() as i32, 16);
            gl.enable_vertex_attrib_array(4);
            gl.vertex_attrib_pointer_f32(4, 1, glow::FLOAT, false, size_of::<Vertex>() as i32, 24);
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(instances));
            for location in 5..10 {
                gl.enable_vertex_attrib_array(location);
                gl.vertex_attrib_pointer_f32(
                    location,
                    4,
                    glow::FLOAT,
                    false,
                    size_of::<Instance>() as i32,
                    (location - 5) as i32 * 16,
                );
                gl.vertex_attrib_divisor(location, 1);
            }
            (fill, curve, line_add, line_subtract, vao, vb, ib, instances)
        };
        let timer = Mutex::new(GpuTimer::new(gl.clone()));
        let mut result = Self {
            gl,
            fill_program,
            curve_program,
            line_add_program,
            line_subtract_program,
            vao,
            vertex_buffer,
            index_buffer,
            instance_buffer,
            glyphs: HashMap::new(),
            ranges: HashMap::new(),
            vertices: vec![],
            indices: vec![],
            instances: vec![],
            draws: vec![],
            rendered_glyphs: 0,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
            timer,
        };
        result.prepare(font, layout)?;
        Ok(result)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Implicit quadratics",
            description: "Chord mesh with analytic quadratic correction triangles",
            resolution_independent: true,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let mut changed = false;
        for glyph in &layout.glyphs {
            if let std::collections::hash_map::Entry::Vacant(entry) =
                self.glyphs.entry(glyph.glyph_id)
            {
                entry.insert(build_glyph(font, glyph.glyph_id)?);
                changed = true;
            }
        }
        if changed {
            self.rebuild()?;
        }
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        self.draws.clear();
        self.rendered_glyphs = 0;
        for glyph in &scene.glyphs {
            let Some(range) = self.ranges.get(&glyph.glyph_id).copied() else {
                continue;
            };
            if range.fill_count == 0 {
                continue;
            }
            let start = self.instances.len();
            self.instances.push(Instance {
                model: glyph.model,
                color: glyph.color,
            });
            self.rendered_glyphs += 1;
            self.draws.push(Draw {
                range,
                instance_start: start,
                instance_count: 1,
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
            "implicit instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    fn rebuild(&mut self) -> Result<()> {
        self.vertices.clear();
        self.indices.clear();
        self.ranges.clear();
        let mut ids: Vec<_> = self.glyphs.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            let glyph = &self.glyphs[&id];
            let vertex_start = i32::try_from(self.vertices.len())?;
            let index_start = i32::try_from(self.indices.len())?;
            self.vertices.extend_from_slice(&glyph.vertices);
            self.indices.extend_from_slice(&glyph.indices);
            self.ranges.insert(
                id,
                Range {
                    vertex_start,
                    index_start,
                    fill_count: i32::try_from(glyph.fill_count)?,
                    add_start: i32::try_from(glyph.add_start)?,
                    add_count: i32::try_from(glyph.add_count)?,
                    subtract_start: i32::try_from(glyph.subtract_start)?,
                    subtract_count: i32::try_from(glyph.subtract_count)?,
                    line_add_start: i32::try_from(glyph.line_add_start)?,
                    line_add_count: i32::try_from(glyph.line_add_count)?,
                    line_subtract_start: i32::try_from(glyph.line_subtract_start)?,
                    line_subtract_count: i32::try_from(glyph.line_subtract_count)?,
                },
            );
        }
        unsafe {
            self.gl
                .bind_buffer(glow::ARRAY_BUFFER, Some(self.vertex_buffer));
            self.gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&self.vertices),
                glow::STATIC_DRAW,
            );
            self.gl
                .bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.index_buffer));
            self.gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                bytemuck::cast_slice(&self.indices),
                glow::STATIC_DRAW,
            );
        }
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "implicit vertices",
            self.vertices.len() * size_of::<Vertex>(),
        );
        self.ledger.set(
            ResourceKind::IndexBuffer,
            "implicit indices",
            self.indices.len() * size_of::<u32>(),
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
            self.gl.bind_vertex_array(Some(self.vao));
            self.gl.disable(glow::BLEND);
            self.gl.use_program(Some(self.fill_program));
            set_frame(&self.gl, self.fill_program, frame);
            self.draw_pass(|r| (0, r.fill_count));
            self.gl.enable(glow::BLEND);
            self.gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
            self.gl.use_program(Some(self.curve_program));
            set_frame(&self.gl, self.curve_program, frame);
            self.draw_pass(|r| (r.add_start, r.add_count));
            self.gl.blend_func(glow::ZERO, glow::ONE_MINUS_SRC_ALPHA);
            self.draw_pass(|r| (r.subtract_start, r.subtract_count));
            self.gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
            self.gl.use_program(Some(self.line_add_program));
            set_frame(&self.gl, self.line_add_program, frame);
            self.draw_pass(|r| (r.line_add_start, r.line_add_count));
            self.gl.blend_func(glow::ZERO, glow::ONE_MINUS_SRC_ALPHA);
            self.gl.use_program(Some(self.line_subtract_program));
            set_frame(&self.gl, self.line_subtract_program, frame);
            self.draw_pass(|r| (r.line_subtract_start, r.line_subtract_count));
            self.gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
        }
        timer.end();
        let triangles = self
            .draws
            .iter()
            .map(|d| {
                ((d.range.fill_count
                    + d.range.add_count
                    + d.range.subtract_count
                    + d.range.line_add_count
                    + d.range.line_subtract_count) as usize
                    / 3)
                    * d.instance_count
            })
            .sum();
        FrameMetrics {
            cpu_prepare: std::time::Duration::from_micros(self.prepare_micros as u64),
            cpu_submit: started.elapsed(),
            glyphs: self.rendered_glyphs,
            draw_calls: u32::try_from(self.draws.len() * 5).unwrap(),
            triangles,
            gpu_bytes: self.ledger.gpu_bytes(),
            gpu_elapsed: timer.latest(),
        }
    }

    unsafe fn draw_pass(&self, select: impl Fn(Range) -> (i32, i32)) {
        for draw in &self.draws {
            let (relative, count) = select(draw.range);
            if count == 0 {
                continue;
            }
            unsafe {
                self.gl
                    .bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_buffer));
                for location in 5..10 {
                    self.gl.vertex_attrib_pointer_f32(
                        location,
                        4,
                        glow::FLOAT,
                        false,
                        size_of::<Instance>() as i32,
                        i32::try_from(
                            draw.instance_start * size_of::<Instance>()
                                + (location - 5) as usize * 16,
                        )
                        .unwrap(),
                    );
                }
                self.gl.draw_elements_instanced_base_vertex(
                    glow::TRIANGLES,
                    count,
                    glow::UNSIGNED_INT,
                    (draw.range.index_start + relative) * size_of::<u32>() as i32,
                    draw.instance_count as i32,
                    draw.range.vertex_start,
                );
            }
        }
    }

    pub fn gpu_bytes(&self) -> usize {
        self.ledger.gpu_bytes()
    }
}

pub struct QuadratureImplicitRenderer(ImplicitQuadraticRenderer);

impl QuadratureImplicitRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(ImplicitQuadraticRenderer::new_with_curve_shader(
            gl,
            font,
            layout,
            QUADRATURE_CURVE_FRAGMENT,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Implicit quadrature",
            description: "Chord mesh with 4 by 4 quadrature-prefiltered curve corrections",
            resolution_independent: true,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.0.prepare(font, layout)
    }

    pub fn render(&self, viewport: [f32; 2]) -> FrameMetrics {
        self.0.render(viewport)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.0.update_scene(scene);
    }
    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.0.render_frame(frame)
    }

    pub fn gpu_bytes(&self) -> usize {
        self.0.gpu_bytes()
    }
}

impl Renderer for QuadratureImplicitRenderer {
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

impl Drop for ImplicitQuadraticRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.fill_program);
            self.gl.delete_program(self.curve_program);
            self.gl.delete_program(self.line_add_program);
            self.gl.delete_program(self.line_subtract_program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.vertex_buffer);
            self.gl.delete_buffer(self.index_buffer);
            self.gl.delete_buffer(self.instance_buffer);
        }
    }
}

impl Renderer for ImplicitQuadraticRenderer {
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

const VERTEX_SHADER: &str = r#"#version 330 core
layout(location=0) in vec2 i_position;layout(location=2) in vec2 i_implicit;layout(location=3) in vec2 i_normal;layout(location=4) in float i_side;
layout(location=5) in vec4 i_model0;layout(location=6) in vec4 i_model1;layout(location=7) in vec4 i_model2;layout(location=8) in vec4 i_model3;layout(location=9) in vec4 i_color;
uniform vec2 u_viewport;uniform mat4 u_view;uniform mat4 u_projection;out vec2 v_implicit;out float v_side;out vec4 v_color;
void main(){mat4 model=mat4(i_model0,i_model1,i_model2,i_model3);vec4 clip=u_projection*u_view*model*vec4(i_position,0,1);vec4 nclip=u_projection*u_view*model*vec4(i_position+i_normal,0,1);vec2 d=(nclip.xy/nclip.w-clip.xy/clip.w)*u_viewport;if(length(d)>1e-5)clip.xy+=normalize(d)*i_side*vec2(1.5/u_viewport.x,1.5/u_viewport.y)*clip.w;gl_Position=clip;v_implicit=i_implicit;v_side=i_side;v_color=i_color;}"#;
const FILL_FRAGMENT: &str = r#"#version 330 core
in vec4 v_color;out vec4 color;void main(){color=vec4(v_color.rgb*v_color.a,v_color.a);}"#;
const CURVE_FRAGMENT: &str = r#"#version 330 core
in vec2 v_implicit;in vec4 v_color;out vec4 color;void main(){float f=v_implicit.x*v_implicit.x-v_implicit.y;float a=clamp(0.5-f/max(fwidth(f),1e-6),0.0,1.0)*v_color.a;color=vec4(v_color.rgb*a,a);}"#;
const QUADRATURE_CURVE_FRAGMENT: &str = r#"#version 330 core
in vec2 v_implicit;in vec4 v_color;out vec4 color;
void main(){vec2 dx=dFdx(v_implicit),dy=dFdy(v_implicit);float a=0.0;for(int iy=0;iy<4;iy++){for(int ix=0;ix<4;ix++){vec2 offset=(vec2(ix,iy)+vec2(0.5))/4.0-vec2(0.5);vec2 uv=v_implicit+dx*offset.x+dy*offset.y;a+=float(uv.x*uv.x-uv.y<=0.0);}}a=a/16.0*v_color.a;color=vec4(v_color.rgb*a,a);}"#;
const LINE_ADD_FRAGMENT: &str = r#"#version 330 core
in float v_side;in vec4 v_color;out vec4 color;void main(){float a=clamp(0.5+v_side/max(fwidth(v_side),1e-6),0.0,1.0)*v_color.a;color=vec4(v_color.rgb*a,a);}"#;
const LINE_SUBTRACT_FRAGMENT: &str = r#"#version 330 core
in float v_side;in vec4 v_color;out vec4 color;void main(){float a=clamp(0.5-v_side/max(fwidth(v_side),1e-6),0.0,1.0)*v_color.a;color=vec4(v_color.rgb*a,a);}"#;

unsafe fn set_frame(gl: &glow::Context, program: glow::Program, frame: RenderFrame) {
    unsafe {
        if let Some(location) = gl.get_uniform_location(program, "u_viewport") {
            gl.uniform_2_f32(
                Some(&location),
                frame.viewport_px[0] as f32,
                frame.viewport_px[1] as f32,
            );
        }
        for (name, matrix) in [
            ("u_view", &frame.camera.view),
            ("u_projection", &frame.camera.projection),
        ] {
            if let Some(location) = gl.get_uniform_location(program, name) {
                gl.uniform_matrix_4_f32_slice(Some(&location), false, matrix);
            }
        }
    }
}

unsafe fn create_program(gl: &glow::Context, fragment: &str) -> Result<glow::Program> {
    unsafe {
        let program = gl.create_program().map_err(anyhow::Error::msg)?;
        for (kind, source) in [
            (glow::VERTEX_SHADER, VERTEX_SHADER),
            (glow::FRAGMENT_SHADER, fragment),
        ] {
            let shader = gl.create_shader(kind).map_err(anyhow::Error::msg)?;
            gl.shader_source(shader, source);
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                let log = gl.get_shader_info_log(shader);
                gl.delete_shader(shader);
                gl.delete_program(program);
                bail!("implicit-quadratic shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("implicit-quadratic shader link failed: {log}");
        }
        Ok(program)
    }
}
