//! Atlas-free tessellated outline rendering.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::Result;
use gl_timer::GpuTimer;
use glow::HasContext as _;
use lyon_path::{Path, Side, math::point};
use lyon_tessellation::{
    BuffersBuilder, FillOptions, FillTessellator, FillVertex, StrokeOptions, StrokeTessellator,
    StrokeVertex, VertexBuffers,
};
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, affine_model_rows, layout_scene, orthographic_camera,
};
use ttf_parser::OutlineBuilder;

mod triangle_area;
pub use triangle_area::TriangleAreaRenderer;

const TESSELLATION_TOLERANCE: f32 = 0.25;

enum PathCommand {
    Move(f32, f32),
    Line(f32, f32),
    Quadratic(f32, f32, f32, f32),
    Cubic(f32, f32, f32, f32, f32, f32),
    Close,
}

#[derive(Default)]
struct CommandCollector {
    commands: Vec<PathCommand>,
}

impl OutlineBuilder for CommandCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        self.commands.push(PathCommand::Move(x, y));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.commands.push(PathCommand::Line(x, y));
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.commands.push(PathCommand::Quadratic(x1, y1, x, y));
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.commands.push(PathCommand::Cubic(x1, y1, x2, y2, x, y));
    }

    fn close(&mut self) {
        self.commands.push(PathCommand::Close);
    }
}

struct GlyphMesh {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    fill_index_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MeshVertex {
    position: [f32; 2],
    normal: [f32; 2],
    coverage: f32,
}

#[derive(Clone, Copy)]
struct MeshRange {
    vertex_start: i32,
    index_start: i32,
    index_count: i32,
    fill_index_count: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    model_rows: [f32; 12],
    color: [f32; 4],
}

struct MeshDraw {
    range: MeshRange,
    instance_start: usize,
    instance_count: usize,
    fringe_instance_count: usize,
}

fn tessellate_glyph(font: &FontData, glyph_id: u16) -> Result<GlyphMesh> {
    let mut collector = CommandCollector::default();
    if font
        .face()
        .outline_glyph(ttf_parser::GlyphId(glyph_id), &mut collector)
        .is_none()
    {
        return Ok(GlyphMesh {
            vertices: Vec::new(),
            indices: Vec::new(),
            fill_index_count: 0,
        });
    }
    let mut builder = Path::builder();
    for command in collector.commands {
        match command {
            PathCommand::Move(x, y) => {
                builder.begin(point(x, y));
            }
            PathCommand::Line(x, y) => {
                builder.line_to(point(x, y));
            }
            PathCommand::Quadratic(x1, y1, x, y) => {
                builder.quadratic_bezier_to(point(x1, y1), point(x, y));
            }
            PathCommand::Cubic(x1, y1, x2, y2, x, y) => {
                builder.cubic_bezier_to(point(x1, y1), point(x2, y2), point(x, y));
            }
            PathCommand::Close => builder.close(),
        }
    }
    let path = builder.build();
    let mut geometry: VertexBuffers<MeshVertex, u32> = VertexBuffers::new();
    FillTessellator::new()
        .tessellate_path(
            &path,
            &FillOptions::default().with_tolerance(TESSELLATION_TOLERANCE),
            &mut BuffersBuilder::new(&mut geometry, |vertex: FillVertex<'_>| MeshVertex {
                position: [vertex.position().x, vertex.position().y],
                normal: [0.0, 0.0],
                coverage: 1.0,
            }),
        )
        .map_err(|error| anyhow::anyhow!("could not tessellate glyph {glyph_id}: {error:?}"))?;
    let fill_index_count = u32::try_from(geometry.indices.len())?;
    let fringe_base = u32::try_from(geometry.vertices.len())?;
    let mut fringe: VertexBuffers<MeshVertex, u32> = VertexBuffers::new();
    StrokeTessellator::new()
        .tessellate_path(
            &path,
            &StrokeOptions::default()
                .with_line_width(2.0)
                .with_tolerance(TESSELLATION_TOLERANCE),
            &mut BuffersBuilder::new(&mut fringe, |vertex: StrokeVertex<'_, '_>| {
                let center = vertex.position_on_path();
                let normal = vertex.normal();
                MeshVertex {
                    position: [center.x, center.y],
                    normal: [normal.x, normal.y],
                    coverage: if vertex.side() == Side::Negative {
                        1.0
                    } else {
                        0.0
                    },
                }
            }),
        )
        .map_err(|error| anyhow::anyhow!("could not fringe glyph {glyph_id}: {error:?}"))?;
    geometry.vertices.extend(fringe.vertices);
    geometry
        .indices
        .extend(fringe.indices.into_iter().map(|index| fringe_base + index));
    Ok(GlyphMesh {
        vertices: geometry.vertices,
        indices: geometry.indices,
        fill_index_count,
    })
}

/// Resolves the font's nonzero fill and returns only directed exterior edges.
/// Shared tessellation edges cancel, so overlapping source contours do not
/// appear more than once in the resulting filled-region boundary.
pub fn tessellated_boundary_segments(
    font: &FontData,
    glyph_id: u16,
) -> Result<Vec<([f32; 2], [f32; 2])>> {
    let mesh = tessellate_glyph(font, glyph_id)?;
    let mut edges = HashMap::<(u32, u32), (u32, u32)>::new();
    for triangle in mesh.indices[..mesh.fill_index_count as usize].chunks_exact(3) {
        let indices = [triangle[0], triangle[1], triangle[2]];
        for (from, to) in [
            (indices[0], indices[1]),
            (indices[1], indices[2]),
            (indices[2], indices[0]),
        ] {
            let key = if from < to { (from, to) } else { (to, from) };
            if edges.remove(&key).is_none() {
                edges.insert(key, (from, to));
            }
        }
    }
    Ok(edges
        .into_values()
        .map(|(from, to)| {
            (
                mesh.vertices[from as usize].position,
                mesh.vertices[to as usize].position,
            )
        })
        .collect())
}

pub struct MeshRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    vertex_buffer: glow::Buffer,
    index_buffer: glow::Buffer,
    instance_buffer: glow::Buffer,
    meshes: HashMap<u16, GlyphMesh>,
    ranges: HashMap<u16, MeshRange>,
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    instances: Vec<Instance>,
    draws: Vec<MeshDraw>,
    rendered_glyphs: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl MeshRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let (program, vao, vertex_buffer, index_buffer, instance_buffer) = unsafe {
            let program = create_program(&gl)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let vertex_buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let index_buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let instance_buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vertex_buffer));
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(index_buffer));
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 20, 0);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 2, glow::FLOAT, false, 20, 8);
            gl.enable_vertex_attrib_array(3);
            gl.vertex_attrib_pointer_f32(3, 1, glow::FLOAT, false, 20, 16);
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(instance_buffer));
            for location in 4..8 {
                gl.enable_vertex_attrib_array(location);
                gl.vertex_attrib_pointer_f32(
                    location,
                    4,
                    glow::FLOAT,
                    false,
                    size_of::<Instance>() as i32,
                    (location - 4) as i32 * 16,
                );
                gl.vertex_attrib_divisor(location, 1);
            }
            (program, vao, vertex_buffer, index_buffer, instance_buffer)
        };
        let timer = Mutex::new(GpuTimer::new(gl.clone()));
        let mut renderer = Self {
            gl,
            program,
            vao,
            vertex_buffer,
            index_buffer,
            instance_buffer,
            meshes: HashMap::new(),
            ranges: HashMap::new(),
            vertices: Vec::new(),
            indices: Vec::new(),
            instances: Vec::new(),
            draws: Vec::new(),
            rendered_glyphs: 0,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
            timer,
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Tessellated mesh",
            description: "Atlas-free cached outline meshes; instanced draw per unique glyph",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let mut meshes_changed = false;
        for glyph in &layout.glyphs {
            if let std::collections::hash_map::Entry::Vacant(entry) =
                self.meshes.entry(glyph.glyph_id)
            {
                entry.insert(tessellate_glyph(font, glyph.glyph_id)?);
                meshes_changed = true;
            }
        }
        if meshes_changed {
            self.rebuild_mesh_buffers()?;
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
            if range.index_count == 0 {
                continue;
            }
            let instance_start = self.instances.len();
            self.instances.push(Instance {
                model_rows: affine_model_rows(glyph.model),
                color: glyph.color,
            });
            self.rendered_glyphs += 1;
            self.draws.push(MeshDraw {
                range,
                instance_start,
                instance_count: 1,
                fringe_instance_count: 1,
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
            "mesh instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    fn rebuild_mesh_buffers(&mut self) -> Result<()> {
        self.vertices.clear();
        self.indices.clear();
        self.ranges.clear();
        let mut glyph_ids: Vec<u16> = self.meshes.keys().copied().collect();
        glyph_ids.sort_unstable();
        for glyph_id in glyph_ids {
            let mesh = &self.meshes[&glyph_id];
            let vertex_start = i32::try_from(self.vertices.len())?;
            let index_start = i32::try_from(self.indices.len())?;
            self.vertices.extend_from_slice(&mesh.vertices);
            self.indices.extend_from_slice(&mesh.indices);
            self.ranges.insert(
                glyph_id,
                MeshRange {
                    vertex_start,
                    index_start,
                    index_count: i32::try_from(mesh.indices.len())?,
                    fill_index_count: i32::try_from(mesh.fill_index_count)?,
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
            "mesh vertices",
            self.vertices.len() * size_of::<MeshVertex>(),
        );
        self.ledger.set(
            ResourceKind::IndexBuffer,
            "mesh indices",
            self.indices.len() * size_of::<u32>(),
        );
        Ok(())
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
                .bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_buffer));
            for draw in &self.draws {
                for location in 4..8 {
                    self.gl.vertex_attrib_pointer_f32(
                        location,
                        4,
                        glow::FLOAT,
                        false,
                        size_of::<Instance>() as i32,
                        i32::try_from(
                            draw.instance_start * size_of::<Instance>()
                                + (location - 4) as usize * 16,
                        )
                        .unwrap(),
                    );
                }
                self.gl.draw_elements_instanced_base_vertex(
                    glow::TRIANGLES,
                    if draw.fringe_instance_count == 0 {
                        draw.range.fill_index_count
                    } else {
                        draw.range.index_count
                    },
                    glow::UNSIGNED_INT,
                    draw.range.index_start * size_of::<u32>() as i32,
                    draw.instance_count as i32,
                    draw.range.vertex_start,
                );
            }
        }
        timer.end();
        FrameMetrics {
            cpu_prepare: std::time::Duration::from_micros(self.prepare_micros as u64),
            cpu_submit: started.elapsed(),
            glyphs: self.rendered_glyphs,
            draw_calls: u32::try_from(self.draws.len()).unwrap(),
            triangles: self
                .draws
                .iter()
                .map(|draw| {
                    let indices = if draw.fringe_instance_count == 0 {
                        draw.range.fill_index_count
                    } else {
                        draw.range.index_count
                    };
                    indices as usize / 3 * draw.instance_count
                })
                .sum(),
            gpu_bytes: self.ledger.gpu_bytes(),
            gpu_elapsed: timer.latest(),
        }
    }

    pub fn gpu_bytes(&self) -> usize {
        self.ledger.gpu_bytes()
    }
}

impl Drop for MeshRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.vertex_buffer);
            self.gl.delete_buffer(self.index_buffer);
            self.gl.delete_buffer(self.instance_buffer);
        }
    }
}

impl Renderer for MeshRenderer {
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
    const VERTEX: &str = include_str!("../shaders/mesh.vert");
    const FRAGMENT: &str = include_str!("../shaders/mesh.frag");
    unsafe {
        gl_shader::create_program(
            gl,
            "tessellated mesh",
            &[
                gl_shader::ShaderSource::new(
                    glow::VERTEX_SHADER,
                    "vertex",
                    "approaches/mesh/shaders/mesh.vert",
                    VERTEX,
                ),
                gl_shader::ShaderSource::new(
                    glow::FRAGMENT_SHADER,
                    "fragment",
                    "approaches/mesh/shaders/mesh.frag",
                    FRAGMENT,
                ),
            ],
        )
    }
}

#[cfg(test)]
mod boundary_tests {
    use super::*;

    #[test]
    fn extracted_boundary_preserves_tessellated_area() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-fonts/RubikDirt-Regular.ttf");
        if !path.is_file() {
            return;
        }
        let font = FontData::load(path, 0).unwrap();
        let glyph_id = font.face().glyph_index('R').unwrap().0;
        let mesh = tessellate_glyph(&font, glyph_id).unwrap();
        let triangle_area: f64 = mesh.indices[..mesh.fill_index_count as usize]
            .chunks_exact(3)
            .map(|indices| {
                let a = mesh.vertices[indices[0] as usize].position;
                let b = mesh.vertices[indices[1] as usize].position;
                let c = mesh.vertices[indices[2] as usize].position;
                0.5 * f64::from(
                    ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs(),
                )
            })
            .sum();
        let boundary_area: f64 = tessellated_boundary_segments(&font, glyph_id)
            .unwrap()
            .into_iter()
            .map(|(a, b)| 0.5 * f64::from(a[0] * b[1] - a[1] * b[0]))
            .sum::<f64>()
            .abs();
        assert!(
            (triangle_area - boundary_area).abs() < triangle_area * 1.0e-4,
            "boundary {boundary_area} does not preserve triangle area {triangle_area}"
        );
    }
}
