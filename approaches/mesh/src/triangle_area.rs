use std::{
    collections::HashMap,
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::Result;
use gl_timer::GpuTimer;
use glow::{HasContext as _, PixelUnpackData};
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, affine_model_rows, layout_scene, orthographic_camera,
};

use super::tessellate_glyph;

const TEXTURE_WIDTH: usize = 1024;

#[derive(Clone, Copy)]
struct Triangle {
    points: [[f32; 2]; 3],
}

#[derive(Clone, Copy)]
struct Node {
    bounds: [f32; 4],
    area: f32,
    escape: usize,
    triangle: Option<Triangle>,
}

fn triangle_bounds(triangle: Triangle) -> [f32; 4] {
    let [a, b, c] = triangle.points;
    [
        a[0].min(b[0]).min(c[0]),
        a[1].min(b[1]).min(c[1]),
        a[0].max(b[0]).max(c[0]),
        a[1].max(b[1]).max(c[1]),
    ]
}

fn triangle_area(triangle: Triangle) -> f32 {
    let [a, b, c] = triangle.points;
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
}

fn emit_nodes(nodes: &mut Vec<Node>, triangles: &[Triangle], indices: &mut [usize]) {
    let root = nodes.len();
    let mut bounds = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut area = 0.0;
    for &index in indices.iter() {
        let triangle = triangles[index];
        let triangle_bounds = triangle_bounds(triangle);
        bounds[0] = bounds[0].min(triangle_bounds[0]);
        bounds[1] = bounds[1].min(triangle_bounds[1]);
        bounds[2] = bounds[2].max(triangle_bounds[2]);
        bounds[3] = bounds[3].max(triangle_bounds[3]);
        area += triangle_area(triangle);
    }
    nodes.push(Node {
        bounds,
        area,
        escape: 0,
        triangle: None,
    });
    if indices.len() == 1 {
        nodes[root].triangle = Some(triangles[indices[0]]);
        nodes[root].escape = root + 1;
        return;
    }
    let axis = usize::from(bounds[3] - bounds[1] > bounds[2] - bounds[0]);
    indices.sort_unstable_by(|&left, &right| {
        let left = triangles[left].points;
        let right = triangles[right].points;
        let left_center = (left[0][axis] + left[1][axis] + left[2][axis]) / 3.0;
        let right_center = (right[0][axis] + right[1][axis] + right[2][axis]) / 3.0;
        left_center.total_cmp(&right_center)
    });
    let middle = indices.len() / 2;
    let (left, right) = indices.split_at_mut(middle);
    emit_nodes(nodes, triangles, left);
    emit_nodes(nodes, triangles, right);
    nodes[root].escape = nodes.len();
}

fn build_nodes(triangles: &[Triangle]) -> Vec<Node> {
    if triangles.is_empty() {
        return Vec::new();
    }
    let mut indices: Vec<_> = (0..triangles.len()).collect();
    let mut nodes = Vec::with_capacity(triangles.len() * 2 - 1);
    emit_nodes(&mut nodes, triangles, &mut indices);
    nodes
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

pub struct TriangleAreaRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    triangle_texture: glow::Texture,
    glyph_triangles: HashMap<u16, Vec<Triangle>>,
    ranges: HashMap<u16, GlyphRange>,
    nodes: Vec<Node>,
    instances: Vec<Instance>,
    rendered_glyphs: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl TriangleAreaRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let (program, vao, instance_buffer, triangle_texture) = unsafe {
            let program = create_program(&gl)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let instance_buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let triangle_texture = gl.create_texture().map_err(anyhow::Error::msg)?;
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
            gl.bind_texture(glow::TEXTURE_2D, Some(triangle_texture));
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
            (program, vao, instance_buffer, triangle_texture)
        };
        let mut renderer = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            triangle_texture,
            glyph_triangles: HashMap::new(),
            ranges: HashMap::new(),
            nodes: Vec::new(),
            instances: Vec::new(),
            rendered_glyphs: 0,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Triangle area integration",
            description: "Stackless area BVH analytically integrates cached fill triangles",
            resolution_independent: true,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let mut changed = false;
        for glyph in &layout.glyphs {
            if let std::collections::hash_map::Entry::Vacant(entry) =
                self.glyph_triangles.entry(glyph.glyph_id)
            {
                let mesh = tessellate_glyph(font, glyph.glyph_id)?;
                let mut triangles = Vec::with_capacity(mesh.fill_index_count as usize / 3);
                for indices in mesh.indices[..mesh.fill_index_count as usize].chunks_exact(3) {
                    triangles.push(Triangle {
                        points: [
                            mesh.vertices[indices[0] as usize].position,
                            mesh.vertices[indices[1] as usize].position,
                            mesh.vertices[indices[2] as usize].position,
                        ],
                    });
                }
                entry.insert(triangles);
                changed = true;
            }
        }
        if changed {
            self.rebuild(font)?;
        }
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    fn rebuild(&mut self, font: &FontData) -> Result<()> {
        self.nodes.clear();
        self.ranges.clear();
        let mut glyph_ids: Vec<_> = self.glyph_triangles.keys().copied().collect();
        glyph_ids.sort_unstable();
        for glyph_id in glyph_ids {
            let glyph_triangles = &self.glyph_triangles[&glyph_id];
            let bounds = font
                .face()
                .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
                .map(|bounds| {
                    [
                        f32::from(bounds.x_min),
                        f32::from(bounds.y_min),
                        f32::from(bounds.x_max),
                        f32::from(bounds.y_max),
                    ]
                })
                .unwrap_or([0.0; 4]);
            let mut glyph_nodes = build_nodes(glyph_triangles);
            let start = self.nodes.len();
            for node in &mut glyph_nodes {
                node.escape += start;
            }
            self.nodes.extend(glyph_nodes);
            self.ranges.insert(
                glyph_id,
                GlyphRange {
                    offset: start,
                    count: self.nodes.len() - start,
                    bounds,
                },
            );
        }

        let mut texels = Vec::<[f32; 4]>::with_capacity(self.nodes.len() * 3);
        for node in &self.nodes {
            texels.push(node.bounds);
            let points = node.triangle.map(|triangle| triangle.points);
            texels.push(points.map_or([0.0; 4], |points| {
                [points[0][0], points[0][1], points[1][0], points[1][1]]
            }));
            texels.push([
                points.map_or(0.0, |points| points[2][0]),
                points.map_or(0.0, |points| points[2][1]),
                node.area,
                if node.triangle.is_some() {
                    -(node.escape as f32 + 1.0)
                } else {
                    node.escape as f32 + 1.0
                },
            ]);
        }
        let texel_count = texels.len().max(1);
        let height = texel_count.div_ceil(TEXTURE_WIDTH);
        texels.resize(height * TEXTURE_WIDTH, [0.0; 4]);
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.triangle_texture));
            self.gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA32F as i32,
                TEXTURE_WIDTH as i32,
                height as i32,
                0,
                glow::RGBA,
                glow::FLOAT,
                PixelUnpackData::Slice(Some(bytemuck::cast_slice(&texels))),
            );
        }
        self.ledger.set(
            ResourceKind::Texture,
            "triangle area BVH",
            texels.len() * size_of::<[f32; 4]>(),
        );
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        for glyph in &scene.glyphs {
            let Some(range) = self.ranges.get(&glyph.glyph_id) else {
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
            "triangle area instances",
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
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.triangle_texture));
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
            glyphs: self.rendered_glyphs,
            draw_calls: 1,
            triangles: self.rendered_glyphs * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
            gpu_elapsed: timer.latest(),
        }
    }

    pub fn gpu_bytes(&self) -> usize {
        self.ledger.gpu_bytes()
    }
}

impl Renderer for TriangleAreaRenderer {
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

impl Drop for TriangleAreaRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.triangle_texture);
        }
    }
}

unsafe fn create_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        gl_shader::create_program(
            gl,
            "triangle area integration",
            &[
                gl_shader::ShaderSource::new(
                    glow::VERTEX_SHADER,
                    "vertex",
                    "approaches/mesh/shaders/triangle-area.vert",
                    include_str!("../shaders/triangle-area.vert"),
                ),
                gl_shader::ShaderSource::new(
                    glow::FRAGMENT_SHADER,
                    "fragment",
                    "approaches/mesh/shaders/triangle-area.frag",
                    include_str!("../shaders/triangle-area.frag"),
                ),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangle_bvh_preserves_area_and_escape() {
        let triangles = [
            Triangle {
                points: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            },
            Triangle {
                points: [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            },
        ];
        let nodes = build_nodes(&triangles);
        assert_eq!(nodes.len(), 3);
        assert_eq!(nodes[0].escape, nodes.len());
        assert!((nodes[0].area - 1.0).abs() < 1.0e-6);
        assert!(nodes[0].triangle.is_none());
        assert!(nodes[1..].iter().all(|node| node.triangle.is_some()));
    }
}
