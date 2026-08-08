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
    ResourceLedger, layout_scene, orthographic_camera,
};

use super::tessellate_glyph;

const TEXTURE_WIDTH: usize = 1024;

#[derive(Clone, Copy)]
struct Triangle {
    points: [[f32; 2]; 3],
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
    model: [f32; 16],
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
    triangles: Vec<Triangle>,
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
            for location in 0..7 {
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
            triangles: Vec::new(),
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
            description: "Analytically clips cached fill triangles against each pixel footprint",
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
        self.triangles.clear();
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
            self.ranges.insert(
                glyph_id,
                GlyphRange {
                    offset: self.triangles.len(),
                    count: glyph_triangles.len(),
                    bounds,
                },
            );
            self.triangles.extend_from_slice(glyph_triangles);
        }

        let mut texels = Vec::<[f32; 4]>::with_capacity(self.triangles.len() * 2);
        for triangle in &self.triangles {
            texels.push([
                triangle.points[0][0],
                triangle.points[0][1],
                triangle.points[1][0],
                triangle.points[1][1],
            ]);
            texels.push([triangle.points[2][0], triangle.points[2][1], 0.0, 0.0]);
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
            "triangle area data",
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
                model: glyph.model,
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
