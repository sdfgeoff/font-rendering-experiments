//! Rank-eight separable coverage factors with prefix-integral pixel queries.

use std::{
    collections::{HashMap, HashSet},
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use analytic_outline::{GlyphArea, OutlineStore};
use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use gl_timer::GpuTimer;
use glow::{HasContext as _, PixelUnpackData};
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

const GRID: usize = 64;
const PREFIX: usize = GRID + 1;
const RANKS: usize = 8;
const ITERATIONS: usize = 18;

#[derive(Clone, Copy)]
struct GlyphFactors {
    bounds: [f32; 4],
    layer: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    bounds: [f32; 4],
    metadata: [f32; 4],
    model: [f32; 16],
    color: [f32; 4],
}

type Factors = [[[f32; PREFIX]; 2]; RANKS];

pub struct LowRankIntegralRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    low_texture: glow::Texture,
    high_texture: glow::Texture,
    glyphs: HashMap<u16, GlyphFactors>,
    built_glyphs: HashSet<u16>,
    factors: Vec<Factors>,
    instances: Vec<Instance>,
    texture_bytes: usize,
    half_float: bool,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl LowRankIntegralRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_with_storage(gl, font, layout, false)
    }

    fn new_with_storage(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        half_float: bool,
    ) -> Result<Self> {
        let (program, vao, instance_buffer, low_texture, high_texture) = unsafe {
            let program = create_program(&gl)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let instance_buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let low_texture = gl.create_texture().map_err(anyhow::Error::msg)?;
            let high_texture = gl.create_texture().map_err(anyhow::Error::msg)?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(instance_buffer));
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
            for texture in [low_texture, high_texture] {
                gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(texture));
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D_ARRAY,
                    glow::TEXTURE_MIN_FILTER,
                    glow::LINEAR as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D_ARRAY,
                    glow::TEXTURE_MAG_FILTER,
                    glow::LINEAR as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D_ARRAY,
                    glow::TEXTURE_WRAP_S,
                    glow::CLAMP_TO_EDGE as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D_ARRAY,
                    glow::TEXTURE_WRAP_T,
                    glow::CLAMP_TO_EDGE as i32,
                );
            }
            (program, vao, instance_buffer, low_texture, high_texture)
        };
        let mut renderer = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            low_texture,
            high_texture,
            glyphs: HashMap::new(),
            built_glyphs: HashSet::new(),
            factors: Vec::new(),
            instances: Vec::new(),
            texture_bytes: 0,
            half_float,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Low-rank integral",
            description: "Rank-eight separable prefix factors for coverage integration",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let mut missing: Vec<_> = layout
            .glyphs
            .iter()
            .map(|glyph| glyph.glyph_id)
            .filter(|id| !self.built_glyphs.contains(id))
            .collect();
        missing.sort_unstable();
        missing.dedup();
        if !missing.is_empty() {
            let outlines = OutlineStore::build(font, missing.iter().copied());
            let padding = f64::from(font.summary().units_per_em) * 0.02;
            for glyph_id in missing {
                self.built_glyphs.insert(glyph_id);
                let Some(outline) = outlines.glyphs.get(&glyph_id) else {
                    continue;
                };
                let rect = [
                    f64::from(outline.bounds[0]) - padding,
                    f64::from(outline.bounds[1]) - padding,
                    f64::from(outline.bounds[0] + outline.bounds[2]) + padding,
                    f64::from(outline.bounds[1] + outline.bounds[3]) + padding,
                ];
                let area = GlyphArea::from_store(&outlines, glyph_id);
                let layer = self.factors.len();
                self.factors.push(build_factors(&area, rect));
                self.glyphs.insert(
                    glyph_id,
                    GlyphFactors {
                        bounds: [
                            rect[0] as f32,
                            rect[1] as f32,
                            (rect[2] - rect[0]) as f32,
                            (rect[3] - rect[1]) as f32,
                        ],
                        layer,
                    },
                );
            }
            self.upload();
        }
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    fn upload(&mut self) {
        let layers = self.factors.len().max(1);
        let mut low = vec![0.0_f32; PREFIX * 2 * layers * 4];
        let mut high = vec![0.0_f32; PREFIX * 2 * layers * 4];
        for (layer, factors) in self.factors.iter().enumerate() {
            for (axis, positions) in factors[0].iter().enumerate() {
                for (position, _) in positions.iter().enumerate() {
                    let base = ((layer * 2 + axis) * PREFIX + position) * 4;
                    for rank in 0..4 {
                        low[base + rank] = factors[rank][axis][position];
                        high[base + rank] = factors[rank + 4][axis][position];
                    }
                }
            }
        }
        unsafe {
            self.gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            for (texture, values) in [(self.low_texture, &low), (self.high_texture, &high)] {
                self.gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(texture));
                self.gl.tex_image_3d(
                    glow::TEXTURE_2D_ARRAY,
                    0,
                    if self.half_float {
                        glow::RGBA16F as i32
                    } else {
                        glow::RGBA32F as i32
                    },
                    PREFIX as i32,
                    2,
                    layers as i32,
                    0,
                    glow::RGBA,
                    glow::FLOAT,
                    PixelUnpackData::Slice(Some(bytemuck::cast_slice(values))),
                );
            }
        }
        self.texture_bytes =
            (low.len() + high.len()) * if self.half_float { 2 } else { size_of::<f32>() };
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        for glyph in &scene.glyphs {
            let Some(factors) = self.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            self.instances.push(Instance {
                bounds: factors.bounds,
                metadata: [factors.layer as f32, 0.0, 0.0, 0.0],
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
            ResourceKind::Texture,
            "low-rank integral factors",
            self.texture_bytes,
        );
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "low-rank instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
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
                (glow::TEXTURE0, self.low_texture, "u_low"),
                (glow::TEXTURE1, self.high_texture, "u_high"),
            ] {
                self.gl.active_texture(unit);
                self.gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(texture));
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
            self.gl.active_texture(glow::TEXTURE0);
        }
        timer.end();
        FrameMetrics {
            cpu_prepare: std::time::Duration::from_micros(self.prepare_micros as u64),
            cpu_submit: started.elapsed(),
            gpu_elapsed: timer.latest(),
            glyphs: self.instances.len(),
            draw_calls: u32::from(!self.instances.is_empty()),
            triangles: self.instances.len() * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
        }
    }
}

/// Stores the same rank-eight prefix factors in half-float textures.
pub struct HalfLowRankIntegralRenderer(LowRankIntegralRenderer);

impl HalfLowRankIntegralRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(LowRankIntegralRenderer::new_with_storage(
            gl, font, layout, true,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Half low-rank integral",
            description: "Half-float rank-eight separable prefix coverage factors",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.0.prepare(font, layout)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.0.update_scene(scene);
    }

    pub fn render(&self, viewport: [f32; 2]) -> FrameMetrics {
        self.0.render(viewport)
    }

    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.0.render_frame(frame)
    }
}

impl Renderer for HalfLowRankIntegralRenderer {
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

impl Renderer for LowRankIntegralRenderer {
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

impl Drop for LowRankIntegralRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.low_texture);
            self.gl.delete_texture(self.high_texture);
        }
    }
}

fn normalize(vector: &mut [f64]) -> f64 {
    let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm > 1.0e-14 {
        for value in vector {
            *value /= norm;
        }
    }
    norm
}

fn build_factors(area: &GlyphArea, rect: [f64; 4]) -> Factors {
    let width = rect[2] - rect[0];
    let height = rect[3] - rect[1];
    let cell_area = width * height / (GRID * GRID) as f64;
    let mut residual = vec![0.0_f64; GRID * GRID];
    for y in 0..GRID {
        for x in 0..GRID {
            let bounds = [
                rect[0] + width * x as f64 / GRID as f64,
                rect[1] + height * y as f64 / GRID as f64,
                rect[0] + width * (x + 1) as f64 / GRID as f64,
                rect[1] + height * (y + 1) as f64 / GRID as f64,
            ];
            residual[y * GRID + x] = area.covered_area(bounds) / cell_area;
        }
    }
    let mut result = [[[0.0_f32; PREFIX]; 2]; RANKS];
    for (rank, rank_result) in result.iter_mut().enumerate() {
        let mut right: Vec<f64> = (0..GRID)
            .map(|x| ((x + 1 + rank * 7) as f64 * 1.618_033_988_75).sin())
            .collect();
        normalize(&mut right);
        let mut left = vec![0.0; GRID];
        for _ in 0..ITERATIONS {
            for y in 0..GRID {
                left[y] = (0..GRID).map(|x| residual[y * GRID + x] * right[x]).sum();
            }
            if normalize(&mut left) <= 1.0e-12 {
                break;
            }
            for x in 0..GRID {
                right[x] = (0..GRID).map(|y| residual[y * GRID + x] * left[y]).sum();
            }
            if normalize(&mut right) <= 1.0e-12 {
                break;
            }
        }
        let mut sigma = 0.0;
        for y in 0..GRID {
            for x in 0..GRID {
                sigma += left[y] * residual[y * GRID + x] * right[x];
            }
        }
        if sigma < 0.0 {
            sigma = -sigma;
            for value in &mut right {
                *value = -*value;
            }
        }
        let scale = sigma.sqrt();
        for position in 0..GRID {
            rank_result[0][position + 1] =
                rank_result[0][position] + (scale * right[position] / GRID as f64) as f32;
            rank_result[1][position + 1] =
                rank_result[1][position] + (scale * left[position] / GRID as f64) as f32;
        }
        for y in 0..GRID {
            for x in 0..GRID {
                residual[y * GRID + x] -= sigma * left[y] * right[x];
            }
        }
    }
    result
}

const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_bounds;layout(location=1) in vec4 i_metadata;
layout(location=2) in vec4 i_model0;layout(location=3) in vec4 i_model1;
layout(location=4) in vec4 i_model2;layout(location=5) in vec4 i_model3;
layout(location=6) in vec4 i_color;uniform mat4 u_view;uniform mat4 u_projection;
out vec2 v_uv;out vec4 v_color;flat out int v_layer;
const vec2 C[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
void main(){vec2 c=C[gl_VertexID];vec2 p=i_bounds.xy+c*i_bounds.zw;
mat4 m=mat4(i_model0,i_model1,i_model2,i_model3);gl_Position=u_projection*u_view*m*vec4(p,0,1);
v_uv=c;v_color=i_color;v_layer=int(i_metadata.x+0.5);}"#;

const FRAGMENT: &str = r#"#version 330 core
uniform sampler2DArray u_low;uniform sampler2DArray u_high;
in vec2 v_uv;in vec4 v_color;flat in int v_layer;out vec4 color;
vec4 prefix(sampler2DArray source,float coordinate,float axis){
    float s=(clamp(coordinate,0.0,1.0)*64.0+0.5)/65.0;
    return texture(source,vec3(s,axis,v_layer));
}
void main(){
    vec2 extent=abs(dFdx(v_uv))+abs(dFdy(v_uv));
    vec2 lo=v_uv-0.5*extent,hi=v_uv+0.5*extent;
    vec4 lx=prefix(u_low,hi.x,0.25)-prefix(u_low,lo.x,0.25);
    vec4 ly=prefix(u_low,hi.y,0.75)-prefix(u_low,lo.y,0.75);
    vec4 hx=prefix(u_high,hi.x,0.25)-prefix(u_high,lo.x,0.25);
    vec4 hy=prefix(u_high,hi.y,0.75)-prefix(u_high,lo.y,0.75);
    float alpha=clamp((dot(lx,ly)+dot(hx,hy))/max(extent.x*extent.y,1e-12),0.0,1.0)*v_color.a;
    color=vec4(v_color.rgb*alpha,alpha);
}"#;

unsafe fn create_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        let program = gl.create_program().map_err(anyhow::Error::msg)?;
        for (kind, source) in [
            (glow::VERTEX_SHADER, VERTEX),
            (glow::FRAGMENT_SHADER, FRAGMENT),
        ] {
            let shader = gl.create_shader(kind).map_err(anyhow::Error::msg)?;
            gl.shader_source(shader, source);
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                let log = gl.get_shader_info_log(shader);
                gl.delete_shader(shader);
                gl.delete_program(program);
                bail!("low-rank integral shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("low-rank integral shader link failed: {log}");
        }
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use analytic_outline::Segment;

    #[test]
    fn rank_eight_reconstructs_a_separable_rectangle() {
        let area = GlyphArea::from_segments(&[
            Segment::line([0.25, 0.25], [0.75, 0.25]),
            Segment::line([0.75, 0.25], [0.75, 0.75]),
            Segment::line([0.75, 0.75], [0.25, 0.75]),
            Segment::line([0.25, 0.75], [0.25, 0.25]),
        ]);
        let factors = build_factors(&area, [0.0, 0.0, 1.0, 1.0]);
        let integral: f32 = (0..RANKS)
            .map(|rank| factors[rank][0][PREFIX - 1] * factors[rank][1][PREFIX - 1])
            .sum();
        assert!((integral - 0.25).abs() < 1.0e-4, "{integral}");
    }
}
