//! Deliberately slow 8×8 supersampled evaluation of original TTF outlines.

use std::{
    collections::{HashMap, HashSet},
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use analytic_outline::OutlineStore;
use anyhow::{Result, bail};
use gl_timer::GpuTimer;
use glow::HasContext as _;
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

pub const SAMPLE_GRID: usize = 8;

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

pub struct ReferenceRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    segment_texture: glow::Texture,
    glyph_ids: HashSet<u16>,
    ranges: HashMap<u16, GlyphRange>,
    instances: Vec<Instance>,
    rendered_glyphs: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl ReferenceRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_with_sample_grid(gl, font, layout, SAMPLE_GRID)
    }

    /// Builds a reference renderer with a fixed square sampling grid.
    ///
    /// The UI uses 8×8. Higher values are intended for convergence and CPU/GPU
    /// agreement tests, not interactive rendering.
    pub fn new_with_sample_grid(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        sample_grid: usize,
    ) -> Result<Self> {
        if !(1..=32).contains(&sample_grid) {
            bail!("reference sample grid must be between 1 and 32");
        }
        let (program, vao, instance_buffer, segment_texture) = unsafe {
            let program = create_program(&gl, sample_grid)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let texture = gl.create_texture().map_err(anyhow::Error::msg)?;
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
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_S,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_T,
                glow::CLAMP_TO_EDGE as i32,
            );
            (program, vao, buffer, texture)
        };
        let mut renderer = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            segment_texture,
            glyph_ids: HashSet::new(),
            ranges: HashMap::new(),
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
            name: "8×8 outline reference",
            description: "Ground truth: 64 non-zero-winding tests per pixel on original curves",
            resolution_independent: true,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let previous_count = self.glyph_ids.len();
        self.glyph_ids
            .extend(layout.glyphs.iter().map(|glyph| glyph.glyph_id));
        if self.glyph_ids.len() != previous_count {
            self.rebuild_outline_data(font)?;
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
            "reference instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    fn rebuild_outline_data(&mut self, font: &FontData) -> Result<()> {
        let outlines = OutlineStore::build(font, self.glyph_ids.iter().copied());
        self.ranges.clear();
        for (&glyph_id, glyph) in &outlines.glyphs {
            self.ranges.insert(
                glyph_id,
                GlyphRange {
                    offset: glyph.segment_start,
                    count: glyph.segment_count,
                    bounds: [
                        glyph.bounds[0],
                        glyph.bounds[1],
                        glyph.bounds[0] + glyph.bounds[2],
                        glyph.bounds[1] + glyph.bounds[3],
                    ],
                },
            );
        }
        let texels = (outlines.segments.len() * 2).max(1);
        let width = texels.next_power_of_two().min(2048);
        let height = texels.div_ceil(width);
        let mut data = vec![0.0_f32; width * height * 4];
        let source: &[f32] = bytemuck::cast_slice(&outlines.segments);
        data[..source.len()].copy_from_slice(source);
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.segment_texture));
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
            "reference outline segments",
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
            self.gl.active_texture(glow::TEXTURE0);
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.segment_texture));
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_segments") {
                self.gl.uniform_1_i32(Some(&location), 0);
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
            self.gl.draw_arrays_instanced(
                glow::TRIANGLES,
                0,
                6,
                i32::try_from(self.instances.len()).unwrap_or(i32::MAX),
            );
        }
        timer.end();
        FrameMetrics {
            cpu_prepare: std::time::Duration::from_micros(self.prepare_micros as u64),
            cpu_submit: started.elapsed(),
            gpu_elapsed: timer.latest(),
            glyphs: self.rendered_glyphs,
            draw_calls: u32::from(!self.instances.is_empty()),
            triangles: self.instances.len() * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
        }
    }
}

impl Renderer for ReferenceRenderer {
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

impl Drop for ReferenceRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.segment_texture);
        }
    }
}

const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_bounds;layout(location=1) in vec4 i_range;
layout(location=2) in vec4 i_model0;layout(location=3) in vec4 i_model1;
layout(location=4) in vec4 i_model2;layout(location=5) in vec4 i_model3;
layout(location=6) in vec4 i_color;
uniform mat4 u_view;uniform mat4 u_projection;
out vec2 v_font_pos;flat out int v_offset;flat out int v_count;out vec4 v_color;
void main(){
    int id=gl_VertexID;vec2 c;
    if(id==0||id==3)c=vec2(0);else if(id==1)c=vec2(1,0);else if(id==2||id==4)c=vec2(1);else c=vec2(0,1);
    vec2 lo=i_bounds.xy-vec2(32),hi=i_bounds.zw+vec2(32);v_font_pos=mix(lo,hi,c);
    mat4 model=mat4(i_model0,i_model1,i_model2,i_model3);
    gl_Position=u_projection*u_view*model*vec4(v_font_pos,0,1);
    v_offset=int(i_range.x+0.5);v_count=int(i_range.y+0.5);v_color=i_color;
}"#;

const FRAGMENT: &str = r#"#version 330 core
uniform sampler2D u_segments;in vec2 v_font_pos;flat in int v_offset;flat in int v_count;in vec4 v_color;out vec4 color;
vec4 loadTexel(int n){int width=textureSize(u_segments,0).x;return texelFetch(u_segments,ivec2(n%width,n/width),0);}
vec2 quadratic(vec2 a,vec2 b,vec2 c,float t){return mix(mix(a,b,t),mix(b,c,t),t);}
int lineWinding(vec2 p,vec2 a,vec2 b){if((a.y>p.y)!=(b.y>p.y)){float x=mix(a.x,b.x,(p.y-a.y)/(b.y-a.y));if(x>p.x)return b.y>a.y?1:-1;}return 0;}
bool usesRoot(float t,float dy){const float e=1e-6;if(t>e&&t<1.0-e)return true;if(abs(t)<=e)return dy>0.0;if(abs(t-1.0)<=e)return dy<0.0;return false;}
int quadraticWinding(vec2 p,vec2 a,vec2 b,vec2 c){
    float qa=a.y-2.0*b.y+c.y,qb=2.0*(b.y-a.y),qc=a.y-p.y;int w=0;
    if(abs(qa)<1e-8){if(abs(qb)>1e-8){float t=-qc/qb;float dy=qb;if(usesRoot(t,dy)){vec2 q=quadratic(a,b,c,t);if(q.x>p.x)w+=dy>0.0?1:-1;}}}
    else{float disc=qb*qb-4.0*qa*qc;if(disc>=0.0){float root=sqrt(disc);float t0=(-qb-root)/(2.0*qa),t1=(-qb+root)/(2.0*qa);for(int k=0;k<2;k++){float t=k==0?t0:t1;float dy=2.0*qa*t+qb;if(usesRoot(t,dy)){vec2 q=quadratic(a,b,c,t);if(q.x>p.x&&abs(dy)>1e-7)w+=dy>0.0?1:-1;}}}}
    return w;
}
float insideGlyph(vec2 p){int winding=0;
    for(int j=0;j<v_count;j++){int n=(v_offset+j)*2;vec4 x=loadTexel(n);vec4 y=loadTexel(n+1);vec2 a=x.xy,b=x.zw,c=y.xy;
        vec2 lo=min(a,min(b,c)),hi=max(a,max(b,c));if(p.y<lo.y||p.y>hi.y)continue;
        winding+=y.z>0.5?quadraticWinding(p,a,b,c):lineWinding(p,a,c);
    }
    return float(winding!=0);
}
void main(){vec2 dx=dFdx(v_font_pos),dy=dFdy(v_font_pos);float coverage=0.0;
    for(int sy=0;sy<__SAMPLE_GRID__;sy++)for(int sx=0;sx<__SAMPLE_GRID__;sx++){
        vec2 offset=(vec2(sx,sy)+vec2(0.5))/float(__SAMPLE_GRID__)-vec2(0.5);
        coverage+=insideGlyph(v_font_pos+dx*offset.x+dy*offset.y);
    }
    float alpha=coverage/float(__SAMPLE_COUNT__)*v_color.a;color=vec4(v_color.rgb*alpha,alpha);
}"#;

unsafe fn create_program(gl: &glow::Context, sample_grid: usize) -> Result<glow::Program> {
    unsafe {
        let program = gl.create_program().map_err(anyhow::Error::msg)?;
        let fragment = FRAGMENT
            .replace("__SAMPLE_GRID__", &sample_grid.to_string())
            .replace("__SAMPLE_COUNT__", &(sample_grid * sample_grid).to_string());
        for (kind, source) in [
            (glow::VERTEX_SHADER, VERTEX),
            (glow::FRAGMENT_SHADER, fragment.as_str()),
        ] {
            let shader = gl.create_shader(kind).map_err(anyhow::Error::msg)?;
            gl.shader_source(shader, source);
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                let log = gl.get_shader_info_log(shader);
                gl.delete_shader(shader);
                gl.delete_program(program);
                bail!("reference shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("reference shader link failed: {log}");
        }
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_uses_sixty_four_subpixel_samples() {
        assert_eq!(SAMPLE_GRID * SAMPLE_GRID, 64);
        assert!(FRAGMENT.contains("__SAMPLE_COUNT__"));
    }
}
