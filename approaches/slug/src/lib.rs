//! Clean-room Slug-inspired direct quadratic renderer.
//!
//! This is not the proprietary Slug algorithm. It provides the comparison's
//! direct-curve reference: a tight quad per glyph, shared TTF outline segments
//! in a floating-point texture, exact non-zero winding, and analytic quadratic
//! closest-point antialiasing in the fragment shader.

use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use analytic_outline::OutlineStore;
use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use gl_timer::GpuTimer;
use glow::{HasContext as _, PixelUnpackData};
use text_render_core::{
    FontData, FrameMetrics, Layout, RendererInfo, ResourceKind, ResourceLedger,
};

const SEGMENT_TEXTURE_WIDTH: usize = 1024;
const AA_PAD_PX: f32 = 2.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    screen_rect: [f32; 4],
    local_rect: [f32; 4],
    segment_info: [f32; 4],
}

pub struct SlugRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    buffer: glow::Buffer,
    texture: glow::Texture,
    store: OutlineStore,
    instances: Vec<Instance>,
    ledger: ResourceLedger,
    texture_height: usize,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl SlugRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let store = OutlineStore::build(font, layout.glyphs.iter().map(|glyph| glyph.glyph_id));
        let (program, vao, buffer, texture) = unsafe {
            let program = create_program(&gl)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let texture = gl.create_texture().map_err(anyhow::Error::msg)?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer));
            for location in 0..3 {
                gl.enable_vertex_attrib_array(location);
                gl.vertex_attrib_pointer_f32(
                    location,
                    4,
                    glow::FLOAT,
                    false,
                    48,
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
            (program, vao, buffer, texture)
        };
        let timer = Mutex::new(GpuTimer::new(gl.clone()));
        let mut renderer = Self {
            gl,
            program,
            vao,
            buffer,
            texture,
            store,
            instances: Vec::new(),
            ledger: ResourceLedger::default(),
            texture_height: 0,
            prepare_micros: 0,
            timer,
        };
        renderer.upload_segments();
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Slug-style direct curves",
            description: "Slug-inspired per-fragment analytic TTF quadratics",
            resolution_independent: true,
        }
    }

    fn upload_segments(&mut self) {
        let texel_count = (self.store.segments.len() * 2).max(1);
        let width = texel_count.next_power_of_two().min(SEGMENT_TEXTURE_WIDTH);
        self.texture_height = texel_count.div_ceil(width);
        let mut texels = vec![0.0f32; width * self.texture_height * 4];
        let source: &[f32] = bytemuck::cast_slice(&self.store.segments);
        texels[..source.len()].copy_from_slice(source);
        unsafe {
            self.gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
            self.gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            self.gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA32F as i32,
                width as i32,
                self.texture_height as i32,
                0,
                glow::RGBA,
                glow::FLOAT,
                PixelUnpackData::Slice(Some(bytemuck::cast_slice(&texels))),
            );
        }
        self.ledger.set(
            ResourceKind::Texture,
            "direct-curve segments",
            texels.len() * size_of::<f32>(),
        );
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        if layout
            .glyphs
            .iter()
            .any(|glyph| !self.store.glyphs.contains_key(&glyph.glyph_id))
        {
            self.store =
                OutlineStore::build(font, layout.glyphs.iter().map(|glyph| glyph.glyph_id));
            self.upload_segments();
        }
        let units_per_em = f32::from(font.summary().units_per_em);
        self.instances.clear();
        for glyph in &layout.glyphs {
            let Some(outline) = self.store.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            if outline.segment_count == 0 {
                continue;
            }
            let scale = glyph.px / units_per_em;
            let local_pad = AA_PAD_PX / scale.max(1.0e-6);
            let local_rect = [
                outline.bounds[0] - local_pad,
                outline.bounds[1] - local_pad,
                outline.bounds[2] + local_pad * 2.0,
                outline.bounds[3] + local_pad * 2.0,
            ];
            self.instances.push(Instance {
                screen_rect: [
                    glyph.x + local_rect[0] * scale,
                    glyph.baseline_y - (local_rect[1] + local_rect[3]) * scale,
                    local_rect[2] * scale,
                    local_rect[3] * scale,
                ],
                local_rect,
                segment_info: [
                    outline.segment_start as f32,
                    outline.segment_count as f32,
                    scale,
                    0.0,
                ],
            });
        }
        unsafe {
            self.gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.buffer));
            self.gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&self.instances),
                glow::DYNAMIC_DRAW,
            );
        }
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "direct-curve instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        let started = Instant::now();
        let mut timer = self.timer.lock().expect("GPU timer lock poisoned");
        timer.begin();
        unsafe {
            self.gl.use_program(Some(self.program));
            self.gl.bind_vertex_array(Some(self.vao));
            self.gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_viewport") {
                self.gl
                    .uniform_2_f32(Some(&location), viewport_points[0], viewport_points[1]);
            }
            self.gl.enable(glow::BLEND);
            self.gl
                .blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
            self.gl
                .draw_arrays_instanced(glow::TRIANGLES, 0, 6, self.instances.len() as i32);
        }
        timer.end();
        FrameMetrics {
            cpu_prepare: std::time::Duration::from_micros(self.prepare_micros as u64),
            cpu_submit: started.elapsed(),
            glyphs: self.instances.len(),
            draw_calls: 1,
            triangles: self.instances.len() * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
            gpu_elapsed: timer.latest(),
            ..FrameMetrics::default()
        }
    }

    pub fn cubic_segment_count(&self) -> usize {
        self.store.cubic_segments
    }
}

impl Drop for SlugRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.buffer);
            self.gl.delete_texture(self.texture);
        }
    }
}

unsafe fn create_program(gl: &glow::Context) -> Result<glow::Program> {
    let program = unsafe { gl.create_program().map_err(anyhow::Error::msg)? };
    for (kind, source) in [
        (glow::VERTEX_SHADER, VERTEX),
        (glow::FRAGMENT_SHADER, FRAGMENT),
    ] {
        let shader = unsafe { gl.create_shader(kind).map_err(anyhow::Error::msg)? };
        unsafe {
            gl.shader_source(shader, source);
            gl.compile_shader(shader);
        }
        if !unsafe { gl.get_shader_compile_status(shader) } {
            let log = unsafe { gl.get_shader_info_log(shader) };
            unsafe {
                gl.delete_shader(shader);
                gl.delete_program(program);
            }
            bail!("direct-curve shader compilation failed: {log}");
        }
        unsafe {
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
    }
    unsafe { gl.link_program(program) };
    if !unsafe { gl.get_program_link_status(program) } {
        let log = unsafe { gl.get_program_info_log(program) };
        unsafe { gl.delete_program(program) };
        bail!("direct-curve shader link failed: {log}");
    }
    Ok(program)
}

const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_screen;
layout(location=1) in vec4 i_local;
layout(location=2) in vec4 i_segments;
uniform vec2 u_viewport;
flat out int v_start; flat out int v_count; flat out float v_scale;
out vec2 v_point;
const vec2 C[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
void main(){vec2 c=C[gl_VertexID];vec2 p=i_screen.xy+c*i_screen.zw;
gl_Position=vec4(p.x/u_viewport.x*2.0-1.0,1.0-p.y/u_viewport.y*2.0,0,1);
v_point=vec2(i_local.x+c.x*i_local.z,i_local.y+(1.0-c.y)*i_local.w);
v_start=int(i_segments.x+0.5);v_count=int(i_segments.y+0.5);v_scale=i_segments.z;}
"#;

const FRAGMENT: &str = r#"#version 330 core
uniform sampler2D u_segments;
flat in int v_start; flat in int v_count; flat in float v_scale;
in vec2 v_point; out vec4 color;
const float PI=3.141592653589793;
vec4 fetchTexel(int i){ivec2 s=textureSize(u_segments,0);return texelFetch(u_segments,ivec2(i%s.x,i/s.x),0);}
float cbrtSigned(float x){return sign(x)*pow(abs(x),1.0/3.0);}
int quadraticRoots(float a,float b,float c,out vec2 roots){
 if(abs(a)<1e-8){if(abs(b)<1e-8)return 0;roots=vec2(-c/b);return 1;}
 float d=b*b-4.0*a*c;if(d<0.0)return 0;float sd=sqrt(max(d,0.0));
 float q=-0.5*(b+sign(b==0.0?1.0:b)*sd);roots=vec2(q/a,c/q);return d<1e-8?1:2;}
int cubicRoots(float a,float b,float c,float d,out vec3 roots){
 if(abs(a)<1e-8){vec2 qr;int n=quadraticRoots(b,c,d,qr);roots=vec3(qr,0);return n;}
 b/=a;c/=a;d/=a;float p=c-b*b/3.0;float q=2.0*b*b*b/27.0-b*c/3.0+d;
 float disc=q*q/4.0+p*p*p/27.0;
 if(disc>=0.0){float s=sqrt(disc);roots.x=cbrtSigned(-q/2.0+s)+cbrtSigned(-q/2.0-s)-b/3.0;return 1;}
 float radius=2.0*sqrt(-p/3.0);float angle=acos(clamp((3.0*q/(2.0*p))*sqrt(-3.0/p),-1.0,1.0))/3.0;
 roots=vec3(radius*cos(angle),radius*cos(angle-2.0*PI/3.0),radius*cos(angle-4.0*PI/3.0))-vec3(b/3.0);return 3;}
float lineDistance(vec2 p,vec2 a,vec2 b){vec2 ab=b-a;float t=clamp(dot(p-a,ab)/max(dot(ab,ab),1e-12),0.0,1.0);return length(p-(a+t*ab));}
float quadDistance(vec2 p,vec2 p0,vec2 p1,vec2 p2){
 vec2 a=p0-2.0*p1+p2;vec2 b=2.0*(p1-p0);vec2 c=p0-p;
 vec3 roots;int n=cubicRoots(2.0*dot(a,a),3.0*dot(a,b),dot(b,b)+2.0*dot(a,c),dot(b,c),roots);
 float best=min(length(p-p0),length(p-p2));for(int j=0;j<3;j++){if(j>=n)break;float t=roots[j];if(t>0.0&&t<1.0){vec2 q=(a*t+b)*t+p0;best=min(best,length(p-q));}}return best;}
void crossing(float t,vec2 p0,vec2 p1,vec2 p2,inout int winding){
 if(t<0.0||t>=1.0)return;vec2 q=mix(mix(p0,p1,t),mix(p1,p2,t),t);float dy=2.0*((p0.y-2.0*p1.y+p2.y)*t+(p1.y-p0.y));
 if(q.x>v_point.x&&abs(dy)>1e-7)winding+=dy>0.0?1:-1;}
void main(){int winding=0;float distanceToEdge=1e30;
 for(int i=0;i<v_count;i++){int index=(v_start+i)*2;vec4 a=fetchTexel(index);vec4 b=fetchTexel(index+1);vec2 p0=a.xy,p1=a.zw,p2=b.xy;
  if(b.z<0.5){float dy=p2.y-p0.y;if(abs(dy)>1e-8){float t=(v_point.y-p0.y)/dy;if(t>=0.0&&t<1.0&&mix(p0.x,p2.x,t)>v_point.x)winding+=dy>0.0?1:-1;}distanceToEdge=min(distanceToEdge,lineDistance(v_point,p0,p2));}
  else{float qa=p0.y-2.0*p1.y+p2.y;float qb=2.0*(p1.y-p0.y);float qc=p0.y-v_point.y;vec2 roots;int n=quadraticRoots(qa,qb,qc,roots);crossing(roots.x,p0,p1,p2,winding);if(n>1)crossing(roots.y,p0,p1,p2,winding);distanceToEdge=min(distanceToEdge,quadDistance(v_point,p0,p1,p2));}}
 float signedPixels=(winding!=0?1.0:-1.0)*distanceToEdge*v_scale;float coverage=clamp(signedPixels+0.5,0.0,1.0);color=vec4(vec3(0.92),coverage);}
"#;
