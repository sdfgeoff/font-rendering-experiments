use std::{
    collections::HashMap,
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::{Result, bail};
use gl_timer::GpuTimer;
use glow::HasContext as _;
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

use crate::{Segment, collect_segments};

#[derive(Clone, Copy)]
struct Node {
    bounds: [f32; 4],
    escape: usize,
    segment: Option<Segment>,
}

#[derive(Clone, Copy)]
struct GlyphRange {
    start: usize,
    end: usize,
    bounds: [i16; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    bounds: [f32; 4],
    range: [f32; 4],
    model: [f32; 16],
    color: [f32; 4],
}

fn segment_bounds(segment: Segment) -> [f32; 4] {
    [
        segment.p0[0].min(segment.p1[0]).min(segment.p2[0]),
        segment.p0[1].min(segment.p1[1]).min(segment.p2[1]),
        segment.p0[0].max(segment.p1[0]).max(segment.p2[0]),
        segment.p0[1].max(segment.p1[1]).max(segment.p2[1]),
    ]
}

fn union_bounds(segments: &[Segment], indices: &[usize]) -> [f32; 4] {
    let mut bounds = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for &index in indices {
        let b = segment_bounds(segments[index]);
        bounds[0] = bounds[0].min(b[0]);
        bounds[1] = bounds[1].min(b[1]);
        bounds[2] = bounds[2].max(b[2]);
        bounds[3] = bounds[3].max(b[3]);
    }
    bounds
}

fn emit_nodes(nodes: &mut Vec<Node>, segments: &[Segment], indices: &mut [usize]) {
    let root = nodes.len();
    let bounds = union_bounds(segments, indices);
    nodes.push(Node {
        bounds,
        escape: 0,
        segment: None,
    });
    if indices.len() == 1 {
        nodes[root].segment = Some(segments[indices[0]]);
        nodes[root].escape = root + 1;
        return;
    }
    let axis = usize::from(bounds[3] - bounds[1] > bounds[2] - bounds[0]);
    indices.sort_unstable_by(|&a, &b| {
        let sa = segments[a];
        let sb = segments[b];
        let ca = (sa.p0[axis] + sa.p1[axis] + sa.p2[axis]) / 3.0;
        let cb = (sb.p0[axis] + sb.p1[axis] + sb.p2[axis]) / 3.0;
        ca.total_cmp(&cb)
    });
    let middle = indices.len() / 2;
    let (left, right) = indices.split_at_mut(middle);
    emit_nodes(nodes, segments, left);
    emit_nodes(nodes, segments, right);
    nodes[root].escape = nodes.len();
}

fn build_nodes(segments: &[Segment]) -> Vec<Node> {
    if segments.is_empty() {
        return Vec::new();
    }
    let mut indices: Vec<_> = (0..segments.len()).collect();
    let mut nodes = Vec::with_capacity(segments.len() * 2 - 1);
    emit_nodes(&mut nodes, segments, &mut indices);
    nodes
}

pub struct BvhOutlineRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    node_texture: glow::Texture,
    ranges: HashMap<u16, GlyphRange>,
    nodes: Vec<Node>,
    instances: Vec<Instance>,
    rendered_glyphs: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl BvhOutlineRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let (program, vao, instance_buffer, node_texture) = unsafe {
            let program = create_program(&gl)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let texture = gl.create_texture().map_err(anyhow::Error::msg)?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer));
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
            (program, vao, buffer, texture)
        };
        let mut result = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            node_texture,
            ranges: HashMap::new(),
            nodes: Vec::new(),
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
            name: "Outline BVH",
            description: "One-draw direct outline evaluation with stackless curve-bound traversal",
            resolution_independent: true,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let mut changed = false;
        for glyph in &layout.glyphs {
            if self.ranges.contains_key(&glyph.glyph_id) {
                continue;
            }
            let segments = collect_segments(font, glyph.glyph_id);
            let mut glyph_nodes = build_nodes(&segments);
            let start = self.nodes.len();
            for node in &mut glyph_nodes {
                node.escape += start;
            }
            self.nodes.extend(glyph_nodes);
            let bounds = font
                .face()
                .glyph_bounding_box(ttf_parser::GlyphId(glyph.glyph_id))
                .map(|b| [b.x_min, b.y_min, b.x_max, b.y_max])
                .unwrap_or([0; 4]);
            self.ranges.insert(
                glyph.glyph_id,
                GlyphRange {
                    start,
                    end: self.nodes.len(),
                    bounds,
                },
            );
            changed = true;
        }
        if changed {
            self.upload_nodes()?;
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
            if range.start == range.end {
                continue;
            }
            self.instances.push(Instance {
                bounds: range.bounds.map(f32::from),
                range: [range.start as f32, range.end as f32, 0.0, 0.0],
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
            "BVH instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    fn upload_nodes(&mut self) -> Result<()> {
        let texels = (self.nodes.len() * 3).max(1);
        let width = texels.next_power_of_two().min(2048);
        let height = texels.div_ceil(width);
        let mut data = vec![0.0f32; width * height * 4];
        for (index, node) in self.nodes.iter().enumerate() {
            let base = index * 12;
            data[base..base + 4].copy_from_slice(&node.bounds);
            if let Some(segment) = node.segment {
                data[base + 4..base + 8].copy_from_slice(&[
                    segment.p0[0],
                    segment.p0[1],
                    segment.p1[0],
                    segment.p1[1],
                ]);
                data[base + 8..base + 12].copy_from_slice(&[
                    segment.p2[0],
                    segment.p2[1],
                    node.escape as f32,
                    if segment.quadratic { 2.0 } else { 1.0 },
                ]);
            } else {
                data[base + 10] = node.escape as f32;
            }
        }
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.node_texture));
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
            "outline BVH nodes",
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
                .bind_texture(glow::TEXTURE_2D, Some(self.node_texture));
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_nodes") {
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

impl Drop for BvhOutlineRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.node_texture);
        }
    }
}

impl Renderer for BvhOutlineRenderer {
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

const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_bounds;layout(location=1) in vec4 i_range;layout(location=2) in vec4 i_model0;layout(location=3) in vec4 i_model1;layout(location=4) in vec4 i_model2;layout(location=5) in vec4 i_model3;layout(location=6) in vec4 i_color;
uniform mat4 u_view;uniform mat4 u_projection;out vec2 v_font_pos;flat out int v_start;flat out int v_end;out vec4 v_color;
void main(){int id=gl_VertexID;vec2 c;if(id==0||id==3)c=vec2(0);else if(id==1)c=vec2(1,0);else if(id==2||id==4)c=vec2(1);else c=vec2(0,1);
vec2 lo=i_bounds.xy-vec2(32),hi=i_bounds.zw+vec2(32);v_font_pos=mix(lo,hi,c);mat4 model=mat4(i_model0,i_model1,i_model2,i_model3);
gl_Position=u_projection*u_view*model*vec4(v_font_pos,0,1);v_start=int(i_range.x+0.5);v_end=int(i_range.y+0.5);v_color=i_color;}"#;

const FRAGMENT: &str = r#"#version 330 core
uniform sampler2D u_nodes;in vec2 v_font_pos;flat in int v_start;flat in int v_end;in vec4 v_color;out vec4 color;
vec4 loadTexel(int n){int width=textureSize(u_nodes,0).x;return texelFetch(u_nodes,ivec2(n%width,n/width),0);}
float lineDistance(vec2 p,vec2 a,vec2 b){vec2 d=b-a;float q=clamp(dot(p-a,d)/max(dot(d,d),1e-12),0.0,1.0);return length(p-(a+q*d));}
vec2 quadratic(vec2 a,vec2 b,vec2 c,float t){return mix(mix(a,b,t),mix(b,c,t),t);}
float quadraticDistance(vec2 p,vec2 a,vec2 b,vec2 c){float best=0.0,bestD=dot(p-a,p-a);for(int j=1;j<=8;j++){float t=float(j)/8.0;vec2 q=quadratic(a,b,c,t);float d=dot(p-q,p-q);if(d<bestD){bestD=d;best=t;}}for(int j=0;j<4;j++){vec2 q=quadratic(a,b,c,best);vec2 d1=2.0*(mix(b,c,best)-mix(a,b,best));vec2 d2=2.0*(c-2.0*b+a);float den=dot(d1,d1)+dot(q-p,d2);if(abs(den)>1e-10)best=clamp(best-dot(q-p,d1)/den,0.0,1.0);}return length(p-quadratic(a,b,c,best));}
int lineWinding(vec2 p,vec2 a,vec2 b){if((a.y>p.y)!=(b.y>p.y)){float x=mix(a.x,b.x,(p.y-a.y)/(b.y-a.y));if(x>p.x)return b.y>a.y?1:-1;}return 0;}
int quadraticWinding(vec2 p,vec2 a,vec2 b,vec2 c){float qa=a.y-2.0*b.y+c.y,qb=2.0*(b.y-a.y),qc=a.y-p.y;int w=0;if(abs(qa)<1e-8){if(abs(qb)>1e-8){float t=-qc/qb;if(t>=0.0&&t<1.0){vec2 q=quadratic(a,b,c,t);if(q.x>p.x)w+=qb>0.0?1:-1;}}}else{float disc=qb*qb-4.0*qa*qc;if(disc>=0.0){float root=sqrt(disc);float t0=(-qb-root)/(2.0*qa),t1=(-qb+root)/(2.0*qa);for(int j=0;j<2;j++){float t=j==0?t0:t1;if(t>=0.0&&t<1.0){vec2 q=quadratic(a,b,c,t);float dy=2.0*qa*t+qb;if(q.x>p.x&&abs(dy)>1e-7)w+=dy>0.0?1:-1;}}}}return w;}
void main(){float distanceToEdge=1e30;int winding=0,node=v_start;while(node<v_end){int base=node*3;vec4 box=loadTexel(base);vec4 tail=loadTexel(base+2);vec2 delta=max(max(box.xy-v_font_pos,v_font_pos-box.zw),vec2(0));bool distanceRelevant=dot(delta,delta)<distanceToEdge*distanceToEdge;bool windingRelevant=v_font_pos.y>=box.y&&v_font_pos.y<box.w&&v_font_pos.x<box.z;
if(!distanceRelevant&&!windingRelevant){node=int(tail.z+0.5);continue;}if(tail.w<0.5){node++;continue;}vec4 points=loadTexel(base+1);vec2 a=points.xy,b=points.zw,c=tail.xy;
if(tail.w>1.5){if(distanceRelevant)distanceToEdge=min(distanceToEdge,quadraticDistance(v_font_pos,a,b,c));if(windingRelevant)winding+=quadraticWinding(v_font_pos,a,b,c);}else{if(distanceRelevant)distanceToEdge=min(distanceToEdge,lineDistance(v_font_pos,a,c));if(windingRelevant)winding+=lineWinding(v_font_pos,a,c);}node++;}
float footprint=max(length(dFdx(v_font_pos))+length(dFdy(v_font_pos)),1e-6);float signedDistance=(winding==0?-distanceToEdge:distanceToEdge)/footprint;float alpha=clamp(0.5+signedDistance,0.0,1.0)*v_color.a;color=vec4(v_color.rgb*alpha,alpha);}"#;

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
                bail!("outline-BVH shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("outline-BVH shader link failed: {log}");
        }
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stackless_tree_escapes_every_subtree() {
        let segment = |x: f32| Segment {
            p0: [x, 0.0],
            p1: [x + 0.5, 1.0],
            p2: [x + 1.0, 0.0],
            quadratic: true,
        };
        let nodes = build_nodes(&[segment(0.0), segment(2.0), segment(4.0), segment(6.0)]);
        assert_eq!(nodes.len(), 7);
        assert_eq!(nodes[0].escape, nodes.len());
        assert!(
            nodes
                .iter()
                .enumerate()
                .all(|(index, node)| node.escape > index && node.escape <= nodes.len())
        );
        assert_eq!(
            nodes.iter().filter(|node| node.segment.is_some()).count(),
            4
        );
    }
}
