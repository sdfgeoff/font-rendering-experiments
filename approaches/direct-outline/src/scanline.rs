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
    FontData, FrameMetrics, Layout, RendererInfo, ResourceKind, ResourceLedger,
};

use crate::{Segment, collect_segments};

#[derive(Clone, Copy)]
struct MonoSegment {
    segment: Segment,
    y_min: f32,
    y_max: f32,
    winding: i32,
}

#[derive(Clone, Copy)]
pub(super) struct Strip {
    pub(super) left: Segment,
    pub(super) right: Segment,
    pub(super) y_min: f32,
    pub(super) y_max: f32,
    pub(super) x_min: f32,
    pub(super) x_max: f32,
}

#[derive(Clone, Copy)]
struct Range {
    start: usize,
    count: usize,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    transform: [f32; 4],
}

struct Draw {
    range: Range,
    instance_start: usize,
    instance_count: usize,
}

fn mix(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

fn push_monotonic(output: &mut Vec<MonoSegment>, segment: Segment) {
    if (segment.p2[1] - segment.p0[1]).abs() <= 1.0e-5 {
        return;
    }
    output.push(MonoSegment {
        y_min: segment.p0[1].min(segment.p2[1]),
        y_max: segment.p0[1].max(segment.p2[1]),
        winding: if segment.p2[1] > segment.p0[1] { 1 } else { -1 },
        segment,
    });
}

fn monotonic_segments(segments: &[Segment]) -> Vec<MonoSegment> {
    let mut result = Vec::new();
    for &segment in segments {
        if !segment.quadratic {
            push_monotonic(&mut result, segment);
            continue;
        }
        let denominator = segment.p0[1] - 2.0 * segment.p1[1] + segment.p2[1];
        let t = if denominator.abs() > 1.0e-6 {
            (segment.p0[1] - segment.p1[1]) / denominator
        } else {
            -1.0
        };
        if t > 1.0e-5 && t < 1.0 - 1.0e-5 {
            let a = mix(segment.p0, segment.p1, t);
            let b = mix(segment.p1, segment.p2, t);
            let middle = mix(a, b, t);
            push_monotonic(
                &mut result,
                Segment {
                    p0: segment.p0,
                    p1: a,
                    p2: middle,
                    quadratic: true,
                },
            );
            push_monotonic(
                &mut result,
                Segment {
                    p0: middle,
                    p1: b,
                    p2: segment.p2,
                    quadratic: true,
                },
            );
        } else {
            push_monotonic(&mut result, segment);
        }
    }
    result
}

fn x_at_y(segment: Segment, y: f32) -> f32 {
    if !segment.quadratic {
        let t = (y - segment.p0[1]) / (segment.p2[1] - segment.p0[1]);
        return mix(segment.p0, segment.p2, t)[0];
    }
    let a = segment.p0[1] - 2.0 * segment.p1[1] + segment.p2[1];
    let b = 2.0 * (segment.p1[1] - segment.p0[1]);
    let c = segment.p0[1] - y;
    let t = if a.abs() <= 1.0e-7 {
        -c / b
    } else {
        let root = (b * b - 4.0 * a * c).max(0.0).sqrt();
        let t0 = (-b - root) / (2.0 * a);
        let t1 = (-b + root) / (2.0 * a);
        if (-1.0e-4..=1.0001).contains(&t0) {
            t0
        } else {
            t1
        }
    };
    mix(
        mix(segment.p0, segment.p1, t),
        mix(segment.p1, segment.p2, t),
        t,
    )[0]
}

fn segment_x_bounds(segment: Segment) -> [f32; 2] {
    [
        segment.p0[0].min(segment.p1[0]).min(segment.p2[0]),
        segment.p0[0].max(segment.p1[0]).max(segment.p2[0]),
    ]
}

fn segment_key(segment: Segment) -> [u32; 7] {
    [
        segment.p0[0].to_bits(),
        segment.p0[1].to_bits(),
        segment.p1[0].to_bits(),
        segment.p1[1].to_bits(),
        segment.p2[0].to_bits(),
        segment.p2[1].to_bits(),
        u32::from(segment.quadratic),
    ]
}

pub(super) fn build_strips(segments: &[Segment]) -> Vec<Strip> {
    let segments = monotonic_segments(segments);
    let mut levels: Vec<f32> = segments.iter().flat_map(|s| [s.y_min, s.y_max]).collect();
    levels.sort_unstable_by(f32::total_cmp);
    levels.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-5);
    let mut result: Vec<Strip> = Vec::new();
    let mut latest_by_boundaries: HashMap<([u32; 7], [u32; 7]), usize> = HashMap::new();
    for window in levels.windows(2) {
        let y_min = window[0];
        let y_max = window[1];
        if y_max - y_min <= 1.0e-5 {
            continue;
        }
        let y = (y_min + y_max) * 0.5;
        let mut crossings: Vec<_> = segments
            .iter()
            .filter(|segment| y >= segment.y_min && y < segment.y_max)
            .map(|segment| (x_at_y(segment.segment, y), *segment))
            .collect();
        crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut winding = 0;
        let mut left = None;
        for (_, boundary) in crossings {
            let before = winding;
            winding += boundary.winding;
            if before == 0 && winding != 0 {
                left = Some(boundary.segment);
            } else if before != 0 && winding == 0 {
                if let Some(left) = left.take() {
                    let left_bounds = segment_x_bounds(left);
                    let right_bounds = segment_x_bounds(boundary.segment);
                    let strip = Strip {
                        left,
                        right: boundary.segment,
                        y_min,
                        y_max,
                        x_min: left_bounds[0].min(right_bounds[0]),
                        x_max: left_bounds[1].max(right_bounds[1]),
                    };
                    let key = (segment_key(strip.left), segment_key(strip.right));
                    if let Some(&index) = latest_by_boundaries.get(&key)
                        && (result[index].y_max - strip.y_min).abs() <= 1.0e-5
                    {
                        let previous: &mut Strip = &mut result[index];
                        previous.y_max = strip.y_max;
                        previous.x_min = previous.x_min.min(strip.x_min);
                        previous.x_max = previous.x_max.max(strip.x_max);
                    } else {
                        latest_by_boundaries.insert(key, result.len());
                        result.push(strip);
                    }
                }
            }
        }
    }
    result
}

pub struct ScanlineStripRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    strip_texture: glow::Texture,
    strips_by_glyph: HashMap<u16, Vec<Strip>>,
    ranges: HashMap<u16, Range>,
    strips: Vec<Strip>,
    instances: Vec<Instance>,
    draws: Vec<Draw>,
    rendered_glyphs: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl ScanlineStripRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let (program, vao, instance_buffer, strip_texture) = unsafe {
            let program = create_program(&gl)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let texture = gl.create_texture().map_err(anyhow::Error::msg)?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer));
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 4, glow::FLOAT, false, size_of::<Instance>() as i32, 0);
            gl.vertex_attrib_divisor(0, 1);
            (program, vao, buffer, texture)
        };
        let mut result = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            strip_texture,
            strips_by_glyph: HashMap::new(),
            ranges: HashMap::new(),
            strips: Vec::new(),
            instances: Vec::new(),
            draws: Vec::new(),
            rendered_glyphs: 0,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
        };
        result.prepare(font, layout)?;
        Ok(result)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Scanline strips",
            description: "Analytic horizontal spans bounded by original quadratic curves",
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
                changed = true;
            }
        }
        if changed {
            self.rebuild()?;
        }
        self.instances.clear();
        self.draws.clear();
        self.rendered_glyphs = 0;
        let units = f32::from(font.summary().units_per_em);
        let mut ids: Vec<_> = layout.glyphs.iter().map(|glyph| glyph.glyph_id).collect();
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            let range = self.ranges[&id];
            if range.count == 0 {
                continue;
            }
            let instance_start = self.instances.len();
            for glyph in layout.glyphs.iter().filter(|glyph| glyph.glyph_id == id) {
                self.instances.push(Instance {
                    transform: [glyph.x, glyph.baseline_y, glyph.px / units, glyph.px],
                });
                self.rendered_glyphs += 1;
            }
            self.draws.push(Draw {
                range,
                instance_start,
                instance_count: self.instances.len() - instance_start,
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
            "strip instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    fn rebuild(&mut self) -> Result<()> {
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
            "analytic strips",
            data.len() * size_of::<f32>(),
        );
        Ok(())
    }

    pub fn render(&self, viewport: [f32; 2]) -> FrameMetrics {
        let started = Instant::now();
        let mut timer = self.timer.lock().expect("GPU timer lock poisoned");
        timer.begin();
        unsafe {
            self.gl.use_program(Some(self.program));
            self.gl.bind_vertex_array(Some(self.vao));
            self.gl.active_texture(glow::TEXTURE0);
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.strip_texture));
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_strips") {
                self.gl.uniform_1_i32(Some(&location), 0);
            }
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_viewport") {
                self.gl
                    .uniform_2_f32(Some(&location), viewport[0], viewport[1]);
            }
            self.gl.enable(glow::BLEND);
            self.gl.blend_equation(glow::FUNC_ADD);
            self.gl.blend_func(glow::ONE, glow::ONE);
            for draw in &self.draws {
                self.gl
                    .bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_buffer));
                self.gl.vertex_attrib_pointer_f32(
                    0,
                    4,
                    glow::FLOAT,
                    false,
                    16,
                    i32::try_from(draw.instance_start * size_of::<Instance>()).unwrap(),
                );
                if let Some(location) = self.gl.get_uniform_location(self.program, "u_strip_start")
                {
                    self.gl
                        .uniform_1_i32(Some(&location), draw.range.start as i32);
                }
                self.gl.draw_arrays_instanced(
                    glow::TRIANGLES,
                    0,
                    (draw.range.count * 6) as i32,
                    draw.instance_count as i32,
                );
            }
            self.gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
        }
        timer.end();
        FrameMetrics {
            cpu_prepare: std::time::Duration::from_micros(self.prepare_micros as u64),
            cpu_submit: started.elapsed(),
            glyphs: self.rendered_glyphs,
            draw_calls: self.draws.len() as u32,
            triangles: self
                .draws
                .iter()
                .map(|draw| draw.range.count * 2 * draw.instance_count)
                .sum(),
            gpu_bytes: self.ledger.gpu_bytes(),
            gpu_elapsed: timer.latest(),
        }
    }

    pub fn gpu_bytes(&self) -> usize {
        self.ledger.gpu_bytes()
    }
}

impl Drop for ScanlineStripRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.strip_texture);
        }
    }
}

const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_transform;uniform vec2 u_viewport;uniform sampler2D u_strips;uniform int u_strip_start;
out vec2 v_font_pos;out float v_scale;flat out vec4 v_l0;flat out vec4 v_l1;flat out vec4 v_r0;flat out vec4 v_r1;flat out vec4 v_bounds;
vec4 loadTexel(int n){int width=textureSize(u_strips,0).x;return texelFetch(u_strips,ivec2(n%width,n/width),0);}
void main(){int local=gl_VertexID;int strip=u_strip_start+local/6;int id=local%6;int base=strip*5;v_l0=loadTexel(base);v_l1=loadTexel(base+1);v_r0=loadTexel(base+2);v_r1=loadTexel(base+3);v_bounds=loadTexel(base+4);
vec2 c;if(id==0||id==3)c=vec2(0);else if(id==1)c=vec2(1,0);else if(id==2||id==4)c=vec2(1);else c=vec2(0,1);vec2 expansion=vec2(0.75/max(i_transform.z,1e-8));vec2 lo=vec2(v_bounds.z,v_bounds.x)-expansion,hi=vec2(v_bounds.w,v_bounds.y)+expansion;
v_font_pos=mix(lo,hi,c);vec2 p=vec2(i_transform.x+v_font_pos.x*i_transform.z,i_transform.y-v_font_pos.y*i_transform.z);gl_Position=vec4(p.x/u_viewport.x*2.0-1.0,1.0-p.y/u_viewport.y*2.0,0,1);v_scale=i_transform.z;}"#;

const FRAGMENT: &str = r#"#version 330 core
in vec2 v_font_pos;in float v_scale;flat in vec4 v_l0;flat in vec4 v_l1;flat in vec4 v_r0;flat in vec4 v_r1;flat in vec4 v_bounds;out vec4 color;
vec2 quadratic(vec2 a,vec2 b,vec2 c,float t){return mix(mix(a,b,t),mix(b,c,t),t);}
float curveX(vec4 q0,vec4 q1,float y){vec2 a=q0.xy,b=q0.zw,c=q1.xy;if(q1.z<0.5){float t=(y-a.y)/(c.y-a.y);return mix(a,c,t).x;}float qa=a.y-2.0*b.y+c.y,qb=2.0*(b.y-a.y),qc=a.y-y;float t;if(abs(qa)<1e-7)t=-qc/qb;else{float root=sqrt(max(qb*qb-4.0*qa*qc,0.0));float t0=(-qb-root)/(2.0*qa),t1=(-qb+root)/(2.0*qa);t=(t0>=-0.0001&&t0<=1.0001)?t0:t1;}return quadratic(a,b,c,t).x;}
float horizontalCoverage(float y,float pixelLeft){float xl=curveX(v_l0,v_l1,y),xr=curveX(v_r0,v_r1,y);if(xl>xr){float swap=xl;xl=xr;xr=swap;}return max(clamp((xr-pixelLeft)*v_scale,0.0,1.0)-clamp((xl-pixelLeft)*v_scale,0.0,1.0),0.0);}
void main(){float halfPixel=0.5/v_scale;float lo=max(v_font_pos.y-halfPixel,v_bounds.x),hi=min(v_font_pos.y+halfPixel,v_bounds.y);float alpha=0.0;if(hi>lo){float mid=(lo+hi)*0.5,halfRange=(hi-lo)*0.5;float delta=halfRange*0.57735026919;float pixelLeft=v_font_pos.x-halfPixel;alpha=(hi-lo)*v_scale*0.5*(horizontalCoverage(mid-delta,pixelLeft)+horizontalCoverage(mid+delta,pixelLeft));}color=vec4(vec3(0.92)*alpha,alpha);}"#;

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
                bail!("scanline-strip shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("scanline-strip shader link failed: {log}");
        }
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadratic_is_split_at_vertical_extremum() {
        let input = Segment {
            p0: [0.0, 0.0],
            p1: [1.0, 2.0],
            p2: [2.0, 0.0],
            quadratic: true,
        };
        let output = monotonic_segments(&[input]);
        assert_eq!(output.len(), 2);
        assert!((output[0].y_max - 1.0).abs() < 1.0e-5);
        assert!((output[1].y_max - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn rectangle_becomes_one_strip() {
        let line = |a, b| Segment {
            p0: a,
            p1: b,
            p2: b,
            quadratic: false,
        };
        let strips = build_strips(&[
            line([0.0, 0.0], [2.0, 0.0]),
            line([2.0, 0.0], [2.0, 3.0]),
            line([2.0, 3.0], [0.0, 3.0]),
            line([0.0, 3.0], [0.0, 0.0]),
        ]);
        assert_eq!(strips.len(), 1);
        assert_eq!([strips[0].x_min, strips[0].x_max], [0.0, 2.0]);
    }

    #[test]
    fn unrelated_levels_do_not_split_identical_boundaries() {
        let line = |a, b| Segment {
            p0: a,
            p1: b,
            p2: b,
            quadratic: false,
        };
        let strips = build_strips(&[
            line([0.0, 0.0], [2.0, 0.0]),
            line([2.0, 0.0], [2.0, 4.0]),
            line([2.0, 4.0], [0.0, 4.0]),
            line([0.0, 4.0], [0.0, 0.0]),
            line([4.0, 1.0], [6.0, 1.0]),
            line([6.0, 1.0], [6.0, 3.0]),
            line([6.0, 3.0], [4.0, 3.0]),
            line([4.0, 3.0], [4.0, 1.0]),
        ]);
        assert_eq!(strips.len(), 2);
        assert!(
            strips
                .iter()
                .any(|strip| strip.y_min == 0.0 && strip.y_max == 4.0)
        );
    }
}
