//! Adaptive analytic band renderer, adapted from Eric Lengyel's public reference shaders.
//!
//! Each glyph uses one tight quad. Horizontal and vertical object-space bands
//! select sorted lists of original quadratic outline curves. The fragment
//! shader analytically integrates coverage along both pixel axes and combines
//! the two estimates using the reference Slug weighting rule.
//!
//! Algorithm: <https://jcgt.org/published/0006/02/02/>
//! Reference shaders: <https://github.com/EricLengyel/Slug>

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Instant,
};

use analytic_outline::{GlyphOutline, OutlineStore, Segment};
use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use gl_timer::GpuTimer;
use glow::{HasContext as _, PixelUnpackData};
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

const TEXTURE_WIDTH: usize = 1024;
const MIN_BANDS: usize = 16;
const MAX_BANDS: usize = 64;
const TARGET_CURVES_PER_BAND: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BandMeta {
    index_start: f32,
    index_count: f32,
}

#[derive(Clone, Copy)]
struct BandedGlyph {
    metadata_index: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuGlyph {
    bounds: [f32; 4],
    bands: [f32; 4],
    segment_info: [f32; 4],
}

struct BandStore {
    outline: OutlineStore,
    glyphs: HashMap<u16, BandedGlyph>,
    bands: Vec<BandMeta>,
    indices: Vec<u16>,
    gpu_glyphs: Vec<GpuGlyph>,
    maximum_band_curves: usize,
    minimum_axis_bands: usize,
    maximum_axis_bands: usize,
}

impl BandStore {
    fn build(font: &FontData, glyph_ids: impl IntoIterator<Item = u16>) -> Self {
        let mut ids: Vec<u16> = glyph_ids.into_iter().collect();
        ids.sort_unstable();
        ids.dedup();
        let outline = OutlineStore::build(font, ids.iter().copied());
        let epsilon = f32::from(font.summary().units_per_em) / 1024.0;
        let mut glyphs = HashMap::with_capacity(ids.len());
        let mut bands = Vec::new();
        let mut indices = Vec::new();
        let mut gpu_glyphs = Vec::new();
        let mut maximum_band_curves = 0;
        let mut minimum_axis_bands = MAX_BANDS;
        let mut maximum_axis_bands = MIN_BANDS;

        for id in ids {
            let Some(glyph) = outline.glyphs.get(&id).copied() else {
                continue;
            };
            if glyph.segment_count == 0 {
                continue;
            }
            let horizontal_start = bands.len();
            let horizontal = build_adaptive_axis_bands(&outline, glyph, Axis::Horizontal, epsilon);
            append_axis_bands(&horizontal.lists, &mut bands, &mut indices);
            let vertical_start = bands.len();
            let vertical = build_adaptive_axis_bands(&outline, glyph, Axis::Vertical, epsilon);
            append_axis_bands(&vertical.lists, &mut bands, &mut indices);
            maximum_band_curves = maximum_band_curves.max(horizontal.maximum_curves);
            maximum_band_curves = maximum_band_curves.max(vertical.maximum_curves);
            minimum_axis_bands = minimum_axis_bands
                .min(horizontal.lists.len())
                .min(vertical.lists.len());
            maximum_axis_bands = maximum_axis_bands
                .max(horizontal.lists.len())
                .max(vertical.lists.len());
            glyphs.insert(
                id,
                BandedGlyph {
                    metadata_index: gpu_glyphs.len(),
                },
            );
            gpu_glyphs.push(GpuGlyph {
                bounds: glyph.bounds,
                bands: [
                    horizontal_start as f32,
                    vertical_start as f32,
                    horizontal.lists.len() as f32,
                    vertical.lists.len() as f32,
                ],
                segment_info: [glyph.segment_start as f32, 0.0, 0.0, 0.0],
            });
        }
        Self {
            outline,
            glyphs,
            bands,
            indices,
            gpu_glyphs,
            maximum_band_curves,
            minimum_axis_bands: minimum_axis_bands.min(maximum_axis_bands),
            maximum_axis_bands,
        }
    }
}

#[derive(Clone, Copy)]
enum Axis {
    Horizontal,
    Vertical,
}

struct AxisBands {
    lists: Vec<Vec<usize>>,
    maximum_curves: usize,
}

fn build_adaptive_axis_bands(
    store: &OutlineStore,
    glyph: GlyphOutline,
    axis: Axis,
    epsilon: f32,
) -> AxisBands {
    let mut band_count = MIN_BANDS;
    loop {
        let lists = build_axis_lists(store, glyph, axis, epsilon, band_count);
        let maximum_curves = lists.iter().map(Vec::len).max().unwrap_or(0);
        if maximum_curves <= TARGET_CURVES_PER_BAND || band_count == MAX_BANDS {
            return AxisBands {
                lists,
                maximum_curves,
            };
        }
        band_count = (band_count * 2).min(MAX_BANDS);
    }
}

fn build_axis_lists(
    store: &OutlineStore,
    glyph: GlyphOutline,
    axis: Axis,
    epsilon: f32,
    band_count: usize,
) -> Vec<Vec<usize>> {
    let dimension = match axis {
        Axis::Horizontal => glyph.bounds[3],
        Axis::Vertical => glyph.bounds[2],
    }
    .max(1.0);
    let origin = match axis {
        Axis::Horizontal => glyph.bounds[1],
        Axis::Vertical => glyph.bounds[0],
    };
    let segments = &store.segments[glyph.segment_start..glyph.segment_start + glyph.segment_count];

    (0..band_count)
        .map(|band| {
            let band_min = origin + dimension * band as f32 / band_count as f32;
            let band_max = origin + dimension * (band + 1) as f32 / band_count as f32;
            let mut selected: Vec<(usize, f32)> = segments
                .iter()
                .enumerate()
                .filter_map(|(local_index, segment)| {
                    let bounds = segment.control_bounds();
                    let (segment_min, segment_max, sort_key, parallel) = match axis {
                        Axis::Horizontal => (
                            bounds[1],
                            bounds[3],
                            bounds[2],
                            is_axis_parallel(*segment, Axis::Horizontal),
                        ),
                        Axis::Vertical => (
                            bounds[0],
                            bounds[2],
                            bounds[3],
                            is_axis_parallel(*segment, Axis::Vertical),
                        ),
                    };
                    (!parallel
                        && segment_max >= band_min - epsilon
                        && segment_min <= band_max + epsilon)
                        .then_some((local_index, sort_key))
                })
                .collect();
            selected.sort_by(|a, b| b.1.total_cmp(&a.1));
            selected.into_iter().map(|(index, _)| index).collect()
        })
        .collect()
}

fn append_axis_bands(lists: &[Vec<usize>], bands: &mut Vec<BandMeta>, indices: &mut Vec<u16>) {
    for selected in lists {
        let index_start = indices.len();
        indices.extend(
            selected
                .iter()
                .map(|index| u16::try_from(*index).expect("glyph has more than 65535 segments")),
        );
        bands.push(BandMeta {
            index_start: index_start as f32,
            index_count: (indices.len() - index_start) as f32,
        });
    }
}

fn is_axis_parallel(segment: Segment, axis: Axis) -> bool {
    let p0 = segment.p0();
    let p1 = segment.control();
    let p2 = segment.p2();
    match axis {
        Axis::Horizontal => p0[1] == p1[1] && p1[1] == p2[1],
        Axis::Vertical => p0[0] == p1[0] && p1[0] == p2[0],
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    metadata: [f32; 4],
    model: [f32; 16],
    color: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct AdaptiveStats {
    pub segments: usize,
    pub bands: usize,
    pub indices: usize,
    pub average_band_curves: f32,
    pub maximum_band_curves: usize,
    pub minimum_axis_bands: usize,
    pub maximum_axis_bands: usize,
}

pub struct AdaptiveRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    buffer: glow::Buffer,
    textures: [glow::Texture; 4],
    store: BandStore,
    instances: Vec<Instance>,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl AdaptiveRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let store = BandStore::build(font, layout.glyphs.iter().map(|glyph| glyph.glyph_id));
        let (program, vao, buffer, textures) = unsafe {
            let program = create_program(&gl)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let textures = [
                gl.create_texture().map_err(anyhow::Error::msg)?,
                gl.create_texture().map_err(anyhow::Error::msg)?,
                gl.create_texture().map_err(anyhow::Error::msg)?,
                gl.create_texture().map_err(anyhow::Error::msg)?,
            ];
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
            for texture in textures {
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
            }
            (program, vao, buffer, textures)
        };
        let timer = Mutex::new(GpuTimer::new(gl.clone()));
        let mut renderer = Self {
            gl,
            program,
            vao,
            buffer,
            textures,
            store,
            instances: Vec::new(),
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
            timer,
        };
        renderer.upload_store();
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Adaptive bands",
            description: "Per-glyph adaptive two-axis analytic curve bands",
            resolution_independent: true,
        }
    }

    pub fn acceleration_stats(&self) -> AdaptiveStats {
        AdaptiveStats {
            segments: self.store.outline.segments.len(),
            bands: self.store.bands.len(),
            indices: self.store.indices.len(),
            average_band_curves: if self.store.bands.is_empty() {
                0.0
            } else {
                self.store.indices.len() as f32 / self.store.bands.len() as f32
            },
            maximum_band_curves: self.store.maximum_band_curves,
            minimum_axis_bands: self.store.minimum_axis_bands,
            maximum_axis_bands: self.store.maximum_axis_bands,
        }
    }

    fn upload_store(&mut self) {
        upload_texture(
            &self.gl,
            self.textures[0],
            glow::RGBA32F,
            glow::RGBA,
            bytemuck::cast_slice(&self.store.outline.segments),
            &mut self.ledger,
            "adaptive curves",
        );
        upload_texture(
            &self.gl,
            self.textures[1],
            glow::RG32F,
            glow::RG,
            bytemuck::cast_slice(&self.store.bands),
            &mut self.ledger,
            "adaptive bands",
        );
        upload_u16_texture(
            &self.gl,
            self.textures[2],
            &self.store.indices,
            &mut self.ledger,
            "adaptive indices",
        );
        upload_texture(
            &self.gl,
            self.textures[3],
            glow::RGBA32F,
            glow::RGBA,
            bytemuck::cast_slice(&self.store.gpu_glyphs),
            &mut self.ledger,
            "adaptive glyph metadata",
        );
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        if layout
            .glyphs
            .iter()
            .any(|glyph| !self.store.outline.built_glyphs.contains(&glyph.glyph_id))
        {
            let ids = self
                .store
                .outline
                .built_glyphs
                .iter()
                .copied()
                .chain(layout.glyphs.iter().map(|glyph| glyph.glyph_id));
            self.store = BandStore::build(font, ids);
            self.upload_store();
        }
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        for glyph in &scene.glyphs {
            let Some(banded) = self.store.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            self.instances.push(Instance {
                metadata: [banded.metadata_index as f32, 0.0, 0.0, 0.0],
                model: glyph.model,
                color: glyph.color,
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
            "adaptive instances",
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
            for (unit, texture) in self.textures.iter().enumerate() {
                self.gl.active_texture(glow::TEXTURE0 + unit as u32);
                self.gl.bind_texture(glow::TEXTURE_2D, Some(*texture));
            }
            for (name, unit) in [
                ("u_curves", 0),
                ("u_bands", 1),
                ("u_indices", 2),
                ("u_glyphs", 3),
            ] {
                if let Some(location) = self.gl.get_uniform_location(self.program, name) {
                    self.gl.uniform_1_i32(Some(&location), unit);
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
            glyphs: self.instances.len(),
            draw_calls: 1,
            triangles: self.instances.len() * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
            gpu_elapsed: timer.latest(),
        }
    }

    pub fn cubic_segment_count(&self) -> usize {
        self.store.outline.cubic_segments
    }

    pub fn gpu_bytes(&self) -> usize {
        self.ledger.gpu_bytes()
    }
}

fn upload_texture(
    gl: &glow::Context,
    texture: glow::Texture,
    internal_format: u32,
    format: u32,
    source: &[u8],
    ledger: &mut ResourceLedger,
    label: &'static str,
) {
    let components = match format {
        glow::RGBA => 4,
        glow::RG => 2,
        _ => 1,
    };
    let texel_count = (source.len() / (components * size_of::<f32>())).max(1);
    let width = texel_count.next_power_of_two().min(TEXTURE_WIDTH);
    let height = texel_count.div_ceil(width);
    let mut bytes = vec![0_u8; width * height * components * size_of::<f32>()];
    bytes[..source.len()].copy_from_slice(source);
    unsafe {
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            internal_format as i32,
            width as i32,
            height as i32,
            0,
            format,
            glow::FLOAT,
            PixelUnpackData::Slice(Some(&bytes)),
        );
    }
    ledger.set(ResourceKind::Texture, label, bytes.len());
}

fn upload_u16_texture(
    gl: &glow::Context,
    texture: glow::Texture,
    source: &[u16],
    ledger: &mut ResourceLedger,
    label: &'static str,
) {
    let texel_count = source.len().max(1);
    let width = texel_count.next_power_of_two().min(TEXTURE_WIDTH);
    let height = texel_count.div_ceil(width);
    let mut values = vec![0_u16; width * height];
    values[..source.len()].copy_from_slice(source);
    unsafe {
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::R16UI as i32,
            width as i32,
            height as i32,
            0,
            glow::RED_INTEGER,
            glow::UNSIGNED_SHORT,
            PixelUnpackData::Slice(Some(bytemuck::cast_slice(&values))),
        );
    }
    ledger.set(
        ResourceKind::Texture,
        label,
        values.len() * size_of::<u16>(),
    );
}

impl Drop for AdaptiveRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.buffer);
            for texture in self.textures {
                self.gl.delete_texture(texture);
            }
        }
    }
}

impl Renderer for AdaptiveRenderer {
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
            bail!("adaptive-band shader compilation failed: {log}");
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
        bail!("adaptive-band shader link failed: {log}");
    }
    Ok(program)
}

const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_metadata;
layout(location=1) in vec4 i_model0;layout(location=2) in vec4 i_model1;
layout(location=3) in vec4 i_model2;layout(location=4) in vec4 i_model3;
layout(location=5) in vec4 i_color;
uniform sampler2D u_glyphs;
uniform mat4 u_view;uniform mat4 u_projection;
flat out ivec2 v_band_start;
flat out ivec2 v_band_count;
flat out int v_segment_start;
flat out vec4 v_bounds;
out vec2 v_point;
out vec4 v_color;
const vec2 C[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
vec4 fetchGlyph(int i){ivec2 s=textureSize(u_glyphs,0);return texelFetch(u_glyphs,ivec2(i%s.x,i/s.x),0);}
void main(){vec2 c=C[gl_VertexID];int metadata=int(i_metadata.x+0.5);vec4 bounds=fetchGlyph(metadata*3);vec4 bands=fetchGlyph(metadata*3+1);vec4 segmentInfo=fetchGlyph(metadata*3+2);
vec2 localMin=bounds.xy-vec2(32);vec2 localSize=bounds.zw+vec2(64);
vec2 local=vec2(localMin.x+c.x*localSize.x,localMin.y+(1.0-c.y)*localSize.y);mat4 model=mat4(i_model0,i_model1,i_model2,i_model3);
gl_Position=u_projection*u_view*model*vec4(local,0,1);
v_point=local;v_color=i_color;v_band_start=ivec2(bands.xy+0.5);v_band_count=ivec2(bands.zw+0.5);v_segment_start=int(segmentInfo.x+0.5);v_bounds=bounds;}
"#;

const FRAGMENT: &str = r#"#version 330 core
uniform sampler2D u_curves;
uniform sampler2D u_bands;
uniform usampler2D u_indices;
flat in ivec2 v_band_start;
flat in ivec2 v_band_count;
flat in int v_segment_start;
flat in vec4 v_bounds;
in vec2 v_point;
in vec4 v_color;
out vec4 color;
vec4 fetchCurve(int i){ivec2 s=textureSize(u_curves,0);return texelFetch(u_curves,ivec2(i%s.x,i/s.x),0);}
vec2 fetchBand(int i){ivec2 s=textureSize(u_bands,0);return texelFetch(u_bands,ivec2(i%s.x,i/s.x),0).xy;}
int fetchIndex(int i){ivec2 s=textureSize(u_indices,0);return int(texelFetch(u_indices,ivec2(i%s.x,i/s.x),0).x);}
uint rootCode(float a,float b,float c){uint i1=floatBitsToUint(a)>>31u;uint i2=floatBitsToUint(b)>>30u;uint i3=floatBitsToUint(c)>>29u;
 uint shift=(i2&2u)|(i1&~2u);shift=(i3&4u)|(shift&~4u);return (0x2E74u>>shift)&0x0101u;}
vec2 solveHorizontal(vec4 p12,vec2 p3){vec2 a=p12.xy-p12.zw*2.0+p3;vec2 b=p12.xy-p12.zw;float t1,t2;
 if(abs(a.y)<1.0/65536.0){t1=t2=abs(b.y)>1e-12?p12.y/(2.0*b.y):0.0;}else{float d=sqrt(max(b.y*b.y-a.y*p12.y,0.0));t1=(b.y-d)/a.y;t2=(b.y+d)/a.y;}
 return vec2((a.x*t1-b.x*2.0)*t1+p12.x,(a.x*t2-b.x*2.0)*t2+p12.x);}
vec2 solveVertical(vec4 p12,vec2 p3){vec2 a=p12.xy-p12.zw*2.0+p3;vec2 b=p12.xy-p12.zw;float t1,t2;
 if(abs(a.x)<1.0/65536.0){t1=t2=abs(b.x)>1e-12?p12.x/(2.0*b.x):0.0;}else{float d=sqrt(max(b.x*b.x-a.x*p12.x,0.0));t1=(b.x-d)/a.x;t2=(b.x+d)/a.x;}
 return vec2((a.y*t1-b.y*2.0)*t1+p12.y,(a.y*t2-b.y*2.0)*t2+p12.y);}
void main(){vec2 pixelsPerUnit=1.0/max(fwidth(v_point),vec2(1e-9));vec2 relative=(v_point-v_bounds.xy)/max(v_bounds.zw,vec2(1.0));
 int hband=clamp(int(floor(relative.y*float(v_band_count.x))),0,v_band_count.x-1);
 int vband=clamp(int(floor(relative.x*float(v_band_count.y))),0,v_band_count.y-1);
 vec2 h=fetchBand(v_band_start.x+hband);int hstart=int(h.x+0.5),hcount=int(h.y+0.5);float xcov=0.0,xwgt=0.0;
 for(int i=0;i<hcount;i++){int index=(v_segment_start+fetchIndex(hstart+i))*2;vec4 p12=fetchCurve(index)-v_point.xyxy;vec2 p3=fetchCurve(index+1).xy-v_point;
  if(max(max(p12.x,p12.z),p3.x)*pixelsPerUnit.x < -0.5)break;uint code=rootCode(p12.y,p12.w,p3.y);if(code!=0u){vec2 r=solveHorizontal(p12,p3)*pixelsPerUnit.x;
   if((code&1u)!=0u){xcov+=clamp(r.x+0.5,0.0,1.0);xwgt=max(xwgt,clamp(1.0-abs(r.x)*2.0,0.0,1.0));}
   if(code>1u){xcov-=clamp(r.y+0.5,0.0,1.0);xwgt=max(xwgt,clamp(1.0-abs(r.y)*2.0,0.0,1.0));}}}
 vec2 v=fetchBand(v_band_start.y+vband);int vstart=int(v.x+0.5),vcount=int(v.y+0.5);float ycov=0.0,ywgt=0.0;
 for(int i=0;i<vcount;i++){int index=(v_segment_start+fetchIndex(vstart+i))*2;vec4 p12=fetchCurve(index)-v_point.xyxy;vec2 p3=fetchCurve(index+1).xy-v_point;
  if(max(max(p12.y,p12.w),p3.y)*pixelsPerUnit.y < -0.5)break;uint code=rootCode(p12.x,p12.z,p3.x);if(code!=0u){vec2 r=solveVertical(p12,p3)*pixelsPerUnit.y;
   if((code&1u)!=0u){ycov-=clamp(r.x+0.5,0.0,1.0);ywgt=max(ywgt,clamp(1.0-abs(r.x)*2.0,0.0,1.0));}
   if(code>1u){ycov+=clamp(r.y+0.5,0.0,1.0);ywgt=max(ywgt,clamp(1.0-abs(r.y)*2.0,0.0,1.0));}}}
 float coverage=max(abs(xcov*xwgt+ycov*ywgt)/max(xwgt+ywgt,1.0/65536.0),min(abs(xcov),abs(ycov)));
 float alpha=clamp(coverage,0.0,1.0)*v_color.a;color=vec4(v_color.rgb*alpha,alpha);}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bands_partition_outline_work() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-fonts/DejaVuSans.ttf");
        let font = FontData::load(path, 0).unwrap();
        let glyph_id = font.face().glyph_index('O').unwrap().0;
        let store = BandStore::build(&font, [glyph_id]);
        let glyph = store.outline.glyphs[&glyph_id];
        assert!(store.bands.len() >= MIN_BANDS * 2);
        assert!(store.bands.iter().all(|band| {
            band.index_start >= 0.0
                && band.index_count >= 0.0
                && band.index_start as usize + band.index_count as usize <= store.indices.len()
        }));
        assert!(
            store
                .bands
                .iter()
                .any(|band| (band.index_count as usize) < glyph.segment_count),
            "at least one band should reject unrelated curves"
        );
    }

    #[test]
    fn rough_font_selects_more_bands() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-fonts/RubikDirt-Regular.ttf");
        let font = FontData::load(path, 0).unwrap();
        let ids = "ROUGH EDGES 08 @"
            .chars()
            .filter_map(|character| font.face().glyph_index(character).map(|id| id.0));
        let store = BandStore::build(&font, ids);
        assert!(store.maximum_axis_bands > MIN_BANDS);
        assert!(store.maximum_axis_bands <= MAX_BANDS);
    }
}
