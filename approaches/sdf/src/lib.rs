//! Single-channel signed-distance-field atlas baseline.
//!
//! TTF glyphs are rasterized at a fixed design size, converted with an exact
//! Euclidean distance transform, and shaded using screen-space derivatives.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use fontdue::{Font, FontSettings, Metrics};
use gl_timer::GpuTimer;
use glow::{HasContext, PixelUnpackData};
use text_render_core::{
    FontData, FrameMetrics, Layout, RendererInfo, ResourceKind, ResourceLedger,
};

const DESIGN_PX: f32 = 64.0;
const SPREAD: usize = 8;
const ATLAS_WIDTH: usize = 1024;
const INF: f32 = 1.0e20;

#[derive(Clone, Copy)]
struct AtlasGlyph {
    metrics: Metrics,
    uv: [f32; 4],
}

struct Atlas {
    pixels: Vec<u8>,
    width: usize,
    height: usize,
    glyphs: HashMap<u16, AtlasGlyph>,
}

struct FieldGlyph {
    id: u16,
    metrics: Metrics,
    pixels: Vec<u8>,
    width: usize,
    height: usize,
    x: usize,
    y: usize,
}

impl Atlas {
    fn build(font_data: &FontData, glyph_ids: impl IntoIterator<Item = u16>) -> Result<Self> {
        let font = Font::from_bytes(font_data.bytes(), FontSettings::default())
            .map_err(|error| anyhow::anyhow!(error))?;
        let mut unique: Vec<u16> = glyph_ids.into_iter().collect();
        unique.sort_unstable();
        unique.dedup();
        let mut fields = Vec::with_capacity(unique.len());
        let mut x = 1;
        let mut y = 1;
        let mut row_height = 0;
        for id in unique {
            let (metrics, coverage) = font.rasterize_indexed(id, DESIGN_PX);
            let width = metrics.width + SPREAD * 2;
            let height = metrics.height + SPREAD * 2;
            if width + 2 > ATLAS_WIDTH {
                bail!("glyph {id} is wider than the SDF atlas");
            }
            if x + width + 1 > ATLAS_WIDTH {
                x = 1;
                y += row_height + 2;
                row_height = 0;
            }
            let pixels = make_sdf(&coverage, metrics.width, metrics.height, SPREAD);
            fields.push(FieldGlyph {
                id,
                metrics,
                pixels,
                width,
                height,
                x,
                y,
            });
            x += width + 2;
            row_height = row_height.max(height);
        }
        let height = (y + row_height + 1).max(2).next_power_of_two();
        let mut pixels = vec![0; ATLAS_WIDTH * height];
        let mut glyphs = HashMap::with_capacity(fields.len());
        for field in fields {
            for row in 0..field.height {
                let source = row * field.width;
                let destination = (field.y + row) * ATLAS_WIDTH + field.x;
                pixels[destination..destination + field.width]
                    .copy_from_slice(&field.pixels[source..source + field.width]);
            }
            glyphs.insert(
                field.id,
                AtlasGlyph {
                    metrics: field.metrics,
                    uv: [
                        field.x as f32 / ATLAS_WIDTH as f32,
                        field.y as f32 / height as f32,
                        (field.x + field.width) as f32 / ATLAS_WIDTH as f32,
                        (field.y + field.height) as f32 / height as f32,
                    ],
                },
            );
        }
        Ok(Self {
            pixels,
            width: ATLAS_WIDTH,
            height,
            glyphs,
        })
    }
}

fn make_sdf(coverage: &[u8], source_width: usize, source_height: usize, pad: usize) -> Vec<u8> {
    let width = source_width + pad * 2;
    let height = source_height + pad * 2;
    let mut inside = vec![false; width * height];
    for y in 0..source_height {
        for x in 0..source_width {
            inside[(y + pad) * width + x + pad] = coverage[y * source_width + x] >= 128;
        }
    }
    let distance_to_inside = distance_transform(&inside, width, height, true);
    let distance_to_outside = distance_transform(&inside, width, height, false);
    let scale = 127.0 / pad.max(1) as f32;
    inside
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let signed = distance_to_outside[index].sqrt() - distance_to_inside[index].sqrt();
            (128.0 + signed * scale).clamp(0.0, 255.0).round() as u8
        })
        .collect()
}

fn distance_transform(mask: &[bool], width: usize, height: usize, feature: bool) -> Vec<f32> {
    let mut intermediate = vec![0.0; width * height];
    let mut input = vec![0.0; width.max(height)];
    let mut output = vec![0.0; width.max(height)];
    for x in 0..width {
        for y in 0..height {
            input[y] = if mask[y * width + x] == feature {
                0.0
            } else {
                INF
            };
        }
        edt_1d(&input[..height], &mut output[..height]);
        for y in 0..height {
            intermediate[y * width + x] = output[y];
        }
    }
    let mut result = vec![0.0; width * height];
    for y in 0..height {
        input[..width].copy_from_slice(&intermediate[y * width..(y + 1) * width]);
        edt_1d(&input[..width], &mut output[..width]);
        result[y * width..(y + 1) * width].copy_from_slice(&output[..width]);
    }
    result
}

// Felzenszwalb and Huttenlocher's linear-time squared distance transform.
fn edt_1d(input: &[f32], output: &mut [f32]) {
    let length = input.len();
    if length == 0 {
        return;
    }
    let mut sites = vec![0usize; length];
    let mut boundaries = vec![0.0f32; length + 1];
    let mut k = 0usize;
    sites[0] = 0;
    boundaries[0] = -INF;
    boundaries[1] = INF;
    for q in 1..length {
        let mut intersection;
        loop {
            let site = sites[k];
            intersection = ((input[q] + (q * q) as f32) - (input[site] + (site * site) as f32))
                / (2.0 * (q - site) as f32);
            if intersection > boundaries[k] || k == 0 {
                break;
            }
            k -= 1;
        }
        k += 1;
        sites[k] = q;
        boundaries[k] = intersection;
        boundaries[k + 1] = INF;
    }
    k = 0;
    for (q, value) in output.iter_mut().enumerate().take(length) {
        while boundaries[k + 1] < q as f32 {
            k += 1;
        }
        let delta = q as f32 - sites[k] as f32;
        *value = delta * delta + input[sites[k]];
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    rect: [f32; 4],
    uv: [f32; 4],
}

pub struct SdfRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    buffer: glow::Buffer,
    texture: glow::Texture,
    atlas: Atlas,
    instances: Vec<Instance>,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl SdfRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let atlas = Atlas::build(font, layout.glyphs.iter().map(|glyph| glyph.glyph_id))?;
        let (program, vao, buffer, texture) = unsafe {
            let program = create_program(&gl)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let texture = gl.create_texture().map_err(anyhow::Error::msg)?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer));
            for location in 0..2 {
                gl.enable_vertex_attrib_array(location);
                gl.vertex_attrib_pointer_f32(
                    location,
                    4,
                    glow::FLOAT,
                    false,
                    32,
                    location as i32 * 16,
                );
                gl.vertex_attrib_divisor(location, 1);
            }
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::LINEAR as i32,
            );
            upload_atlas(&gl, &atlas);
            (program, vao, buffer, texture)
        };
        let timer = Mutex::new(GpuTimer::new(gl.clone()));
        let mut renderer = Self {
            gl,
            program,
            vao,
            buffer,
            texture,
            atlas,
            instances: Vec::new(),
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
            timer,
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "SDF atlas",
            description: "64 px single-channel distance fields with derivative AA",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        if layout
            .glyphs
            .iter()
            .any(|glyph| !self.atlas.glyphs.contains_key(&glyph.glyph_id))
        {
            self.atlas = Atlas::build(font, layout.glyphs.iter().map(|glyph| glyph.glyph_id))?;
            unsafe {
                self.gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
                upload_atlas(&self.gl, &self.atlas);
            }
        }
        self.instances.clear();
        for glyph in &layout.glyphs {
            let Some(atlas_glyph) = self.atlas.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            if atlas_glyph.metrics.width == 0 || atlas_glyph.metrics.height == 0 {
                continue;
            }
            let scale = glyph.px / DESIGN_PX;
            let padded_width = (atlas_glyph.metrics.width + SPREAD * 2) as f32 * scale;
            let padded_height = (atlas_glyph.metrics.height + SPREAD * 2) as f32 * scale;
            let x = glyph.x + (atlas_glyph.metrics.xmin - SPREAD as i32) as f32 * scale;
            let y = glyph.baseline_y
                - (atlas_glyph.metrics.ymin + atlas_glyph.metrics.height as i32 + SPREAD as i32)
                    as f32
                    * scale;
            self.instances.push(Instance {
                rect: [x, y, padded_width, padded_height],
                uv: atlas_glyph.uv,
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
            ResourceKind::Texture,
            "SDF R8 atlas",
            self.atlas.pixels.len(),
        );
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "SDF instances",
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
}

impl Drop for SdfRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.buffer);
            self.gl.delete_texture(self.texture);
        }
    }
}

unsafe fn upload_atlas(gl: &glow::Context, atlas: &Atlas) {
    unsafe {
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::R8 as i32,
            atlas.width as i32,
            atlas.height as i32,
            0,
            glow::RED,
            glow::UNSIGNED_BYTE,
            PixelUnpackData::Slice(Some(&atlas.pixels)),
        );
    }
}

unsafe fn create_program(gl: &glow::Context) -> Result<glow::Program> {
    const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_rect;
layout(location=1) in vec4 i_uv;
uniform vec2 u_viewport;
out vec2 v_uv;
const vec2 C[6] = vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
void main(){vec2 c=C[gl_VertexID];vec2 p=i_rect.xy+c*i_rect.zw;
gl_Position=vec4(p.x/u_viewport.x*2.0-1.0,1.0-p.y/u_viewport.y*2.0,0,1);v_uv=mix(i_uv.xy,i_uv.zw,c);}"#;
    const FRAGMENT: &str = r#"#version 330 core
in vec2 v_uv;out vec4 color;uniform sampler2D u_atlas;
void main(){float d=texture(u_atlas,v_uv).r;float width=max(fwidth(d),1.0/255.0);
float coverage=clamp((d-0.5)/width+0.5,0.0,1.0);color=vec4(vec3(0.92),coverage);}"#;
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
                bail!("SDF shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("SDF shader link failed: {log}");
        }
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_field_is_inside_positive() {
        let coverage = [0, 0, 0, 0, 255, 0, 0, 0, 0];
        let sdf = make_sdf(&coverage, 3, 3, 2);
        assert!(sdf[3 * 7 + 3] > 128);
        assert!(sdf[0] < 128);
    }

    #[test]
    fn squared_distance_transform_is_exact() {
        let mask = [false, false, true, false, false];
        let distances = distance_transform(&mask, 5, 1, true);
        assert_eq!(distances, [4.0, 1.0, 0.0, 1.0, 4.0]);
    }

    #[test]
    fn field_populates_the_complete_padded_extent() {
        let coverage = vec![255; 4 * 4];
        let sdf = make_sdf(&coverage, 4, 4, 3);
        assert_eq!(sdf.len(), 10 * 10);
        assert!(sdf[0] < 128, "outer padding must remain outside");
        assert!(sdf[5 * 10 + 5] > 128, "glyph interior must be inside");
        assert!(
            sdf.iter().any(|value| *value > 0 && *value < 255),
            "the field must contain a distance gradient"
        );
    }
}
