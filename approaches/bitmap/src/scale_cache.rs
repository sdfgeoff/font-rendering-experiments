use std::{
    collections::HashMap,
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use fontdue::{Font, FontSettings};
use gl_timer::GpuTimer;
use glow::{HasContext as _, PixelUnpackData};
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

const SUPERSAMPLE: i32 = 4;
const MINIMUM_ATLAS_WIDTH: usize = 1024;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    glyph_id: u16,
    quarter_px: u32,
}

impl Key {
    fn new(glyph_id: u16, px: f32) -> Self {
        Self {
            glyph_id,
            quarter_px: (px.max(0.25) * 4.0).round() as u32,
        }
    }

    fn design_px(self) -> f32 {
        self.quarter_px as f32 * 0.25
    }
}

struct Raster {
    pixels: Vec<u8>,
    width: usize,
    height: usize,
    xmin: i32,
    ymin: i32,
}

#[derive(Clone, Copy)]
struct Placement {
    uv: [f32; 4],
    width: usize,
    height: usize,
    xmin: i32,
    ymin: i32,
    design_px: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    rect: [f32; 4],
    uv: [f32; 4],
    model: [f32; 16],
    color: [f32; 4],
}

pub struct ScaleCacheRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    texture: glow::Texture,
    rasters: HashMap<Key, Raster>,
    placements: HashMap<Key, Placement>,
    nominal_keys: HashMap<u16, Key>,
    instances: Vec<Instance>,
    units_per_em: f32,
    atlas_bytes: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl ScaleCacheRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        let (program, vao, instance_buffer, texture) = unsafe {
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
                    112,
                    location as i32 * 16,
                );
                gl.vertex_attrib_divisor(location, 1);
            }
            for column in 0..4 {
                let location = 2 + column;
                gl.enable_vertex_attrib_array(location);
                gl.vertex_attrib_pointer_f32(
                    location,
                    4,
                    glow::FLOAT,
                    false,
                    112,
                    32 + column as i32 * 16,
                );
                gl.vertex_attrib_divisor(location, 1);
            }
            gl.enable_vertex_attrib_array(6);
            gl.vertex_attrib_pointer_f32(6, 4, glow::FLOAT, false, 112, 96);
            gl.vertex_attrib_divisor(6, 1);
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
            (program, vao, buffer, texture)
        };
        let mut result = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            texture,
            rasters: HashMap::new(),
            placements: HashMap::new(),
            nominal_keys: HashMap::new(),
            instances: Vec::new(),
            units_per_em: f32::from(font.summary().units_per_em),
            atlas_bytes: 0,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
        };
        result.prepare(font, layout)?;
        Ok(result)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Scale-keyed raster cache",
            description: "4x box-prefiltered coverage cached at each requested quarter-pixel size",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font_data: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        let missing: Vec<_> = layout
            .glyphs
            .iter()
            .map(|glyph| Key::new(glyph.glyph_id, glyph.px))
            .filter(|key| !self.rasters.contains_key(key))
            .collect();
        if !missing.is_empty() {
            let font = Font::from_bytes(font_data.bytes(), FontSettings::default())
                .map_err(|error| anyhow::anyhow!(error))?;
            for key in missing {
                self.rasters
                    .entry(key)
                    .or_insert_with(|| rasterize(&font, key));
            }
            self.repack()?;
        }

        self.units_per_em = f32::from(font_data.summary().units_per_em);
        self.nominal_keys.clear();
        for glyph in &layout.glyphs {
            let key = Key::new(glyph.glyph_id, glyph.px);
            self.nominal_keys.entry(glyph.glyph_id).or_insert(key);
        }
        self.update_scene(&layout_scene(font_data, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        for glyph in &scene.glyphs {
            let Some(key) = self.nominal_keys.get(&glyph.glyph_id) else {
                continue;
            };
            let placement = self.placements[key];
            if placement.width == 0 || placement.height == 0 {
                continue;
            }
            let scale = self.units_per_em / placement.design_px;
            self.instances.push(Instance {
                rect: [
                    placement.xmin as f32 * scale,
                    (placement.ymin + placement.height as i32) as f32 * scale,
                    placement.width as f32 * scale,
                    -(placement.height as f32) * scale,
                ],
                uv: placement.uv,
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
            "scale-keyed alpha atlas",
            self.atlas_bytes,
        );
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "scale-keyed instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    fn repack(&mut self) -> Result<()> {
        let maximum_width = self
            .rasters
            .values()
            .map(|raster| raster.width + 2)
            .max()
            .unwrap_or(2);
        let total_area: usize = self
            .rasters
            .values()
            .map(|raster| (raster.width + 2) * (raster.height + 2))
            .sum();
        let square_width = (total_area as f64).sqrt().ceil() as usize;
        let maximum_texture_size =
            unsafe { self.gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE).max(1) as usize };
        let width = MINIMUM_ATLAS_WIDTH
            .max(maximum_width.next_power_of_two())
            .max(square_width.next_power_of_two())
            .min(maximum_texture_size);
        if maximum_width > maximum_texture_size {
            bail!(
                "scale-cached glyph width {maximum_width} exceeds GL texture limit {maximum_texture_size}"
            );
        }
        let mut keys: Vec<_> = self.rasters.keys().copied().collect();
        keys.sort_unstable();
        let mut packed = Vec::with_capacity(keys.len());
        let mut x = 1;
        let mut y = 1;
        let mut row_height = 0;
        for key in keys {
            let raster = &self.rasters[&key];
            if x + raster.width + 1 > width {
                x = 1;
                y += row_height + 2;
                row_height = 0;
            }
            packed.push((key, x, y));
            x += raster.width + 2;
            row_height = row_height.max(raster.height);
        }
        let height = (y + row_height + 1).max(2).next_power_of_two();
        if height > maximum_texture_size {
            bail!(
                "scale cache requires {width}x{height}, exceeding GL texture limit {maximum_texture_size}"
            );
        }
        let mut pixels = vec![0; width * height];
        self.placements.clear();
        for (key, glyph_x, glyph_y) in packed {
            let raster = &self.rasters[&key];
            for row in 0..raster.height {
                let source = row * raster.width;
                let destination = (glyph_y + row) * width + glyph_x;
                pixels[destination..destination + raster.width]
                    .copy_from_slice(&raster.pixels[source..source + raster.width]);
            }
            self.placements.insert(
                key,
                Placement {
                    uv: [
                        glyph_x as f32 / width as f32,
                        glyph_y as f32 / height as f32,
                        (glyph_x + raster.width) as f32 / width as f32,
                        (glyph_y + raster.height) as f32 / height as f32,
                    ],
                    width: raster.width,
                    height: raster.height,
                    xmin: raster.xmin,
                    ymin: raster.ymin,
                    design_px: key.design_px(),
                },
            );
        }
        unsafe {
            self.gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
            self.gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::R8 as i32,
                width as i32,
                height as i32,
                0,
                glow::RED,
                glow::UNSIGNED_BYTE,
                PixelUnpackData::Slice(Some(&pixels)),
            );
        }
        self.atlas_bytes = pixels.len();
        Ok(())
    }

    pub fn render(&self, viewport: [f32; 2]) -> FrameMetrics {
        self.render_frame(RenderFrame {
            camera: orthographic_camera([viewport[0].max(1.0) as u32, viewport[1].max(1.0) as u32]),
            viewport_px: [viewport[0].max(1.0) as u32, viewport[1].max(1.0) as u32],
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
            self.gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_atlas") {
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
            self.gl
                .draw_arrays_instanced(glow::TRIANGLES, 0, 6, self.instances.len() as i32);
        }
        timer.end();
        FrameMetrics {
            cpu_prepare: std::time::Duration::from_micros(self.prepare_micros as u64),
            cpu_submit: started.elapsed(),
            glyphs: self.instances.len(),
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

impl Renderer for ScaleCacheRenderer {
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

impl Drop for ScaleCacheRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.texture);
        }
    }
}

fn rasterize(font: &Font, key: Key) -> Raster {
    let (metrics, source) =
        font.rasterize_indexed(key.glyph_id, key.design_px() * SUPERSAMPLE as f32);
    if metrics.width == 0 || metrics.height == 0 {
        return Raster {
            pixels: Vec::new(),
            width: 0,
            height: 0,
            xmin: 0,
            ymin: 0,
        };
    }
    let high_xmin = metrics.xmin;
    let high_xmax = metrics.xmin + metrics.width as i32;
    let high_ymin = metrics.ymin;
    let high_ymax = metrics.ymin + metrics.height as i32;
    let xmin = high_xmin.div_euclid(SUPERSAMPLE);
    let xmax =
        high_xmax.div_euclid(SUPERSAMPLE) + i32::from(high_xmax.rem_euclid(SUPERSAMPLE) != 0);
    let ymin = high_ymin.div_euclid(SUPERSAMPLE);
    let ymax =
        high_ymax.div_euclid(SUPERSAMPLE) + i32::from(high_ymax.rem_euclid(SUPERSAMPLE) != 0);
    let width = (xmax - xmin) as usize;
    let height = (ymax - ymin) as usize;
    let mut pixels = vec![0; width * height];
    for y in 0..height {
        let output_top = (ymax - y as i32) * SUPERSAMPLE;
        for x in 0..width {
            let output_left = (xmin + x as i32) * SUPERSAMPLE;
            let mut sum = 0_u32;
            for sub_y in 0..SUPERSAMPLE {
                let source_y = high_ymax - output_top + sub_y;
                if !(0..metrics.height as i32).contains(&source_y) {
                    continue;
                }
                for sub_x in 0..SUPERSAMPLE {
                    let source_x = output_left - high_xmin + sub_x;
                    if (0..metrics.width as i32).contains(&source_x) {
                        sum += u32::from(
                            source[source_y as usize * metrics.width + source_x as usize],
                        );
                    }
                }
            }
            pixels[y * width + x] = ((sum + 8) / 16) as u8;
        }
    }
    Raster {
        pixels,
        width,
        height,
        xmin,
        ymin,
    }
}

unsafe fn create_program(gl: &glow::Context) -> Result<glow::Program> {
    const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_rect;layout(location=1) in vec4 i_uv;
layout(location=2) in mat4 i_model;layout(location=6) in vec4 i_color;
uniform mat4 u_view;uniform mat4 u_projection;out vec2 v_uv;out vec4 v_color;
const vec2 C[6]=vec2[6](vec2(0),vec2(1,0),vec2(1),vec2(0),vec2(1),vec2(0,1));
void main(){vec2 c=C[gl_VertexID],p=i_rect.xy+c*i_rect.zw;gl_Position=u_projection*u_view*i_model*vec4(p,0,1);v_uv=mix(i_uv.xy,i_uv.zw,c);v_color=i_color;}"#;
    const FRAGMENT: &str = r#"#version 330 core
in vec2 v_uv;in vec4 v_color;uniform sampler2D u_atlas;out vec4 color;void main(){float a=texture(u_atlas,v_uv).r*v_color.a;color=vec4(v_color.rgb*a,a);}"#;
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
                bail!("scale-cache shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("scale-cache shader link failed: {log}");
        }
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_keys_are_quarter_pixel_quantized() {
        assert_eq!(Key::new(7, 12.12), Key::new(7, 12.0));
        assert_ne!(Key::new(7, 12.2), Key::new(7, 12.0));
    }
}
