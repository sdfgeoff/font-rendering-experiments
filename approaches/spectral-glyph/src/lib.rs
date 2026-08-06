//! Compact Fourier representation with analytic pixel-footprint filtering.

use std::{
    collections::{HashMap, HashSet},
    f64::consts::PI,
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

const SOURCE_GRID: usize = 64;
const MAX_FREQUENCY: i32 = 6;
const MODE_COUNT: usize =
    MAX_FREQUENCY as usize + MAX_FREQUENCY as usize * (2 * MAX_FREQUENCY as usize + 1);
const COEFFICIENT_COUNT: usize = MODE_COUNT + 1;
const LEGENDRE_DEGREE: usize = 17;
const LEGENDRE_COEFFICIENT_COUNT: usize = (LEGENDRE_DEGREE + 1) * (LEGENDRE_DEGREE + 2) / 2;
const LEGENDRE_PACKED_TEXELS: usize = 50;
const LEGENDRE_SOURCE_GRID: usize = 48;
const _: () = assert!(LEGENDRE_SOURCE_GRID >= 2 * (LEGENDRE_DEGREE + 1));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Basis {
    Fourier,
    Legendre,
}

#[derive(Clone, Copy, Debug)]
struct SpectralGlyph {
    bounds: [f32; 4],
    row: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    bounds: [f32; 4],
    metadata: [f32; 4],
    model: [f32; 16],
    color: [f32; 4],
}

pub struct SpectralGlyphRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    coefficient_texture: glow::Texture,
    glyphs: HashMap<u16, SpectralGlyph>,
    built_glyphs: HashSet<u16>,
    coefficients: Vec<Vec<[f32; 2]>>,
    basis: Basis,
    coefficient_count: usize,
    instances: Vec<Instance>,
    texture_bytes: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl SpectralGlyphRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_with_basis(gl, font, layout, Basis::Fourier)
    }

    fn new_with_basis(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        basis: Basis,
    ) -> Result<Self> {
        let (program, vao, instance_buffer, coefficient_texture) = unsafe {
            let program = create_program(&gl, basis)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let instance_buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let coefficient_texture = gl.create_texture().map_err(anyhow::Error::msg)?;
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
            gl.bind_texture(glow::TEXTURE_2D, Some(coefficient_texture));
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
            (program, vao, instance_buffer, coefficient_texture)
        };
        let mut renderer = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            coefficient_texture,
            glyphs: HashMap::new(),
            built_glyphs: HashSet::new(),
            coefficients: Vec::new(),
            basis,
            coefficient_count: if basis == Basis::Fourier {
                COEFFICIENT_COUNT
            } else {
                LEGENDRE_COEFFICIENT_COUNT
            },
            instances: Vec::new(),
            texture_bytes: 0,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Spectral glyph",
            description: "Compact Fourier area coefficients with analytic footprint filtering",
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
            let padding = f64::from(font.summary().units_per_em) * 0.04;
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
                let row = self.coefficients.len();
                self.coefficients.push(match self.basis {
                    Basis::Fourier => build_coefficients(&area, rect).to_vec(),
                    Basis::Legendre => build_legendre_coefficients(&area, rect),
                });
                self.glyphs.insert(
                    glyph_id,
                    SpectralGlyph {
                        bounds: [
                            rect[0] as f32,
                            rect[1] as f32,
                            (rect[2] - rect[0]) as f32,
                            (rect[3] - rect[1]) as f32,
                        ],
                        row,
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
        let rows = self.coefficients.len().max(1);
        if self.basis == Basis::Legendre {
            let mut texels = vec![0.0_f32; LEGENDRE_PACKED_TEXELS * rows * 4];
            for (row, coefficients) in self.coefficients.iter().enumerate() {
                let mut coefficient_index = 0;
                let mut texel_index = row * LEGENDRE_PACKED_TEXELS;
                for degree_y in 0..=LEGENDRE_DEGREE {
                    let count = LEGENDRE_DEGREE + 1 - degree_y;
                    for degree_x in 0..count {
                        texels[(texel_index + degree_x / 4) * 4 + degree_x % 4] =
                            coefficients[coefficient_index][0];
                        coefficient_index += 1;
                    }
                    texel_index += count.div_ceil(4);
                }
            }
            unsafe {
                self.gl
                    .bind_texture(glow::TEXTURE_2D, Some(self.coefficient_texture));
                self.gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                self.gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RGBA16F as i32,
                    LEGENDRE_PACKED_TEXELS as i32,
                    rows as i32,
                    0,
                    glow::RGBA,
                    glow::FLOAT,
                    PixelUnpackData::Slice(Some(bytemuck::cast_slice(&texels))),
                );
            }
            self.texture_bytes = texels.len() * size_of::<u16>();
        } else {
            let mut texels = vec![0.0_f32; self.coefficient_count * rows * 2];
            for (row, coefficients) in self.coefficients.iter().enumerate() {
                for (column, coefficient) in coefficients.iter().enumerate() {
                    let target = (row * self.coefficient_count + column) * 2;
                    texels[target..target + 2].copy_from_slice(coefficient);
                }
            }
            unsafe {
                self.gl
                    .bind_texture(glow::TEXTURE_2D, Some(self.coefficient_texture));
                self.gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                self.gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RG32F as i32,
                    self.coefficient_count as i32,
                    rows as i32,
                    0,
                    glow::RG,
                    glow::FLOAT,
                    PixelUnpackData::Slice(Some(bytemuck::cast_slice(&texels))),
                );
            }
            self.texture_bytes = texels.len() * size_of::<f32>();
        }
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        self.instances.reserve(scene.glyphs.len());
        for glyph in &scene.glyphs {
            let Some(spectral) = self.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            self.instances.push(Instance {
                bounds: spectral.bounds,
                metadata: [spectral.row as f32, 0.0, 0.0, 0.0],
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
            "spectral coefficient texture",
            self.texture_bytes,
        );
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "spectral glyph instances",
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
            self.gl.active_texture(glow::TEXTURE0);
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.coefficient_texture));
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_coefficients") {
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
            gpu_elapsed: timer.latest(),
            glyphs: self.instances.len(),
            draw_calls: u32::from(!self.instances.is_empty()),
            triangles: self.instances.len() * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
        }
    }
}

impl Renderer for SpectralGlyphRenderer {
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

impl Drop for SpectralGlyphRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.coefficient_texture);
        }
    }
}

/// Real shifted-Legendre occupancy expansion with analytic box integration.
pub struct LegendreGlyphRenderer(SpectralGlyphRenderer);

impl LegendreGlyphRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(SpectralGlyphRenderer::new_with_basis(
            gl,
            font,
            layout,
            Basis::Legendre,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Legendre glyph",
            description: "Real polynomial occupancy moments with closed-form box integration",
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

impl Renderer for LegendreGlyphRenderer {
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

fn modes() -> impl Iterator<Item = (i32, i32)> {
    (1..=MAX_FREQUENCY).map(|kx| (kx, 0)).chain(
        (1..=MAX_FREQUENCY).flat_map(|ky| (-MAX_FREQUENCY..=MAX_FREQUENCY).map(move |kx| (kx, ky))),
    )
}

fn sinc(value: f64) -> f64 {
    if value.abs() < 1.0e-12 {
        1.0
    } else {
        (PI * value).sin() / (PI * value)
    }
}

fn build_coefficients(area: &GlyphArea, rect: [f64; 4]) -> [[f32; 2]; COEFFICIENT_COUNT] {
    let width = rect[2] - rect[0];
    let height = rect[3] - rect[1];
    let cell_area = width * height / (SOURCE_GRID * SOURCE_GRID) as f64;
    let mut coverage = vec![0.0; SOURCE_GRID * SOURCE_GRID];
    for y in 0..SOURCE_GRID {
        for x in 0..SOURCE_GRID {
            let bounds = [
                rect[0] + width * x as f64 / SOURCE_GRID as f64,
                rect[1] + height * y as f64 / SOURCE_GRID as f64,
                rect[0] + width * (x + 1) as f64 / SOURCE_GRID as f64,
                rect[1] + height * (y + 1) as f64 / SOURCE_GRID as f64,
            ];
            coverage[y * SOURCE_GRID + x] = area.covered_area(bounds) / cell_area;
        }
    }

    let mut coefficients = [[0.0; 2]; COEFFICIENT_COUNT];
    coefficients[0][0] = (coverage.iter().sum::<f64>() / (SOURCE_GRID * SOURCE_GRID) as f64) as f32;

    // This separable transform is algebraically identical to the direct 2D
    // sum, while reducing O(modes*N²) work to O(K*N² + modes*N).
    let y_roots: Vec<Vec<[f64; 2]>> = (0..=MAX_FREQUENCY).map(frequency_roots).collect();
    let x_roots: Vec<Vec<[f64; 2]>> = (-MAX_FREQUENCY..=MAX_FREQUENCY)
        .map(frequency_roots)
        .collect();
    let mut rows = vec![[0.0_f64; 2]; (MAX_FREQUENCY as usize + 1) * SOURCE_GRID];
    for ky in 0..=MAX_FREQUENCY as usize {
        for x in 0..SOURCE_GRID {
            let mut value = [0.0, 0.0];
            for y in 0..SOURCE_GRID {
                let sample = coverage[y * SOURCE_GRID + x];
                value[0] += sample * y_roots[ky][y][0];
                value[1] += sample * y_roots[ky][y][1];
            }
            rows[ky * SOURCE_GRID + x] = value;
        }
    }
    for (index, (kx, ky)) in modes().enumerate() {
        let cell_filter =
            sinc(kx as f64 / SOURCE_GRID as f64) * sinc(ky as f64 / SOURCE_GRID as f64);
        let mut real = 0.0;
        let mut imaginary = 0.0;
        let roots = &x_roots[(kx + MAX_FREQUENCY) as usize];
        for x in 0..SOURCE_GRID {
            let vertical = rows[ky as usize * SOURCE_GRID + x];
            real += vertical[0] * roots[x][0] - vertical[1] * roots[x][1];
            imaginary += vertical[0] * roots[x][1] + vertical[1] * roots[x][0];
        }
        let scale = cell_filter / (SOURCE_GRID * SOURCE_GRID) as f64;
        coefficients[index + 1] = [(real * scale) as f32, (imaginary * scale) as f32];
    }
    coefficients
}

fn shifted_legendre_values(x: f64) -> [f64; LEGENDRE_DEGREE + 2] {
    let mut values = [0.0; LEGENDRE_DEGREE + 2];
    let t = 2.0 * x - 1.0;
    values[0] = 1.0;
    values[1] = t;
    for degree in 1..=LEGENDRE_DEGREE {
        values[degree + 1] = ((2 * degree + 1) as f64 * t * values[degree]
            - degree as f64 * values[degree - 1])
            / (degree + 1) as f64;
    }
    values
}

fn shifted_legendre_integrals(lo: f64, hi: f64) -> [f64; LEGENDRE_DEGREE + 1] {
    let at_lo = shifted_legendre_values(lo);
    let at_hi = shifted_legendre_values(hi);
    let mut integrals = [0.0; LEGENDRE_DEGREE + 1];
    integrals[0] = hi - lo;
    for degree in 1..=LEGENDRE_DEGREE {
        integrals[degree] = (at_hi[degree + 1] - at_hi[degree - 1] - at_lo[degree + 1]
            + at_lo[degree - 1])
            / (2 * (2 * degree + 1)) as f64;
    }
    integrals
}

fn build_legendre_coefficients(area: &GlyphArea, rect: [f64; 4]) -> Vec<[f32; 2]> {
    let width = rect[2] - rect[0];
    let height = rect[3] - rect[1];
    let cell_area = width * height / (LEGENDRE_SOURCE_GRID * LEGENDRE_SOURCE_GRID) as f64;
    let mut coverage = vec![0.0; LEGENDRE_SOURCE_GRID * LEGENDRE_SOURCE_GRID];
    for y in 0..LEGENDRE_SOURCE_GRID {
        for x in 0..LEGENDRE_SOURCE_GRID {
            let bounds = [
                rect[0] + width * x as f64 / LEGENDRE_SOURCE_GRID as f64,
                rect[1] + height * y as f64 / LEGENDRE_SOURCE_GRID as f64,
                rect[0] + width * (x + 1) as f64 / LEGENDRE_SOURCE_GRID as f64,
                rect[1] + height * (y + 1) as f64 / LEGENDRE_SOURCE_GRID as f64,
            ];
            coverage[y * LEGENDRE_SOURCE_GRID + x] = area.covered_area(bounds) / cell_area;
        }
    }
    let cell_integrals: Vec<_> = (0..LEGENDRE_SOURCE_GRID)
        .map(|cell| {
            shifted_legendre_integrals(
                cell as f64 / LEGENDRE_SOURCE_GRID as f64,
                (cell + 1) as f64 / LEGENDRE_SOURCE_GRID as f64,
            )
        })
        .collect();
    let mut vertical = vec![0.0_f64; (LEGENDRE_DEGREE + 1) * LEGENDRE_SOURCE_GRID];
    for degree_y in 0..=LEGENDRE_DEGREE {
        for x in 0..LEGENDRE_SOURCE_GRID {
            vertical[degree_y * LEGENDRE_SOURCE_GRID + x] = (0..LEGENDRE_SOURCE_GRID)
                .map(|y| coverage[y * LEGENDRE_SOURCE_GRID + x] * cell_integrals[y][degree_y])
                .sum();
        }
    }
    let mut coefficients = vec![[0.0_f32; 2]; LEGENDRE_COEFFICIENT_COUNT];
    let mut coefficient_index = 0;
    for degree_y in 0..=LEGENDRE_DEGREE {
        for (degree_x, _) in cell_integrals
            .iter()
            .enumerate()
            .take(LEGENDRE_DEGREE + 1 - degree_y)
        {
            let projection: f64 = (0..LEGENDRE_SOURCE_GRID)
                .map(|x| {
                    vertical[degree_y * LEGENDRE_SOURCE_GRID + x] * cell_integrals[x][degree_x]
                })
                .sum();
            coefficients[coefficient_index][0] =
                (projection * (2 * degree_x + 1) as f64 * (2 * degree_y + 1) as f64) as f32;
            coefficient_index += 1;
        }
    }
    coefficients
}

fn frequency_roots(frequency: i32) -> Vec<[f64; 2]> {
    (0..SOURCE_GRID)
        .map(|coordinate| {
            let phase =
                -2.0 * PI * frequency as f64 * (coordinate as f64 + 0.5) / SOURCE_GRID as f64;
            [phase.cos(), phase.sin()]
        })
        .collect()
}

const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_bounds;
layout(location=1) in vec4 i_metadata;
layout(location=2) in vec4 i_model0;
layout(location=3) in vec4 i_model1;
layout(location=4) in vec4 i_model2;
layout(location=5) in vec4 i_model3;
layout(location=6) in vec4 i_color;
uniform mat4 u_view;
uniform mat4 u_projection;
out vec2 v_uv;
out vec4 v_color;
flat out int v_row;
const vec2 CORNERS[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
void main(){
    vec2 corner=CORNERS[gl_VertexID];
    vec2 point=i_bounds.xy+corner*i_bounds.zw;
    mat4 model=mat4(i_model0,i_model1,i_model2,i_model3);
    gl_Position=u_projection*u_view*model*vec4(point,0.0,1.0);
    v_uv=corner;v_color=i_color;v_row=int(i_metadata.x+0.5);
}"#;

const FRAGMENT: &str = r#"#version 330 core
uniform sampler2D u_coefficients;
in vec2 v_uv;
in vec4 v_color;
flat in int v_row;
out vec4 color;
const int MAX_FREQUENCY=6;
const int MODE_COUNT=84;
const float PI=3.14159265358979323846;
float sincPi(float x){
    float a=PI*x;
    return abs(a)<1e-5?1.0:sin(a)/a;
}
ivec2 frequency(int index){
    if(index<MAX_FREQUENCY)return ivec2(index+1,0);
    int value=index-MAX_FREQUENCY;
    return ivec2(value%(2*MAX_FREQUENCY+1)-MAX_FREQUENCY,value/(2*MAX_FREQUENCY+1)+1);
}
void main(){
    vec2 dx=dFdx(v_uv),dy=dFdy(v_uv);
    float alpha=texelFetch(u_coefficients,ivec2(0,v_row),0).x;
    for(int index=0;index<MODE_COUNT;index++){
        vec2 wave=vec2(frequency(index));
        vec2 coefficient=texelFetch(u_coefficients,ivec2(index+1,v_row),0).xy;
        float footprint=sincPi(dot(wave,dx))*sincPi(dot(wave,dy));
        float phase=2.0*PI*dot(wave,v_uv);
        alpha+=2.0*footprint*(coefficient.x*cos(phase)-coefficient.y*sin(phase));
    }
    alpha=clamp(alpha,0.0,1.0)*v_color.a;
    color=vec4(v_color.rgb*alpha,alpha);
}"#;

const LEGENDRE_FRAGMENT: &str = r#"#version 330 core
uniform sampler2D u_coefficients;
in vec2 v_uv;
in vec4 v_color;
flat in int v_row;
out vec4 color;
const int DEGREE=17;
void legendre(float x,out float values[19]){
    float t=2.0*x-1.0;values[0]=1.0;values[1]=t;
    for(int n=1;n<=DEGREE;n++)values[n+1]=(float(2*n+1)*t*values[n]-float(n)*values[n-1])/float(n+1);
}
void averagedBasis(float lo,float hi,float fullExtent,out float values[18]){
    float atLo[19],atHi[19];legendre(lo,atLo);legendre(hi,atHi);
    float denominator=max(fullExtent,1e-9);values[0]=(hi-lo)/denominator;
    for(int n=1;n<=DEGREE;n++)values[n]=(atHi[n+1]-atHi[n-1]-atLo[n+1]+atLo[n-1])/(2.0*float(2*n+1)*denominator);
}
void main(){
    vec2 footprint=abs(dFdx(v_uv))+abs(dFdy(v_uv));
    vec2 lo=max(v_uv-0.5*footprint,vec2(0.0)),hi=min(v_uv+0.5*footprint,vec2(1.0));
    float bx[18],by[18];averagedBasis(lo.x,hi.x,footprint.x,bx);averagedBasis(lo.y,hi.y,footprint.y,by);
    float alpha=0.0;int offset=0;
    for(int y=0;y<=DEGREE;y++){
        int count=DEGREE+1-y,groups=(count+3)/4;float horizontal=0.0;
        for(int group=0;group<5;group++){if(group>=groups)break;int base=group*4;
            vec4 weights=vec4(bx[base],base+1<count?bx[base+1]:0.0,base+2<count?bx[base+2]:0.0,base+3<count?bx[base+3]:0.0);
            horizontal+=dot(texelFetch(u_coefficients,ivec2(offset+group,v_row),0),weights);
        }
        alpha+=horizontal*by[y];offset+=groups;
    }
    alpha=clamp(alpha,0.0,1.0)*v_color.a;color=vec4(v_color.rgb*alpha,alpha);
}"#;

unsafe fn create_program(gl: &glow::Context, basis: Basis) -> Result<glow::Program> {
    unsafe {
        let fragment = if basis == Basis::Fourier {
            FRAGMENT
        } else {
            LEGENDRE_FRAGMENT
        };
        let program = gl.create_program().map_err(anyhow::Error::msg)?;
        for (kind, source) in [
            (glow::VERTEX_SHADER, VERTEX),
            (glow::FRAGMENT_SHADER, fragment),
        ] {
            let shader = gl.create_shader(kind).map_err(anyhow::Error::msg)?;
            gl.shader_source(shader, source);
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                let log = gl.get_shader_info_log(shader);
                gl.delete_shader(shader);
                gl.delete_program(program);
                bail!("global-basis glyph shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("global-basis glyph shader link failed: {log}");
        }
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use analytic_outline::Segment;

    #[test]
    fn half_plane_mode_count_matches_shader() {
        let values: Vec<_> = modes().collect();
        assert_eq!(values.len(), MODE_COUNT);
        assert!(values.iter().all(|&(kx, ky)| ky > 0 || kx > 0));
        assert!(values.contains(&(-MAX_FREQUENCY, MAX_FREQUENCY)));
        assert!(values.contains(&(MAX_FREQUENCY, MAX_FREQUENCY)));
    }

    #[test]
    fn sinc_is_well_behaved_at_origin_and_integer() {
        assert_eq!(sinc(0.0), 1.0);
        assert!(sinc(1.0).abs() < 1.0e-12);
    }

    #[test]
    fn coefficients_reproduce_an_aligned_rectangle_integral() {
        let area = GlyphArea::from_segments(&[
            Segment::line([0.25, 0.25], [0.75, 0.25]),
            Segment::line([0.75, 0.25], [0.75, 0.75]),
            Segment::line([0.75, 0.75], [0.25, 0.75]),
            Segment::line([0.25, 0.75], [0.25, 0.25]),
        ]);
        let coefficients = build_coefficients(&area, [0.0, 0.0, 1.0, 1.0]);
        assert!((coefficients[0][0] - 0.25).abs() < 1.0e-6);
        assert!((coefficients[1][0] + 1.0 / (2.0 * std::f32::consts::PI)).abs() < 1.0e-5);
        assert!(coefficients[1][1].abs() < 1.0e-6);
    }

    #[test]
    fn shifted_legendre_projection_preserves_constant_occupancy() {
        let area = GlyphArea::from_segments(&[
            Segment::line([0.0, 0.0], [1.0, 0.0]),
            Segment::line([1.0, 0.0], [1.0, 1.0]),
            Segment::line([1.0, 1.0], [0.0, 1.0]),
            Segment::line([0.0, 1.0], [0.0, 0.0]),
        ]);
        let coefficients = build_legendre_coefficients(&area, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(coefficients.len(), LEGENDRE_COEFFICIENT_COUNT);
        assert!((coefficients[0][0] - 1.0).abs() < 1.0e-6);
        assert!(
            coefficients[1..]
                .iter()
                .all(|coefficient| coefficient[0].abs() < 1.0e-5)
        );
    }

    #[test]
    fn triangular_legendre_rows_fit_the_packed_texture() {
        let coefficients: usize = (0..=LEGENDRE_DEGREE)
            .map(|degree_y| LEGENDRE_DEGREE + 1 - degree_y)
            .sum();
        let texels: usize = (0..=LEGENDRE_DEGREE)
            .map(|degree_y| (LEGENDRE_DEGREE + 1 - degree_y).div_ceil(4))
            .sum();
        assert_eq!(coefficients, LEGENDRE_COEFFICIENT_COUNT);
        assert_eq!(texels, LEGENDRE_PACKED_TEXELS);
    }

    #[test]
    fn shifted_legendre_antiderivative_integrates_linear_mode() {
        let integrals = shifted_legendre_integrals(0.25, 0.75);
        assert!((integrals[0] - 0.5).abs() < 1.0e-12);
        assert!(integrals[1].abs() < 1.0e-12);
    }
}
