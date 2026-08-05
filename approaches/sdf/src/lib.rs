//! Single-channel signed-distance-field atlas baseline.
//!
//! Distances are measured directly against continuous TTF line and quadratic
//! outlines, stored in a single-channel floating-point atlas, and shaded using
//! screen-space derivatives.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
    time::Instant,
};

use analytic_outline::{OutlineStore, Segment};
use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use gl_timer::GpuTimer;
use glow::{HasContext, PixelUnpackData};
use half::f16;
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

const DESIGN_PX: f32 = 96.0;
const SPREAD: usize = 12;
const GUARD: usize = 2;
const ATLAS_WIDTH: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SdfVariant {
    Scalar,
    Cubic,
    CombinedSat,
    PackedSat,
}

#[derive(Clone, Copy)]
struct AtlasGlyph {
    /// Screen-oriented design-pixel rectangle: left, top, width, height.
    design_rect: [f32; 4],
    uv: [f32; 4],
}

struct Atlas {
    pixels: Vec<f32>,
    gradient_angles: Vec<f32>,
    width: usize,
    height: usize,
    glyphs: HashMap<u16, AtlasGlyph>,
    built_glyphs: HashSet<u16>,
}

struct FieldGlyph {
    id: u16,
    design_rect: [f32; 4],
    pixels: Vec<f32>,
    gradient_angles: Vec<f32>,
    width: usize,
    height: usize,
    x: usize,
    y: usize,
}

impl Atlas {
    fn build(font_data: &FontData, glyph_ids: impl IntoIterator<Item = u16>) -> Result<Self> {
        let mut unique: Vec<u16> = glyph_ids.into_iter().collect();
        unique.sort_unstable();
        unique.dedup();
        let built_glyphs = unique.iter().copied().collect();
        let outlines = OutlineStore::build(font_data, unique.iter().copied());
        let mut fields = Vec::with_capacity(unique.len());
        let mut x = 1;
        let mut y = 1;
        let mut row_height = 0;
        for id in unique {
            let Some(glyph) = outlines.glyphs.get(&id) else {
                continue;
            };
            if glyph.segment_count == 0 {
                continue;
            }
            let segments =
                &outlines.segments[glyph.segment_start..glyph.segment_start + glyph.segment_count];
            let field = make_outline_sdf(
                segments,
                glyph.bounds,
                f32::from(font_data.summary().units_per_em),
            );
            let width = field.width;
            let height = field.height;
            if width + 2 > ATLAS_WIDTH {
                bail!("glyph {id} is wider than the SDF atlas");
            }
            if x + width + 1 > ATLAS_WIDTH {
                x = 1;
                y += row_height + 2;
                row_height = 0;
            }
            fields.push(FieldGlyph {
                id,
                design_rect: field.design_rect,
                pixels: field.pixels,
                gradient_angles: field.gradient_angles,
                width,
                height,
                x,
                y,
            });
            x += width + 2;
            row_height = row_height.max(height);
        }
        let height = (y + row_height + 1).max(2).next_power_of_two();
        let mut pixels = vec![0.0; ATLAS_WIDTH * height];
        let mut gradient_angles = vec![0.5; ATLAS_WIDTH * height];
        let mut glyphs = HashMap::with_capacity(fields.len());
        for field in fields {
            for row in 0..field.height {
                let source = row * field.width;
                let destination = (field.y + row) * ATLAS_WIDTH + field.x;
                pixels[destination..destination + field.width]
                    .copy_from_slice(&field.pixels[source..source + field.width]);
                gradient_angles[destination..destination + field.width]
                    .copy_from_slice(&field.gradient_angles[source..source + field.width]);
            }
            glyphs.insert(
                field.id,
                AtlasGlyph {
                    design_rect: field.design_rect,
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
            gradient_angles,
            width: ATLAS_WIDTH,
            height,
            glyphs,
            built_glyphs,
        })
    }
}

struct OutlineField {
    pixels: Vec<f32>,
    gradient_angles: Vec<f32>,
    width: usize,
    height: usize,
    design_rect: [f32; 4],
}

#[derive(Clone, Copy)]
struct DesignSegment {
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    bounds: [f64; 4],
    quadratic: bool,
}

struct DistanceGrid {
    left: f64,
    bottom: f64,
    cell_size: f64,
    columns: usize,
    rows: usize,
    bins: Vec<Vec<usize>>,
}

impl DistanceGrid {
    fn build(
        segments: &[DesignSegment],
        left: f64,
        bottom: f64,
        width: usize,
        height: usize,
    ) -> Self {
        let cell_size = SPREAD as f64;
        let columns = width.div_ceil(SPREAD).max(1);
        let rows = height.div_ceil(SPREAD).max(1);
        let mut bins = vec![Vec::new(); columns * rows];
        for (index, segment) in segments.iter().enumerate() {
            let min_x = (((segment.bounds[0] - SPREAD as f64 - left) / cell_size).floor() as isize)
                .clamp(0, columns as isize - 1) as usize;
            let max_x = (((segment.bounds[2] + SPREAD as f64 - left) / cell_size).floor() as isize)
                .clamp(0, columns as isize - 1) as usize;
            let min_y = (((segment.bounds[1] - SPREAD as f64 - bottom) / cell_size).floor()
                as isize)
                .clamp(0, rows as isize - 1) as usize;
            let max_y = (((segment.bounds[3] + SPREAD as f64 - bottom) / cell_size).floor()
                as isize)
                .clamp(0, rows as isize - 1) as usize;
            for row in min_y..=max_y {
                for column in min_x..=max_x {
                    bins[row * columns + column].push(index);
                }
            }
        }
        Self {
            left,
            bottom,
            cell_size,
            columns,
            rows,
            bins,
        }
    }

    fn candidates(&self, point: [f64; 2]) -> &[usize] {
        let column = (((point[0] - self.left) / self.cell_size).floor() as isize)
            .clamp(0, self.columns as isize - 1) as usize;
        let row = (((point[1] - self.bottom) / self.cell_size).floor() as isize)
            .clamp(0, self.rows as isize - 1) as usize;
        &self.bins[row * self.columns + column]
    }
}

fn make_outline_sdf(segments: &[Segment], bounds: [f32; 4], units_per_em: f32) -> OutlineField {
    let design_scale = DESIGN_PX / units_per_em;
    let padding = (SPREAD + GUARD) as f32;
    let left = (bounds[0] * design_scale).floor() - padding;
    let bottom = (bounds[1] * design_scale).floor() - padding;
    let right = ((bounds[0] + bounds[2]) * design_scale).ceil() + padding;
    let top = ((bounds[1] + bounds[3]) * design_scale).ceil() + padding;
    let width = (right - left) as usize;
    let height = (top - bottom) as usize;
    let design_segments: Vec<DesignSegment> = segments
        .iter()
        .map(|segment| {
            let p0 = scale_point(segment.p0(), design_scale);
            let p1 = scale_point(segment.control(), design_scale);
            let p2 = scale_point(segment.p2(), design_scale);
            DesignSegment {
                p0,
                p1,
                p2,
                bounds: [
                    p0[0].min(p1[0]).min(p2[0]),
                    p0[1].min(p1[1]).min(p2[1]),
                    p0[0].max(p1[0]).max(p2[0]),
                    p0[1].max(p1[1]).max(p2[1]),
                ],
                quadratic: segment.is_quadratic(),
            }
        })
        .collect();
    let grid = DistanceGrid::build(
        &design_segments,
        f64::from(left),
        f64::from(bottom),
        width,
        height,
    );
    let mut pixels = Vec::with_capacity(width * height);
    let mut gradient_angles = Vec::with_capacity(width * height);
    for y in 0..height {
        let sample_y = top as f64 - y as f64 - 0.5;
        let events = horizontal_crossing_events(sample_y, &design_segments);
        let mut winding: i32 = events.iter().map(|event| event.1).sum();
        let mut event_index = 0;
        for x in 0..width {
            if x < GUARD || x >= width - GUARD || y < GUARD || y >= height - GUARD {
                pixels.push(0.0);
                gradient_angles.push(0.5);
                continue;
            }
            let point = [left as f64 + x as f64 + 0.5, sample_y];
            while event_index < events.len() && events[event_index].0 <= point[0] {
                winding -= events[event_index].1;
                event_index += 1;
            }
            let (distance, delta) =
                unsigned_distance_delta(point, grid.candidates(point), &design_segments);
            let distance = distance.min(SPREAD as f64);
            let signed_distance = if winding == 0 { -distance } else { distance };
            pixels.push((0.5 + signed_distance as f32 / (2.0 * SPREAD as f32)).clamp(0.0, 1.0));
            let delta_length = length(delta);
            let direction = if delta_length <= 1.0e-12 || distance >= SPREAD as f64 {
                [1.0, 0.0]
            } else {
                let sign = if winding == 0 { -1.0 } else { 1.0 };
                [
                    sign * delta[0] / delta_length,
                    -sign * delta[1] / delta_length,
                ]
            };
            gradient_angles
                .push((direction[1].atan2(direction[0]) / std::f64::consts::TAU + 0.5) as f32);
        }
    }
    OutlineField {
        pixels,
        gradient_angles,
        width,
        height,
        design_rect: [left, -top, width as f32, height as f32],
    }
}

fn scale_point(point: [f32; 2], scale: f32) -> [f64; 2] {
    [
        f64::from(point[0]) * f64::from(scale),
        f64::from(point[1]) * f64::from(scale),
    ]
}

#[cfg(test)]
fn signed_distance(point: [f64; 2], segments: &[DesignSegment]) -> f64 {
    let mut winding = 0_i32;
    let mut distance = f64::INFINITY;
    for segment in segments {
        distance = distance.min(if segment.quadratic {
            quadratic_distance(point, segment.p0, segment.p1, segment.p2)
        } else {
            line_distance(point, segment.p0, segment.p2)
        });
        add_horizontal_crossings(point, *segment, &mut winding);
    }
    if winding == 0 { -distance } else { distance }
}

fn unsigned_distance_delta(
    point: [f64; 2],
    candidates: &[usize],
    segments: &[DesignSegment],
) -> (f64, [f64; 2]) {
    candidates
        .iter()
        .fold((SPREAD as f64, [SPREAD as f64, 0.0]), |best, index| {
            let segment = segments[*index];
            let delta = if segment.quadratic {
                quadratic_closest_delta(point, segment.p0, segment.p1, segment.p2)
            } else {
                line_closest_delta(point, segment.p0, segment.p2)
            };
            let distance = length(delta);
            if distance < best.0 {
                (distance, delta)
            } else {
                best
            }
        })
}

fn horizontal_crossing_events(y: f64, segments: &[DesignSegment]) -> Vec<(f64, i32)> {
    let mut events = Vec::new();
    for segment in segments {
        let a = segment.p0[1] - 2.0 * segment.p1[1] + segment.p2[1];
        let b = 2.0 * (segment.p1[1] - segment.p0[1]);
        let c = segment.p0[1] - y;
        for t in quadratic_real_roots(a, b, c).into_iter().flatten() {
            let derivative = 2.0 * (a * t + segment.p1[1] - segment.p0[1]);
            if crossing_uses_root(t, derivative) {
                let u = 1.0 - t;
                let x = u * u * segment.p0[0] + 2.0 * u * t * segment.p1[0] + t * t * segment.p2[0];
                if derivative.abs() > 1.0e-12 {
                    events.push((x, if derivative > 0.0 { 1 } else { -1 }));
                }
            }
        }
    }
    events.sort_by(|left, right| left.0.total_cmp(&right.0));
    events
}

fn crossing_uses_root(t: f64, derivative: f64) -> bool {
    const ENDPOINT_EPSILON: f64 = 1.0e-9;
    if t > ENDPOINT_EPSILON && t < 1.0 - ENDPOINT_EPSILON {
        return true;
    }
    if t.abs() <= ENDPOINT_EPSILON {
        return derivative > 0.0;
    }
    if (t - 1.0).abs() <= ENDPOINT_EPSILON {
        return derivative < 0.0;
    }
    false
}

#[cfg(test)]
fn line_distance(point: [f64; 2], p0: [f64; 2], p1: [f64; 2]) -> f64 {
    length(line_closest_delta(point, p0, p1))
}

fn line_closest_delta(point: [f64; 2], p0: [f64; 2], p1: [f64; 2]) -> [f64; 2] {
    let edge = sub(p1, p0);
    let denominator = dot(edge, edge);
    let t = if denominator > 1.0e-20 {
        (dot(sub(point, p0), edge) / denominator).clamp(0.0, 1.0)
    } else {
        0.0
    };
    sub(point, add(p0, mul(edge, t)))
}

#[cfg(test)]
fn quadratic_distance(point: [f64; 2], p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> f64 {
    length(quadratic_closest_delta(point, p0, p1, p2))
}

fn quadratic_closest_delta(point: [f64; 2], p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> [f64; 2] {
    let a = add(sub(p0, mul(p1, 2.0)), p2);
    let b = mul(sub(p1, p0), 2.0);
    let c = sub(p0, point);
    let roots = cubic_real_roots(
        2.0 * dot(a, a),
        3.0 * dot(a, b),
        dot(b, b) + 2.0 * dot(a, c),
        dot(b, c),
    );
    let mut best = sub(point, p0);
    let end = sub(point, p2);
    if length(end) < length(best) {
        best = end;
    }
    for t in roots.into_iter().flatten() {
        if (0.0..=1.0).contains(&t) {
            let delta = sub(point, add(add(mul(a, t * t), mul(b, t)), p0));
            if length(delta) < length(best) {
                best = delta;
            }
        }
    }
    best
}

#[cfg(test)]
fn add_horizontal_crossings(point: [f64; 2], segment: DesignSegment, winding: &mut i32) {
    let a = segment.p0[1] - 2.0 * segment.p1[1] + segment.p2[1];
    let b = 2.0 * (segment.p1[1] - segment.p0[1]);
    let c = segment.p0[1] - point[1];
    for t in quadratic_real_roots(a, b, c).into_iter().flatten() {
        let derivative = 2.0 * (a * t + segment.p1[1] - segment.p0[1]);
        if crossing_uses_root(t, derivative) {
            let u = 1.0 - t;
            let x = u * u * segment.p0[0] + 2.0 * u * t * segment.p1[0] + t * t * segment.p2[0];
            if x > point[0] && derivative.abs() > 1.0e-12 {
                *winding += if derivative > 0.0 { 1 } else { -1 };
            }
        }
    }
}

fn quadratic_real_roots(a: f64, b: f64, c: f64) -> [Option<f64>; 2] {
    if a.abs() < 1.0e-14 {
        return if b.abs() < 1.0e-14 {
            [None, None]
        } else {
            [Some(-c / b), None]
        };
    }
    let discriminant = b * b - 4.0 * a * c;
    if discriminant < 0.0 {
        return [None, None];
    }
    let root = discriminant.sqrt();
    [
        Some((-b - root) / (2.0 * a)),
        (discriminant > 1.0e-14).then_some((-b + root) / (2.0 * a)),
    ]
}

fn cubic_real_roots(a: f64, b: f64, c: f64, d: f64) -> [Option<f64>; 3] {
    if a.abs() < 1.0e-14 {
        let roots = quadratic_real_roots(b, c, d);
        return [roots[0], roots[1], None];
    }
    let b = b / a;
    let c = c / a;
    let d = d / a;
    let p = c - b * b / 3.0;
    let q = 2.0 * b * b * b / 27.0 - b * c / 3.0 + d;
    let discriminant = q * q / 4.0 + p * p * p / 27.0;
    if discriminant > 1.0e-14 {
        let root = discriminant.sqrt();
        return [
            Some((-q / 2.0 + root).cbrt() + (-q / 2.0 - root).cbrt() - b / 3.0),
            None,
            None,
        ];
    }
    if discriminant >= -1.0e-14 {
        let u = (-q / 2.0).cbrt();
        return [Some(2.0 * u - b / 3.0), Some(-u - b / 3.0), None];
    }
    let radius = 2.0 * (-p / 3.0).sqrt();
    let angle = ((3.0 * q / (2.0 * p)) * (-3.0 / p).sqrt())
        .clamp(-1.0, 1.0)
        .acos()
        / 3.0;
    [
        Some(radius * angle.cos() - b / 3.0),
        Some(radius * (angle - 2.0 * std::f64::consts::PI / 3.0).cos() - b / 3.0),
        Some(radius * (angle - 4.0 * std::f64::consts::PI / 3.0).cos() - b / 3.0),
    ]
}

fn add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn mul(point: [f64; 2], scalar: f64) -> [f64; 2] {
    [point[0] * scalar, point[1] * scalar]
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn length(point: [f64; 2]) -> f64 {
    dot(point, point).sqrt()
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    rect: [f32; 4],
    uv: [f32; 4],
    model: [f32; 16],
    color: [f32; 4],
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
    variant: SdfVariant,
    timer: Mutex<GpuTimer>,
    units_per_em: f32,
}

impl SdfRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_variant(gl, font, layout, SdfVariant::Scalar)
    }

    fn new_variant(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        variant: SdfVariant,
    ) -> Result<Self> {
        let mut atlas = Atlas::build(font, layout.glyphs.iter().map(|glyph| glyph.glyph_id))?;
        if variant == SdfVariant::Cubic {
            atlas.pixels = cubic_bspline_coefficients(&atlas.pixels, atlas.width, atlas.height);
        }
        let (program, vao, buffer, texture) = unsafe {
            let program = match variant {
                SdfVariant::Scalar => create_program(&gl)?,
                SdfVariant::Cubic => create_cubic_program(&gl)?,
                SdfVariant::CombinedSat => create_combined_sat_program(&gl)?,
                SdfVariant::PackedSat => create_packed_sat_program(&gl)?,
            };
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
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            configure_atlas_sampler(&gl, glow::LINEAR);
            upload_variant_atlas(&gl, &atlas, variant);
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
            variant,
            timer,
            units_per_em: f32::from(font.summary().units_per_em),
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "SDF atlas",
            description: "96 px continuous-outline R16F distance fields with derivative AA",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        if layout
            .glyphs
            .iter()
            .any(|glyph| !self.atlas.built_glyphs.contains(&glyph.glyph_id))
        {
            let glyph_ids = self
                .atlas
                .built_glyphs
                .iter()
                .copied()
                .chain(layout.glyphs.iter().map(|glyph| glyph.glyph_id));
            self.atlas = Atlas::build(font, glyph_ids)?;
            if self.variant == SdfVariant::Cubic {
                self.atlas.pixels = cubic_bspline_coefficients(
                    &self.atlas.pixels,
                    self.atlas.width,
                    self.atlas.height,
                );
            }
            unsafe {
                self.gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
                upload_variant_atlas(&self.gl, &self.atlas, self.variant);
            }
        }
        self.units_per_em = f32::from(font.summary().units_per_em);
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        for glyph in &scene.glyphs {
            let Some(atlas_glyph) = self.atlas.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            let design_to_units = self.units_per_em / DESIGN_PX;
            let design_rect = atlas_glyph.design_rect;
            self.instances.push(Instance {
                rect: [
                    design_rect[0] * design_to_units,
                    -design_rect[1] * design_to_units,
                    design_rect[2] * design_to_units,
                    -design_rect[3] * design_to_units,
                ],
                uv: atlas_glyph.uv,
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
        let (texture_texels, texture_bytes_per_texel) = match self.variant {
            SdfVariant::CombinedSat => (
                (2 * self.atlas.width + 1) * (self.atlas.height + 1),
                size_of::<f32>(),
            ),
            SdfVariant::PackedSat => (
                (self.atlas.width + 1) * (self.atlas.height + 1),
                3 * size_of::<u16>(),
            ),
            _ => (self.atlas.pixels.len(), size_of::<u16>()),
        };
        self.ledger.set(
            ResourceKind::Texture,
            match self.variant {
                SdfVariant::CombinedSat => "combined spatial SDF and SAT R32F atlas",
                SdfVariant::PackedSat => "packed SDF and split SAT RGB16F atlas",
                _ => "continuous-outline SDF R16F atlas",
            },
            texture_texels * texture_bytes_per_texel,
        );
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "SDF instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.render_frame(RenderFrame {
            camera: orthographic_camera([
                viewport_points[0].max(1.0) as u32,
                viewport_points[1].max(1.0) as u32,
            ]),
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
            self.gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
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
            draw_calls: 1,
            triangles: self.instances.len() * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
            gpu_elapsed: timer.latest(),
        }
    }

    pub fn gpu_bytes(&self) -> usize {
        self.ledger.gpu_bytes()
    }
}

/// Signed-distance atlas reconstructed with a cubic B-spline filter. This
/// keeps the scalar SDF's storage and draw topology while replacing its
/// bilinear magnification grid with a four-read smooth cubic reconstruction.
pub struct CubicSdfRenderer {
    inner: SdfRenderer,
}

impl CubicSdfRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: SdfRenderer::new_variant(gl, font, layout, SdfVariant::Cubic)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Cubic SDF",
            description: "R16F distance field with four-read cubic B-spline reconstruction",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.inner.prepare(font, layout)
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.inner.render(viewport_points)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.inner.update_scene(scene);
    }
    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.inner.render_frame(frame)
    }

    pub fn gpu_bytes(&self) -> usize {
        self.inner.gpu_bytes()
    }
}

/// A single two-channel atlas containing both continuous signed distance and
/// a summed-area table of coverage. The shader selects by source footprint.
pub struct SdfSatRenderer {
    inner: SdfRenderer,
}

impl SdfSatRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: SdfRenderer::new_variant(gl, font, layout, SdfVariant::CombinedSat)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "SDF + SAT atlas",
            description: "One RG32F atlas: SDF magnification and SAT minification",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.inner.prepare(font, layout)
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.inner.render(viewport_points)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.inner.update_scene(scene);
    }
    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.inner.render_frame(frame)
    }

    pub fn gpu_bytes(&self) -> usize {
        self.inner.gpu_bytes()
    }
}

/// Half-float packed variant with one SDF component and a high/low split SAT.
pub struct PackedSdfSatRenderer {
    inner: SdfRenderer,
}

impl PackedSdfSatRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: SdfRenderer::new_variant(gl, font, layout, SdfVariant::PackedSat)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Packed SDF + SAT",
            description: "RGB16F SDF plus high/low split coverage prefix table",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.inner.prepare(font, layout)
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.inner.render(viewport_points)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.inner.update_scene(scene);
    }
    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.inner.render_frame(frame)
    }

    pub fn gpu_bytes(&self) -> usize {
        self.inner.gpu_bytes()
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

/// Signed-distance atlas with an encoded per-texel analytic gradient. The
/// fragment shader evaluates a local Taylor plane instead of bilinearly
/// blending scalar distances.
pub struct GradientSdfRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    buffer: glow::Buffer,
    textures: [glow::Texture; 2],
    atlas: Atlas,
    angle_pixels: Vec<u8>,
    instances: Vec<Instance>,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
    units_per_em: f32,
}

impl GradientSdfRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_variant(gl, font, layout, false)
    }

    fn new_variant(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        curvature: bool,
    ) -> Result<Self> {
        let atlas = Atlas::build(font, layout.glyphs.iter().map(|glyph| glyph.glyph_id))?;
        let angle_pixels = angle_pixels(&atlas);
        let (program, vao, buffer, textures) = unsafe {
            let program = if curvature {
                create_curvature_program(&gl)?
            } else {
                create_gradient_program(&gl)?
            };
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let textures = [
                gl.create_texture().map_err(anyhow::Error::msg)?,
                gl.create_texture().map_err(anyhow::Error::msg)?,
            ];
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
            for texture in textures {
                gl.bind_texture(glow::TEXTURE_2D, Some(texture));
                configure_atlas_sampler(&gl, glow::NEAREST);
            }
            gl.bind_texture(glow::TEXTURE_2D, Some(textures[0]));
            upload_atlas(&gl, &atlas);
            gl.bind_texture(glow::TEXTURE_2D, Some(textures[1]));
            upload_angle_atlas(&gl, &atlas, &angle_pixels);
            (program, vao, buffer, textures)
        };
        let timer = Mutex::new(GpuTimer::new(gl.clone()));
        let mut renderer = Self {
            gl,
            program,
            vao,
            buffer,
            textures,
            atlas,
            angle_pixels,
            instances: Vec::new(),
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
            timer,
            units_per_em: f32::from(font.summary().units_per_em),
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Gradient SDF",
            description: "R16F distance + R8 curve-gradient Taylor reconstruction",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        let started = Instant::now();
        if layout
            .glyphs
            .iter()
            .any(|glyph| !self.atlas.built_glyphs.contains(&glyph.glyph_id))
        {
            let glyph_ids = self
                .atlas
                .built_glyphs
                .iter()
                .copied()
                .chain(layout.glyphs.iter().map(|glyph| glyph.glyph_id));
            self.atlas = Atlas::build(font, glyph_ids)?;
            self.angle_pixels = angle_pixels(&self.atlas);
            unsafe {
                self.gl
                    .bind_texture(glow::TEXTURE_2D, Some(self.textures[0]));
                upload_atlas(&self.gl, &self.atlas);
                self.gl
                    .bind_texture(glow::TEXTURE_2D, Some(self.textures[1]));
                upload_angle_atlas(&self.gl, &self.atlas, &self.angle_pixels);
            }
        }
        self.units_per_em = f32::from(font.summary().units_per_em);
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        for glyph in &scene.glyphs {
            let Some(atlas_glyph) = self.atlas.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            let design_to_units = self.units_per_em / DESIGN_PX;
            let design_rect = atlas_glyph.design_rect;
            self.instances.push(Instance {
                rect: [
                    design_rect[0] * design_to_units,
                    -design_rect[1] * design_to_units,
                    design_rect[2] * design_to_units,
                    -design_rect[3] * design_to_units,
                ],
                uv: atlas_glyph.uv,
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
            ResourceKind::Texture,
            "gradient SDF distance R16F",
            self.atlas.pixels.len() * size_of::<u16>(),
        );
        self.ledger.set(
            ResourceKind::Texture,
            "gradient direction R8",
            self.angle_pixels.len(),
        );
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "gradient SDF instances",
            self.instances.len() * size_of::<Instance>(),
        );
        self.prepare_micros = started.elapsed().as_micros();
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.render_frame(RenderFrame {
            camera: orthographic_camera([
                viewport_points[0].max(1.0) as u32,
                viewport_points[1].max(1.0) as u32,
            ]),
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
            for (name, unit) in [("u_distance", 0), ("u_angle", 1)] {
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

    pub fn gpu_bytes(&self) -> usize {
        self.ledger.gpu_bytes()
    }
}

/// Second-order distance reconstruction using the local Jacobian of the
/// analytic gradient direction field.
pub struct CurvatureSdfRenderer {
    inner: GradientSdfRenderer,
}

impl CurvatureSdfRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self {
            inner: GradientSdfRenderer::new_variant(gl, font, layout, true)?,
        })
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Curvature SDF",
            description: "Second-order Taylor distance from analytic gradient neighbors",
            resolution_independent: false,
        }
    }

    pub fn prepare(&mut self, font: &FontData, layout: &Layout) -> Result<()> {
        self.inner.prepare(font, layout)
    }

    pub fn render(&self, viewport_points: [f32; 2]) -> FrameMetrics {
        self.inner.render(viewport_points)
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        self.inner.update_scene(scene);
    }
    pub fn render_frame(&self, frame: RenderFrame) -> FrameMetrics {
        self.inner.render_frame(frame)
    }

    pub fn gpu_bytes(&self) -> usize {
        self.inner.gpu_bytes()
    }
}

impl Drop for GradientSdfRenderer {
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

macro_rules! impl_scene_renderer {
    ($type:ty) => {
        impl Renderer for $type {
            fn info(&self) -> RendererInfo {
                <$type>::info()
            }
            fn update_scene(&mut self, scene: &GlyphScene) {
                <$type>::update_scene(self, scene);
            }
            fn render(&mut self, frame: RenderFrame) -> FrameMetrics {
                <$type>::render_frame(self, frame)
            }
        }
    };
}

impl_scene_renderer!(SdfRenderer);
impl_scene_renderer!(CubicSdfRenderer);
impl_scene_renderer!(SdfSatRenderer);
impl_scene_renderer!(PackedSdfSatRenderer);
impl_scene_renderer!(GradientSdfRenderer);
impl_scene_renderer!(CurvatureSdfRenderer);

fn angle_pixels(atlas: &Atlas) -> Vec<u8> {
    atlas
        .gradient_angles
        .iter()
        .map(|angle| (angle * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect()
}

fn cubic_bspline_coefficients(samples: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut coefficients = samples.to_vec();
    for row in coefficients.chunks_exact_mut(width) {
        solve_clamped_bspline(row);
    }
    let mut column = vec![0.0_f32; height];
    for x in 0..width {
        for y in 0..height {
            column[y] = coefficients[y * width + x];
        }
        solve_clamped_bspline(&mut column);
        for y in 0..height {
            coefficients[y * width + x] = column[y];
        }
    }
    coefficients
}

fn solve_clamped_bspline(samples: &mut [f32]) {
    if samples.len() <= 1 {
        return;
    }
    let last = samples.len() - 1;
    let mut upper = vec![0.0_f32; samples.len()];
    let mut values = vec![0.0_f32; samples.len()];
    upper[0] = 1.0 / 5.0;
    values[0] = 6.0 * samples[0] / 5.0;
    for index in 1..=last {
        let diagonal = if index == last { 5.0 } else { 4.0 };
        let denominator = diagonal - upper[index - 1];
        upper[index] = if index == last {
            0.0
        } else {
            1.0 / denominator
        };
        values[index] = (6.0 * samples[index] - values[index - 1]) / denominator;
    }
    samples[last] = values[last];
    for index in (0..last).rev() {
        samples[index] = values[index] - upper[index] * samples[index + 1];
    }
}

unsafe fn upload_atlas(gl: &glow::Context, atlas: &Atlas) {
    unsafe {
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::R16F as i32,
            atlas.width as i32,
            atlas.height as i32,
            0,
            glow::RED,
            glow::FLOAT,
            PixelUnpackData::Slice(Some(bytemuck::cast_slice(&atlas.pixels))),
        );
    }
}

unsafe fn configure_atlas_sampler(gl: &glow::Context, filter: u32) {
    unsafe {
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, filter as i32);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, filter as i32);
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
    }
}

fn combined_sdf_sat_pixels(atlas: &Atlas) -> Vec<f32> {
    let width = 2 * atlas.width + 1;
    let height = atlas.height + 1;
    let prefix_x = atlas.width;
    let mut pixels = vec![0.0_f32; width * height];
    for y in 0..atlas.height {
        let source = y * atlas.width;
        let destination = y * width;
        pixels[destination..destination + atlas.width]
            .copy_from_slice(&atlas.pixels[source..source + atlas.width]);
    }
    for y in 0..atlas.height {
        let mut row_sum = 0.0_f32;
        for x in 0..atlas.width {
            let distance = atlas.pixels[y * atlas.width + x];
            let coverage = ((distance - 0.5) * (2 * SPREAD) as f32 + 0.5).clamp(0.0, 1.0);
            row_sum += coverage;
            let destination = (y + 1) * width + prefix_x + x + 1;
            pixels[destination] = pixels[y * width + prefix_x + x + 1] + row_sum;
        }
    }
    pixels
}

fn packed_sdf_sat_pixels(atlas: &Atlas) -> Vec<f32> {
    let width = atlas.width + 1;
    let height = atlas.height + 1;
    let normalization = (atlas.width * atlas.height) as f32;
    let mut pixels = vec![0.0_f32; width * height * 3];
    for y in 0..atlas.height {
        let mut row_sum = 0.0_f32;
        for x in 0..atlas.width {
            let distance = atlas.pixels[y * atlas.width + x];
            pixels[(y * width + x) * 3] = distance;
            let coverage = ((distance - 0.5) * (2 * SPREAD) as f32 + 0.5).clamp(0.0, 1.0);
            row_sum += coverage;
            let prefix = (pixels[(y * width + x + 1) * 3 + 1]
                + pixels[(y * width + x + 1) * 3 + 2])
                * normalization
                + row_sum;
            let normalized = prefix / normalization;
            let high = f16::from_f32(normalized).to_f32();
            let low = f16::from_f32(normalized - high).to_f32();
            let destination = ((y + 1) * width + x + 1) * 3;
            pixels[destination + 1] = high;
            pixels[destination + 2] = low;
        }
    }
    // Restore the SDF region after prefix writes overlap its aligned texels.
    for y in 0..atlas.height {
        for x in 0..atlas.width {
            pixels[(y * width + x) * 3] = atlas.pixels[y * atlas.width + x];
        }
    }
    pixels
}

unsafe fn upload_variant_atlas(gl: &glow::Context, atlas: &Atlas, variant: SdfVariant) {
    if variant == SdfVariant::PackedSat {
        let pixels = packed_sdf_sat_pixels(atlas);
        unsafe {
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGB16F as i32,
                (atlas.width + 1) as i32,
                (atlas.height + 1) as i32,
                0,
                glow::RGB,
                glow::FLOAT,
                PixelUnpackData::Slice(Some(bytemuck::cast_slice(&pixels))),
            );
        }
        return;
    }
    if variant != SdfVariant::CombinedSat {
        unsafe { upload_atlas(gl, atlas) };
        return;
    }
    let pixels = combined_sdf_sat_pixels(atlas);
    unsafe {
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::R32F as i32,
            (2 * atlas.width + 1) as i32,
            (atlas.height + 1) as i32,
            0,
            glow::RED,
            glow::FLOAT,
            PixelUnpackData::Slice(Some(bytemuck::cast_slice(&pixels))),
        );
    }
}

unsafe fn upload_angle_atlas(gl: &glow::Context, atlas: &Atlas, pixels: &[u8]) {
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
            PixelUnpackData::Slice(Some(bytemuck::cast_slice(pixels))),
        );
    }
}

const SCENE_VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_rect;layout(location=1) in vec4 i_uv;
layout(location=2) in vec4 i_model0;layout(location=3) in vec4 i_model1;
layout(location=4) in vec4 i_model2;layout(location=5) in vec4 i_model3;
layout(location=6) in vec4 i_color;uniform mat4 u_view;uniform mat4 u_projection;
out vec2 v_uv;flat out vec4 v_uv_rect;out vec4 v_color;
const vec2 C[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
void main(){vec2 c=C[gl_VertexID];vec2 p=i_rect.xy+c*i_rect.zw;
mat4 model=mat4(i_model0,i_model1,i_model2,i_model3);
gl_Position=u_projection*u_view*model*vec4(p,0,1);v_uv=mix(i_uv.xy,i_uv.zw,c);v_uv_rect=i_uv;v_color=i_color;}"#;

unsafe fn create_gradient_program(gl: &glow::Context) -> Result<glow::Program> {
    const VERTEX: &str = SCENE_VERTEX;
    const FRAGMENT: &str = r#"#version 330 core
in vec2 v_uv;flat in vec4 v_uv_rect;in vec4 v_color;out vec4 color;uniform sampler2D u_distance;uniform sampler2D u_angle;
float plane(ivec2 i,vec2 p){ivec2 s=textureSize(u_distance,0);i=clamp(i,ivec2(0),s-1);
 float distanceValue=texelFetch(u_distance,i,0).r;float angle=(texelFetch(u_angle,i,0).r-0.5)*6.28318530718;
 vec2 gradient=vec2(cos(angle),sin(angle))/24.0;return distanceValue+dot(gradient,p-vec2(i));}
void main(){ivec2 size=textureSize(u_distance,0);vec2 s=vec2(size);vec2 uv=clamp(v_uv,v_uv_rect.xy+0.5/s,v_uv_rect.zw-0.5/s);vec2 p=uv*s-vec2(0.5);ivec2 i=ivec2(floor(p+vec2(0.5)));
 float d=plane(i,p);float width=max(fwidth(d),1.0/65535.0);
 float coverage=clamp((d-0.5)/width+0.5,0.0,1.0);float alpha=coverage*v_color.a;color=vec4(v_color.rgb*alpha,alpha);}"#;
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
                bail!("gradient SDF shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("gradient SDF shader link failed: {log}");
        }
        Ok(program)
    }
}

unsafe fn create_curvature_program(gl: &glow::Context) -> Result<glow::Program> {
    const VERTEX: &str = SCENE_VERTEX;
    const FRAGMENT: &str = r#"#version 330 core
in vec2 v_uv;flat in vec4 v_uv_rect;in vec4 v_color;out vec4 color;uniform sampler2D u_distance;uniform sampler2D u_angle;
vec2 directionAt(ivec2 i,ivec2 s){i=clamp(i,ivec2(0),s-1);float angle=(texelFetch(u_angle,i,0).r-0.5)*6.28318530718;
 return vec2(cos(angle),sin(angle));}
float curvedPlane(ivec2 i,vec2 p){ivec2 s=textureSize(u_distance,0);i=clamp(i,ivec2(0),s-1);vec2 delta=p-vec2(i);
 float d=texelFetch(u_distance,i,0).r;vec2 g=directionAt(i,s);
 vec2 dgdx=(directionAt(i+ivec2(1,0),s)-directionAt(i-ivec2(1,0),s))*0.5;
 vec2 dgdy=(directionAt(i+ivec2(0,1),s)-directionAt(i-ivec2(0,1),s))*0.5;
 vec2 gradientChange=dgdx*delta.x+dgdy*delta.y;
 return d+(dot(g,delta)+0.5*dot(delta,gradientChange))/24.0;}
void main(){ivec2 size=textureSize(u_distance,0);vec2 s=vec2(size);vec2 uv=clamp(v_uv,v_uv_rect.xy+0.5/s,v_uv_rect.zw-0.5/s);vec2 p=uv*s-vec2(0.5);ivec2 i=ivec2(floor(p+vec2(0.5)));
 float d=curvedPlane(i,p);float width=max(fwidth(d),1.0/65535.0);
 float coverage=clamp((d-0.5)/width+0.5,0.0,1.0);float alpha=coverage*v_color.a;color=vec4(v_color.rgb*alpha,alpha);}"#;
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
                bail!("curvature SDF shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("curvature SDF shader link failed: {log}");
        }
        Ok(program)
    }
}

unsafe fn create_program(gl: &glow::Context) -> Result<glow::Program> {
    const VERTEX: &str = SCENE_VERTEX;
    const FRAGMENT: &str = r#"#version 330 core
in vec2 v_uv;flat in vec4 v_uv_rect;in vec4 v_color;out vec4 color;uniform sampler2D u_atlas;
void main(){vec2 s=vec2(textureSize(u_atlas,0));vec2 uv=clamp(v_uv,v_uv_rect.xy+0.5/s,v_uv_rect.zw-0.5/s);float d=texture(u_atlas,uv).r;float width=max(fwidth(d),1.0/65535.0);
float coverage=clamp((d-0.5)/width+0.5,0.0,1.0);float alpha=coverage*v_color.a;color=vec4(v_color.rgb*alpha,alpha);}"#;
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

unsafe fn create_combined_sat_program(gl: &glow::Context) -> Result<glow::Program> {
    const VERTEX: &str = SCENE_VERTEX;
    const FRAGMENT: &str = r#"#version 330 core
in vec2 v_uv;flat in vec4 v_uv_rect;in vec4 v_color;out vec4 color;uniform sampler2D u_atlas;
float summedAt(vec2 p,vec2 combinedSize,vec2 baseSize){p=clamp(p,vec2(0),baseSize);p.x+=baseSize.x;return texture(u_atlas,(p+vec2(0.5))/combinedSize).r;}
float satCoverage(vec2 p,vec2 footprint,vec2 combinedSize,vec2 baseSize,vec4 cell){vec2 a=max(p-footprint*0.5,cell.xy);vec2 b=min(p+footprint*0.5,cell.zw);if(any(lessThanEqual(b,a)))return 0.0;float sum=summedAt(b,combinedSize,baseSize)-summedAt(vec2(a.x,b.y),combinedSize,baseSize)-summedAt(vec2(b.x,a.y),combinedSize,baseSize)+summedAt(a,combinedSize,baseSize);return clamp(sum/(footprint.x*footprint.y),0.0,1.0);}
float sdfCoverage(vec2 p,vec2 combinedSize){float d=texture(u_atlas,p/combinedSize).r;float width=max(fwidth(d),1.0/65535.0);return clamp((d-0.5)/width+0.5,0.0,1.0);}
void main(){
 vec2 combinedSize=vec2(textureSize(u_atlas,0));vec2 baseSize=vec2((combinedSize.x-1.0)*0.5,combinedSize.y-1.0);
 vec2 p=v_uv*baseSize;vec4 cell=v_uv_rect*vec4(baseSize,baseSize);vec2 safeP=clamp(p,cell.xy+vec2(0.5),cell.zw-vec2(0.5));vec2 rawFootprint=abs(dFdx(p))+abs(dFdy(p));float minification=max(rawFootprint.x,rawFootprint.y);
 float coverage;if(minification>=1.5){coverage=satCoverage(p,max(rawFootprint,vec2(1)),combinedSize,baseSize,cell);}else if(minification<=0.8){coverage=sdfCoverage(safeP,combinedSize);}else{float sdf=sdfCoverage(safeP,combinedSize);float sat=satCoverage(p,max(rawFootprint,vec2(1)),combinedSize,baseSize,cell);coverage=mix(sdf,sat,smoothstep(0.8,1.5,minification));}
 float alpha=coverage*v_color.a;color=vec4(v_color.rgb*alpha,alpha);}"#;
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
                bail!("combined SDF/SAT shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("combined SDF/SAT shader link failed: {log}");
        }
        Ok(program)
    }
}

unsafe fn create_packed_sat_program(gl: &glow::Context) -> Result<glow::Program> {
    const VERTEX: &str = SCENE_VERTEX;
    const FRAGMENT: &str = r#"#version 330 core
in vec2 v_uv;flat in vec4 v_uv_rect;in vec4 v_color;out vec4 color;uniform sampler2D u_atlas;
float summedAt(vec2 p,vec2 combinedSize,vec2 baseSize){p=clamp(p,vec2(0),baseSize);vec2 encoded=texture(u_atlas,(p+vec2(0.5))/combinedSize).gb;return (encoded.x+encoded.y)*(baseSize.x*baseSize.y);}
float satCoverage(vec2 p,vec2 footprint,vec2 combinedSize,vec2 baseSize,vec4 cell){vec2 a=max(p-footprint*0.5,cell.xy);vec2 b=min(p+footprint*0.5,cell.zw);if(any(lessThanEqual(b,a)))return 0.0;float sum=summedAt(b,combinedSize,baseSize)-summedAt(vec2(a.x,b.y),combinedSize,baseSize)-summedAt(vec2(b.x,a.y),combinedSize,baseSize)+summedAt(a,combinedSize,baseSize);return clamp(sum/(footprint.x*footprint.y),0.0,1.0);}
float sdfCoverage(vec2 p,vec2 combinedSize){float d=texture(u_atlas,p/combinedSize).r;float width=max(fwidth(d),1.0/65535.0);return clamp((d-0.5)/width+0.5,0.0,1.0);}
void main(){vec2 combinedSize=vec2(textureSize(u_atlas,0));vec2 baseSize=combinedSize-vec2(1);vec2 p=v_uv*baseSize;vec4 cell=v_uv_rect*vec4(baseSize,baseSize);vec2 safeP=clamp(p,cell.xy+vec2(0.5),cell.zw-vec2(0.5));vec2 rawFootprint=abs(dFdx(p))+abs(dFdy(p));float minification=max(rawFootprint.x,rawFootprint.y);float coverage;if(minification>=1.5){coverage=satCoverage(p,max(rawFootprint,vec2(1)),combinedSize,baseSize,cell);}else if(minification<=0.8){coverage=sdfCoverage(safeP,combinedSize);}else{float sdf=sdfCoverage(safeP,combinedSize);float sat=satCoverage(p,max(rawFootprint,vec2(1)),combinedSize,baseSize,cell);coverage=mix(sdf,sat,smoothstep(0.8,1.5,minification));}float alpha=coverage*v_color.a;color=vec4(v_color.rgb*alpha,alpha);}"#;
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
                bail!("packed SDF/SAT shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("packed SDF/SAT shader link failed: {log}");
        }
        Ok(program)
    }
}

unsafe fn create_cubic_program(gl: &glow::Context) -> Result<glow::Program> {
    const VERTEX: &str = SCENE_VERTEX;
    const FRAGMENT: &str = r#"#version 330 core
in vec2 v_uv;flat in vec4 v_uv_rect;in vec4 v_color;out vec4 color;uniform sampler2D u_atlas;
vec4 weights(float t){float t2=t*t;float t3=t2*t;return vec4(
 (1.0-3.0*t+3.0*t2-t3)/6.0,(4.0-6.0*t2+3.0*t3)/6.0,
 (1.0+3.0*t+3.0*t2-3.0*t3)/6.0,t3/6.0);}
float filtered(vec2 p,vec2 s){p=clamp(p,vec2(0.0),s-vec2(1.0));return texture(u_atlas,(p+vec2(0.5))/s).r;}
void main(){vec2 s=vec2(textureSize(u_atlas,0));vec2 uv=clamp(v_uv,v_uv_rect.xy+0.5/s,v_uv_rect.zw-0.5/s);vec2 p=uv*s-vec2(0.5);
 float probe=texture(u_atlas,uv).r;
 if(probe<=0.2){color=vec4(0);return;}
 if(probe>=0.8){color=vec4(v_color.rgb*v_color.a,v_color.a);return;}
 vec2 i=floor(p);vec2 f=fract(p);vec4 wx=weights(f.x);vec4 wy=weights(f.y);
 float gx0=wx.x+wx.y;float gx1=wx.z+wx.w;float gy0=wy.x+wy.y;float gy1=wy.z+wy.w;
 float x0=i.x-1.0+wx.y/gx0;float x1=i.x+1.0+wx.w/gx1;
 float y0=i.y-1.0+wy.y/gy0;float y1=i.y+1.0+wy.w/gy1;
 float d=gx0*gy0*filtered(vec2(x0,y0),s)+gx1*gy0*filtered(vec2(x1,y0),s)
  +gx0*gy1*filtered(vec2(x0,y1),s)+gx1*gy1*filtered(vec2(x1,y1),s);
 d=clamp(d,0.0,1.0);float width=max(fwidth(d),1.0/65535.0);
 float coverage=clamp((d-0.5)/width+0.5,0.0,1.0);float alpha=coverage*v_color.a;color=vec4(v_color.rgb*alpha,alpha);}"#;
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
                bail!("cubic SDF shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("cubic SDF shader link failed: {log}");
        }
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combined_atlas_spatially_packs_exact_prefixes() {
        let atlas = Atlas {
            pixels: vec![0.0, 1.0, 0.5, 1.0],
            gradient_angles: vec![],
            width: 2,
            height: 2,
            glyphs: HashMap::new(),
            built_glyphs: HashSet::new(),
        };
        let combined = combined_sdf_sat_pixels(&atlas);
        let width = 5;
        assert_eq!(&combined[0..2], &[0.0, 1.0]);
        assert_eq!(&combined[width..width + 2], &[0.5, 1.0]);
        assert_eq!(&combined[2..5], &[0.0, 0.0, 0.0]);
        assert_eq!(&combined[width + 2..width + 5], &[0.0, 0.0, 1.0]);
        assert_eq!(&combined[2 * width + 2..2 * width + 5], &[0.0, 0.5, 2.5]);
    }

    #[test]
    fn packed_atlas_split_prefix_retains_precision() {
        let atlas = Atlas {
            pixels: vec![0.0, 1.0, 0.5, 1.0],
            gradient_angles: vec![],
            width: 2,
            height: 2,
            glyphs: HashMap::new(),
            built_glyphs: HashSet::new(),
        };
        let packed = packed_sdf_sat_pixels(&atlas);
        let width = 3;
        let decoded = |x: usize, y: usize| {
            let index = (y * width + x) * 3;
            (packed[index + 1] + packed[index + 2]) * 4.0
        };
        assert_eq!(packed[0], 0.0);
        assert_eq!(packed[3], 1.0);
        assert!((decoded(2, 1) - 1.0).abs() < 1.0e-3);
        assert!((decoded(1, 2) - 0.5).abs() < 1.0e-3);
        assert!((decoded(2, 2) - 2.5).abs() < 1.0e-3);
    }

    #[test]
    fn cubic_coefficients_reproduce_samples_at_knots() {
        let original = [0.0_f32, 0.15, 0.8, 1.0, 0.35, 0.0];
        let mut coefficients = original;
        solve_clamped_bspline(&mut coefficients);
        for index in 0..original.len() {
            let left = coefficients[index.saturating_sub(1)];
            let center = coefficients[index];
            let right = coefficients[(index + 1).min(original.len() - 1)];
            let reconstructed = (left + 4.0 * center + right) / 6.0;
            assert!((reconstructed - original[index]).abs() < 1.0e-5);
        }
    }

    #[test]
    fn continuous_field_is_inside_positive() {
        let segments = square_segments(0.0);
        let field = make_outline_sdf(&segments, [0.0, 0.0, 10.0, 10.0], DESIGN_PX);
        let center_x = 17;
        let center_y = 16;
        assert!(field.pixels[center_y * field.width + center_x] > 0.5);
        assert!(field.pixels[0] < 0.5);
    }

    #[test]
    fn field_has_a_saturated_transparent_guard() {
        let field = make_outline_sdf(&square_segments(0.0), [0.0, 0.0, 10.0, 10.0], DESIGN_PX);
        for y in 0..field.height {
            for x in 0..field.width {
                if x < GUARD || x >= field.width - GUARD || y < GUARD || y >= field.height - GUARD {
                    assert_eq!(field.pixels[y * field.width + x], 0.0);
                }
            }
        }
    }

    #[test]
    fn disconnected_i_contours_do_not_leak_into_left_padding() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-fonts/DejaVuSans.ttf");
        let font = FontData::load(path, 0).unwrap();
        let glyph_id = font.face().glyph_index('i').unwrap().0;
        let outlines = OutlineStore::build(&font, [glyph_id]);
        let glyph = &outlines.glyphs[&glyph_id];
        let field = make_outline_sdf(
            &outlines.segments[glyph.segment_start..glyph.segment_start + glyph.segment_count],
            glyph.bounds,
            f32::from(font.summary().units_per_em),
        );
        for row in field.pixels.chunks_exact(field.width) {
            assert!(
                row[..SPREAD + GUARD]
                    .iter()
                    .all(|distance| *distance <= 0.5)
            );
        }
    }

    #[test]
    fn quadratic_distance_is_zero_on_curve() {
        let segment = DesignSegment {
            p0: [0.0, 0.0],
            p1: [5.0, 10.0],
            p2: [10.0, 0.0],
            bounds: [0.0, 0.0, 10.0, 10.0],
            quadratic: true,
        };
        let t = 0.37;
        let point = add(
            add(
                mul(segment.p0, (1.0 - t) * (1.0 - t)),
                mul(segment.p1, 2.0 * (1.0 - t) * t),
            ),
            mul(segment.p2, t * t),
        );
        assert!(quadratic_distance(point, segment.p0, segment.p1, segment.p2) < 1.0e-8);
    }

    #[test]
    fn subpixel_outline_position_changes_distance() {
        let base = design_square(0.0);
        let shifted = design_square(0.25);
        let point = [10.4, 5.0];
        let base_distance = signed_distance(point, &base);
        let shifted_distance = signed_distance(point, &shifted);
        assert!((base_distance + 0.4).abs() < 1.0e-9);
        assert!((shifted_distance + 0.15).abs() < 1.0e-9);
        assert_ne!(base_distance, shifted_distance);
    }

    #[test]
    fn empty_glyph_is_still_marked_as_built() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-fonts/DejaVuSans.ttf");
        let font = FontData::load(path, 0).unwrap();
        let space = font.face().glyph_index(' ').unwrap().0;
        let atlas = Atlas::build(&font, [space]).unwrap();
        assert!(atlas.built_glyphs.contains(&space));
        assert!(!atlas.glyphs.contains_key(&space));
    }

    #[test]
    fn gradient_channels_preserve_analytic_direction() {
        let atlas = Atlas {
            pixels: vec![0.2, 0.3, 0.4, 0.2, 0.3, 0.4],
            gradient_angles: vec![0.5; 6],
            width: 3,
            height: 2,
            glyphs: HashMap::new(),
            built_glyphs: HashSet::new(),
        };
        let angles = angle_pixels(&atlas);
        assert_eq!(angles[1], 128);
    }

    fn square_segments(offset: f32) -> Vec<Segment> {
        let points = [
            [offset, 0.0],
            [10.0 + offset, 0.0],
            [10.0 + offset, 10.0],
            [offset, 10.0],
        ];
        (0..4)
            .map(|index| Segment::line(points[index], points[(index + 1) % 4]))
            .collect()
    }

    fn design_square(offset: f64) -> Vec<DesignSegment> {
        square_segments(offset as f32)
            .iter()
            .map(|segment| {
                let p0 = scale_point(segment.p0(), 1.0);
                let p1 = scale_point(segment.control(), 1.0);
                let p2 = scale_point(segment.p2(), 1.0);
                DesignSegment {
                    p0,
                    p1,
                    p2,
                    bounds: [
                        p0[0].min(p1[0]).min(p2[0]),
                        p0[1].min(p1[1]).min(p2[1]),
                        p0[0].max(p1[0]).max(p2[0]),
                        p0[1].max(p1[1]).max(p2[1]),
                    ],
                    quadratic: false,
                }
            })
            .collect()
    }
}
