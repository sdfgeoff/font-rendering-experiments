use std::{
    collections::{HashMap, HashSet},
    mem::size_of,
    sync::{Arc, Mutex},
    time::Instant,
};

use analytic_outline::{OutlineStore, Segment};
use anyhow::{Result, bail};
use gl_timer::GpuTimer;
use glow::{HasContext as _, PixelUnpackData};
use text_render_core::{
    FontData, FrameMetrics, GlyphScene, Layout, RenderFrame, Renderer, RendererInfo, ResourceKind,
    ResourceLedger, layout_scene, orthographic_camera,
};

use super::{
    ATLAS_WIDTH, DESIGN_PX, DesignSegment, DistanceGrid, GUARD, Instance, SPREAD, cubic_real_roots,
    dot, horizontal_crossing_events, length, mul, scale_point, sub, unsigned_distance_delta,
};
use crate::programs::{
    create_displacement_program, create_msdf_program, create_unit_normal_program,
};

const CYAN: u8 = 0b110;
const MAGENTA: u8 = 0b101;
const YELLOW: u8 = 0b011;
const WHITE: u8 = 0b111;
const CORNER_COSINE: f64 = 0.875;
const MAX_COLOURED_CORNERS: usize = 16;
const MAX_COLOURED_SEGMENTS: usize = 16;
const MAX_COLOURED_CONTOURS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum FieldKind {
    Msdf,
    Displacement,
    UnitNormal,
}

#[derive(Clone, Copy)]
struct AtlasGlyph {
    design_rect: [f32; 4],
    uv: [f32; 4],
}

struct Atlas {
    pixels: Vec<[f32; 3]>,
    width: usize,
    height: usize,
    glyphs: HashMap<u16, AtlasGlyph>,
    built_glyphs: HashSet<u16>,
}

struct Field {
    design_rect: [f32; 4],
    pixels: Vec<[f32; 3]>,
    width: usize,
    height: usize,
}

struct PackedField {
    id: u16,
    field: Field,
    x: usize,
    y: usize,
}

impl Atlas {
    fn build(
        font: &FontData,
        glyph_ids: impl IntoIterator<Item = u16>,
        kind: FieldKind,
    ) -> Result<Self> {
        let mut unique: Vec<_> = glyph_ids.into_iter().collect();
        unique.sort_unstable();
        unique.dedup();
        let built_glyphs = unique.iter().copied().collect();
        let outlines = OutlineStore::build(font, unique.iter().copied());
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
            let field = match kind {
                FieldKind::Msdf => make_msdf(
                    segments,
                    glyph.bounds,
                    f32::from(font.summary().units_per_em),
                ),
                FieldKind::Displacement => make_displacement_field(
                    segments,
                    glyph.bounds,
                    f32::from(font.summary().units_per_em),
                ),
                FieldKind::UnitNormal => make_unit_normal_field(
                    segments,
                    glyph.bounds,
                    f32::from(font.summary().units_per_em),
                ),
            };
            if field.width + 2 > ATLAS_WIDTH {
                bail!("glyph {id} is wider than the MSDF atlas");
            }
            if x + field.width + 1 > ATLAS_WIDTH {
                x = 1;
                y += row_height + 2;
                row_height = 0;
            }
            let width = field.width;
            let height = field.height;
            fields.push(PackedField { id, field, x, y });
            x += width + 2;
            row_height = row_height.max(height);
        }
        let height = (y + row_height + 1).max(2).next_power_of_two();
        let mut pixels = vec![[0.0; 3]; ATLAS_WIDTH * height];
        let mut glyphs = HashMap::with_capacity(fields.len());
        for packed in fields {
            for row in 0..packed.field.height {
                let source = row * packed.field.width;
                let destination = (packed.y + row) * ATLAS_WIDTH + packed.x;
                pixels[destination..destination + packed.field.width]
                    .copy_from_slice(&packed.field.pixels[source..source + packed.field.width]);
            }
            glyphs.insert(
                packed.id,
                AtlasGlyph {
                    design_rect: packed.field.design_rect,
                    uv: [
                        packed.x as f32 / ATLAS_WIDTH as f32,
                        packed.y as f32 / height as f32,
                        (packed.x + packed.field.width) as f32 / ATLAS_WIDTH as f32,
                        (packed.y + packed.field.height) as f32 / height as f32,
                    ],
                },
            );
        }
        Ok(Self {
            pixels,
            width: ATLAS_WIDTH,
            height,
            glyphs,
            built_glyphs,
        })
    }
}

fn make_msdf(segments: &[Segment], bounds: [f32; 4], units_per_em: f32) -> Field {
    let design_scale = DESIGN_PX / units_per_em;
    let padding = (SPREAD + GUARD) as f32;
    let left = (bounds[0] * design_scale).floor() - padding;
    let bottom = (bounds[1] * design_scale).floor() - padding;
    let right = ((bounds[0] + bounds[2]) * design_scale).ceil() + padding;
    let top = ((bounds[1] + bounds[3]) * design_scale).ceil() + padding;
    let width = (right - left) as usize;
    let height = (top - bottom) as usize;
    let masks = edge_masks(segments);
    let scalar_encoding = masks.iter().all(|&mask| mask == WHITE);
    let orientation = outline_orientation(segments);
    let design_segments: Vec<_> = segments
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
    for y in 0..height {
        let sample_y = top as f64 - y as f64 - 0.5;
        let events = horizontal_crossing_events(sample_y, &design_segments);
        let mut winding: i32 = events.iter().map(|event| event.1).sum();
        let mut event_index = 0;
        for x in 0..width {
            if x < GUARD || x >= width - GUARD || y < GUARD || y >= height - GUARD {
                pixels.push([0.0; 3]);
                continue;
            }
            let point = [left as f64 + x as f64 + 0.5, sample_y];
            while event_index < events.len() && events[event_index].0 <= point[0] {
                winding -= events[event_index].1;
                event_index += 1;
            }
            let expected_sign = if winding == 0 { -1.0 } else { 1.0 };
            if scalar_encoding {
                let distance = grid
                    .candidates(point)
                    .iter()
                    .map(|&index| oriented_distance(point, design_segments[index]).abs())
                    .fold(SPREAD as f64, f64::min)
                    .clamp(0.0, SPREAD as f64)
                    * expected_sign;
                let encoded = (0.5 + distance as f32 / (2.0 * SPREAD as f32)).clamp(0.0, 1.0);
                pixels.push([encoded; 3]);
                continue;
            }
            let mut distances = [expected_sign * SPREAD as f64; 3];
            for &index in grid.candidates(point) {
                let segment = design_segments[index];
                let distance = (orientation * oriented_distance(point, segment))
                    .clamp(-(SPREAD as f64), SPREAD as f64);
                for (channel, closest) in distances.iter_mut().enumerate() {
                    if masks[index] & (1 << channel) != 0 && distance.abs() < closest.abs() {
                        *closest = distance;
                    }
                }
            }
            let mut sorted = distances;
            sorted.sort_by(f64::total_cmp);
            if sorted[1].signum() != expected_sign {
                distances = distances.map(|distance| -distance);
            }
            pixels.push(
                distances.map(|distance| {
                    (0.5 + distance as f32 / (2.0 * SPREAD as f32)).clamp(0.0, 1.0)
                }),
            );
        }
    }
    Field {
        pixels,
        width,
        height,
        design_rect: [left, -top, width as f32, height as f32],
    }
}

fn make_displacement_field(segments: &[Segment], bounds: [f32; 4], units_per_em: f32) -> Field {
    make_vector_field(segments, bounds, units_per_em, false)
}

fn make_unit_normal_field(segments: &[Segment], bounds: [f32; 4], units_per_em: f32) -> Field {
    make_vector_field(segments, bounds, units_per_em, true)
}

fn make_vector_field(
    segments: &[Segment],
    bounds: [f32; 4],
    units_per_em: f32,
    unit_normal: bool,
) -> Field {
    let design_scale = DESIGN_PX / units_per_em;
    let padding = (SPREAD + GUARD) as f32;
    let left = (bounds[0] * design_scale).floor() - padding;
    let bottom = (bounds[1] * design_scale).floor() - padding;
    let right = ((bounds[0] + bounds[2]) * design_scale).ceil() + padding;
    let top = ((bounds[1] + bounds[3]) * design_scale).ceil() + padding;
    let width = (right - left) as usize;
    let height = (top - bottom) as usize;
    let design_segments = segments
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
        .collect::<Vec<_>>();
    let grid = DistanceGrid::build(
        &design_segments,
        f64::from(left),
        f64::from(bottom),
        width,
        height,
    );
    let mut pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        let sample_y = f64::from(top) - y as f64 - 0.5;
        let events = horizontal_crossing_events(sample_y, &design_segments);
        let mut winding: i32 = events.iter().map(|event| event.1).sum();
        let mut event_index = 0;
        for x in 0..width {
            if x < GUARD || x >= width - GUARD || y < GUARD || y >= height - GUARD {
                pixels.push([1.0, 0.5, 0.0]);
                continue;
            }
            let point = [f64::from(left) + x as f64 + 0.5, sample_y];
            while event_index < events.len() && events[event_index].0 <= point[0] {
                winding -= events[event_index].1;
                event_index += 1;
            }
            let (distance, delta) =
                unsigned_distance_delta(point, grid.candidates(point), &design_segments);
            let sign = if winding == 0 { -1.0 } else { 1.0 };
            let vector_scale = if unit_normal {
                if distance > 1.0e-12 {
                    sign / distance
                } else {
                    0.0
                }
            } else if distance > SPREAD as f64 && distance > 0.0 {
                SPREAD as f64 / distance
            } else {
                1.0
            };
            let vector_range = if unit_normal {
                2.0
            } else {
                2.0 * SPREAD as f32
            };
            pixels.push([
                (0.5 + (delta[0] * vector_scale) as f32 / vector_range).clamp(0.0, 1.0),
                (0.5 + (delta[1] * vector_scale) as f32 / vector_range).clamp(0.0, 1.0),
                (0.5 + sign as f32 * distance.min(SPREAD as f64) as f32 / (2.0 * SPREAD as f32))
                    .clamp(0.0, 1.0),
            ]);
        }
    }
    Field {
        pixels,
        width,
        height,
        design_rect: [left, -top, width as f32, height as f32],
    }
}

fn cross(left: [f64; 2], right: [f64; 2]) -> f64 {
    left[0] * right[1] - left[1] * right[0]
}

fn oriented_distance(point: [f64; 2], segment: DesignSegment) -> f64 {
    let (closest, tangent) = if segment.quadratic {
        let a = [
            segment.p0[0] - 2.0 * segment.p1[0] + segment.p2[0],
            segment.p0[1] - 2.0 * segment.p1[1] + segment.p2[1],
        ];
        let b = mul(sub(segment.p1, segment.p0), 2.0);
        let c = sub(segment.p0, point);
        let mut closest_t = 0.0;
        let mut closest_delta = sub(point, segment.p0);
        for t in std::iter::once(1.0).chain(
            cubic_real_roots(
                2.0 * dot(a, a),
                3.0 * dot(a, b),
                dot(b, b) + 2.0 * dot(a, c),
                dot(b, c),
            )
            .into_iter()
            .flatten()
            .filter(|t| (0.0..=1.0).contains(t)),
        ) {
            let curve = [
                a[0] * t * t + b[0] * t + segment.p0[0],
                a[1] * t * t + b[1] * t + segment.p0[1],
            ];
            let delta = sub(point, curve);
            if dot(delta, delta) < dot(closest_delta, closest_delta) {
                closest_t = t;
                closest_delta = delta;
            }
        }
        (
            closest_delta,
            [2.0 * a[0] * closest_t + b[0], 2.0 * a[1] * closest_t + b[1]],
        )
    } else {
        let edge = sub(segment.p2, segment.p0);
        let denominator = dot(edge, edge);
        let t = if denominator > 1.0e-20 {
            (dot(sub(point, segment.p0), edge) / denominator).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let curve = [segment.p0[0] + edge[0] * t, segment.p0[1] + edge[1] * t];
        (sub(point, curve), edge)
    };
    let distance = length(closest);
    let side = cross(tangent, closest);
    if side.abs() <= 1.0e-14 {
        0.0
    } else {
        distance.copysign(side)
    }
}

fn outline_orientation(segments: &[Segment]) -> f64 {
    contour_ranges(segments)
        .into_iter()
        .map(|range| {
            range
                .flat_map(|index| {
                    let segment = segments[index];
                    let samples = if segment.is_quadratic() { 8 } else { 1 };
                    (0..samples).map(move |sample| {
                        let t0 = sample as f64 / samples as f64;
                        let t1 = (sample + 1) as f64 / samples as f64;
                        let point = |t: f64| {
                            let p0 = segment.p0();
                            let p1 = segment.control();
                            let p2 = segment.p2();
                            let u = 1.0 - t;
                            [
                                u * u * f64::from(p0[0])
                                    + 2.0 * u * t * f64::from(p1[0])
                                    + t * t * f64::from(p2[0]),
                                u * u * f64::from(p0[1])
                                    + 2.0 * u * t * f64::from(p1[1])
                                    + t * t * f64::from(p2[1]),
                            ]
                        };
                        cross(point(t0), point(t1))
                    })
                })
                .sum::<f64>()
        })
        .max_by(|left, right| left.abs().total_cmp(&right.abs()))
        .unwrap_or(1.0)
        .signum()
}

fn same_point(left: [f32; 2], right: [f32; 2]) -> bool {
    (left[0] - right[0]).abs() <= 1.0e-4 && (left[1] - right[1]).abs() <= 1.0e-4
}

fn contour_ranges(segments: &[Segment]) -> Vec<std::ops::Range<usize>> {
    if segments.is_empty() {
        return Vec::new();
    }
    let mut starts = vec![0];
    for index in 1..segments.len() {
        if !same_point(segments[index - 1].p2(), segments[index].p0()) {
            starts.push(index);
        }
    }
    starts
        .iter()
        .enumerate()
        .map(|(index, &start)| start..starts.get(index + 1).copied().unwrap_or(segments.len()))
        .collect()
}

fn tangent(segment: Segment, at_end: bool) -> [f64; 2] {
    let p0 = segment.p0();
    let p1 = segment.control();
    let p2 = segment.p2();
    let primary = if segment.is_quadratic() {
        if at_end {
            sub(
                [f64::from(p2[0]), f64::from(p2[1])],
                [f64::from(p1[0]), f64::from(p1[1])],
            )
        } else {
            sub(
                [f64::from(p1[0]), f64::from(p1[1])],
                [f64::from(p0[0]), f64::from(p0[1])],
            )
        }
    } else {
        sub(
            [f64::from(p2[0]), f64::from(p2[1])],
            [f64::from(p0[0]), f64::from(p0[1])],
        )
    };
    if length(primary) > 1.0e-12 {
        mul(primary, 1.0 / length(primary))
    } else {
        [1.0, 0.0]
    }
}

fn edge_masks(segments: &[Segment]) -> Vec<u8> {
    let mut masks = vec![WHITE; segments.len()];
    // Three channels cannot keep densely interleaved decorative edges
    // independent across a twelve-texel range. All-channel encoding reduces
    // to the robust scalar field while retaining the same atlas and shader.
    let contours: Vec<_> = contour_ranges(segments)
        .into_iter()
        .map(|range| {
            let count = range.len();
            let corners = (0..count)
                .filter(|&local| {
                    let previous = range.start + (local + count - 1) % count;
                    let current = range.start + local;
                    dot(
                        tangent(segments[previous], true),
                        tangent(segments[current], false),
                    ) < CORNER_COSINE
                })
                .collect::<Vec<_>>();
            (range, corners)
        })
        .collect();
    if contours.len() > MAX_COLOURED_CONTOURS
        || segments.len() > MAX_COLOURED_SEGMENTS
        || contours
            .iter()
            .map(|(_, corners)| corners.len())
            .sum::<usize>()
            > MAX_COLOURED_CORNERS
    {
        return masks;
    }
    for (range, corners) in contours {
        let count = range.len();
        if corners.len() < 2 {
            continue;
        }
        let mut colors: Vec<_> = (0..corners.len())
            .map(|index| [CYAN, MAGENTA, YELLOW][index % 3])
            .collect();
        if colors.last() == colors.first() {
            let previous = colors[colors.len() - 2];
            let last = colors.len() - 1;
            colors[last] = if previous != MAGENTA { MAGENTA } else { YELLOW };
        }
        for (span, &start) in corners.iter().enumerate() {
            let end = corners[(span + 1) % corners.len()];
            let mut local = start;
            loop {
                masks[range.start + local] = colors[span];
                local = (local + 1) % count;
                if local == end {
                    break;
                }
            }
        }
    }
    masks
}

pub struct MsdfRenderer {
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
    units_per_em: f32,
    kind: FieldKind,
}

impl MsdfRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_with_kind(gl, font, layout, FieldKind::Msdf)
    }

    fn new_with_kind(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        kind: FieldKind,
    ) -> Result<Self> {
        let atlas = Atlas::build(font, layout.glyphs.iter().map(|glyph| glyph.glyph_id), kind)?;
        let (program, vao, buffer, texture) = unsafe {
            let program = match kind {
                FieldKind::Msdf => create_msdf_program(&gl)?,
                FieldKind::Displacement => create_displacement_program(&gl)?,
                FieldKind::UnitNormal => create_unit_normal_program(&gl)?,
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
            super::configure_atlas_sampler(&gl, glow::LINEAR);
            upload(&gl, &atlas, kind);
            (program, vao, buffer, texture)
        };
        let mut renderer = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            buffer,
            texture,
            atlas,
            instances: Vec::new(),
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
            units_per_em: f32::from(font.summary().units_per_em),
            kind,
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Multi-channel SDF",
            description: "Continuous-outline RGB8 edge-coloured distance atlas",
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
            let ids = self
                .atlas
                .built_glyphs
                .iter()
                .copied()
                .chain(layout.glyphs.iter().map(|glyph| glyph.glyph_id));
            self.atlas = Atlas::build(font, ids, self.kind)?;
            unsafe {
                self.gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
                upload(&self.gl, &self.atlas, self.kind);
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
        let design_to_units = self.units_per_em / DESIGN_PX;
        for glyph in &scene.glyphs {
            let Some(atlas_glyph) = self.atlas.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            let rect = atlas_glyph.design_rect;
            self.instances.push(Instance {
                rect: [
                    rect[0] * design_to_units,
                    -rect[1] * design_to_units,
                    rect[2] * design_to_units,
                    -rect[3] * design_to_units,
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
        let (texture_label, bytes_per_texel, instance_label) = match self.kind {
            FieldKind::Msdf => ("continuous-outline MSDF RGB8 atlas", 3, "MSDF instances"),
            FieldKind::Displacement => (
                "signed displacement RGB10 atlas",
                4,
                "signed displacement instances",
            ),
            FieldKind::UnitNormal => (
                "unit-normal SDF RGB10 atlas",
                4,
                "unit-normal SDF instances",
            ),
        };
        self.ledger.set(
            ResourceKind::Texture,
            texture_label,
            self.atlas.pixels.len() * bytes_per_texel,
        );
        self.ledger.set(
            ResourceKind::VertexBuffer,
            instance_label,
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
            gpu_elapsed: timer.latest(),
            glyphs: self.instances.len(),
            draw_calls: u32::from(!self.instances.is_empty()),
            triangles: self.instances.len() * 2,
            gpu_bytes: self.ledger.gpu_bytes(),
        }
    }
}

impl Renderer for MsdfRenderer {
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

pub struct DisplacementFieldRenderer(MsdfRenderer);

impl DisplacementFieldRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(MsdfRenderer::new_with_kind(
            gl,
            font,
            layout,
            FieldKind::Displacement,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Signed displacement field",
            description: "Transform-aware RGB10 closest-outline vector atlas",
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

impl Renderer for DisplacementFieldRenderer {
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

pub struct UnitNormalSdfRenderer(MsdfRenderer);

impl UnitNormalSdfRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(MsdfRenderer::new_with_kind(
            gl,
            font,
            layout,
            FieldKind::UnitNormal,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Unit-normal SDF",
            description: "One-fetch RGB10 signed distance and covariant unit normal",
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

impl Renderer for UnitNormalSdfRenderer {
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

impl Drop for MsdfRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.buffer);
            self.gl.delete_texture(self.texture);
        }
    }
}

unsafe fn upload(gl: &glow::Context, atlas: &Atlas, kind: FieldKind) {
    unsafe {
        match kind {
            FieldKind::Msdf => {
                let pixels: Vec<[u8; 3]> = atlas
                    .pixels
                    .iter()
                    .map(|pixel| pixel.map(|value| (value * 255.0).round() as u8))
                    .collect();
                gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RGB8 as i32,
                    atlas.width as i32,
                    atlas.height as i32,
                    0,
                    glow::RGB,
                    glow::UNSIGNED_BYTE,
                    PixelUnpackData::Slice(Some(bytemuck::cast_slice(&pixels))),
                );
                gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            }
            FieldKind::Displacement | FieldKind::UnitNormal => gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGB10 as i32,
                atlas.width as i32,
                atlas.height as i32,
                0,
                glow::RGB,
                glow::FLOAT,
                PixelUnpackData::Slice(Some(bytemuck::cast_slice(&atlas.pixels))),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square() -> Vec<Segment> {
        vec![
            Segment::line([0.0, 0.0], [1.0, 0.0]),
            Segment::line([1.0, 0.0], [1.0, 1.0]),
            Segment::line([1.0, 1.0], [0.0, 1.0]),
            Segment::line([0.0, 1.0], [0.0, 0.0]),
        ]
    }

    #[test]
    fn disconnected_segments_recover_contours() {
        let mut segments = square();
        segments.extend(square().into_iter().map(|segment| {
            Segment::line(
                [segment.p0()[0] + 3.0, segment.p0()[1]],
                [segment.p2()[0] + 3.0, segment.p2()[1]],
            )
        }));
        assert_eq!(contour_ranges(&segments), [0..4, 4..8]);
    }

    #[test]
    fn square_changes_colour_at_every_corner() {
        let segments = square();
        let masks = edge_masks(&segments);
        for index in 0..masks.len() {
            assert_ne!(masks[index], masks[(index + 1) % masks.len()]);
            assert_eq!(masks[index].count_ones(), 2);
        }
    }

    #[test]
    fn smooth_quadratic_loop_keeps_all_channels() {
        let k = 0.552_284_8;
        let segments = vec![
            Segment::quadratic([1.0, 0.0], [1.0, k], [0.0, 1.0]),
            Segment::quadratic([0.0, 1.0], [-k, 1.0], [-1.0, 0.0]),
            Segment::quadratic([-1.0, 0.0], [-1.0, -k], [0.0, -1.0]),
            Segment::quadratic([0.0, -1.0], [k, -1.0], [1.0, 0.0]),
        ];
        assert!(edge_masks(&segments).iter().all(|&mask| mask == WHITE));
    }

    #[test]
    fn dense_outline_uses_conservative_all_channel_encoding() {
        let count = MAX_COLOURED_SEGMENTS + 1;
        let segments = (0..count)
            .map(|index| {
                let angle0 = std::f32::consts::TAU * index as f32 / count as f32;
                let angle1 = std::f32::consts::TAU * (index + 1) as f32 / count as f32;
                Segment::line([angle0.cos(), angle0.sin()], [angle1.cos(), angle1.sin()])
            })
            .collect::<Vec<_>>();
        assert!(edge_masks(&segments).iter().all(|&mask| mask == WHITE));
    }

    #[test]
    fn channel_median_preserves_scalar_inside_outside_sign() {
        let segments = square();
        let bounds = [0.0, 0.0, 1.0, 1.0];
        let scalar = super::super::make_outline_sdf(&segments, bounds, 1.0);
        let multi = make_msdf(&segments, bounds, 1.0);
        assert_eq!((scalar.width, scalar.height), (multi.width, multi.height));
        for (scalar, channels) in scalar.pixels.iter().zip(multi.pixels) {
            let mut sorted = channels;
            sorted.sort_by(f32::total_cmp);
            assert_eq!(*scalar >= 0.5, sorted[1] >= 0.5);
        }
    }

    #[test]
    fn displacement_field_stores_nearest_vector_and_winding_sign() {
        let field = make_displacement_field(&square(), [0.0, 0.0, 1.0, 1.0], 96.0);
        // With a one-to-one design scale and fourteen pixels of padding, this
        // sample is 0.5 units inside the square's left edge.
        let sample = field.pixels[14 * field.width + 14];
        let dx = (sample[0] - 0.5) * (2.0 * SPREAD as f32);
        let dy = (sample[1] - 0.5) * (2.0 * SPREAD as f32);
        assert!(
            ((dx * dx + dy * dy).sqrt() - 0.5).abs() < 1.0e-5,
            "unexpected displacement [{dx}, {dy}]"
        );
        assert!(sample[2] > 0.5);
        assert_eq!(field.pixels[0], [1.0, 0.5, 0.0]);
    }

    #[test]
    fn unit_normal_field_separates_direction_from_signed_distance() {
        let field = make_unit_normal_field(&square(), [0.0, 0.0, 1.0, 1.0], 96.0);
        let sample = field.pixels[14 * field.width + 14];
        let nx = sample[0] * 2.0 - 1.0;
        let ny = sample[1] * 2.0 - 1.0;
        assert!(((nx * nx + ny * ny).sqrt() - 1.0).abs() < 1.0e-5);
        assert!(sample[2] > 0.5, "inside signed distance must be positive");
        assert_eq!(field.pixels[0], [1.0, 0.5, 0.0]);
    }
}
