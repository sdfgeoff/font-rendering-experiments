//! Focused, windowless accuracy checks for the new area experiments.
//!
//! Run this integration binary separately from `offscreen_render`: winit permits
//! only one event loop per process. The CPU oracle resolves the nonzero fill and
//! uses f64 screen-space rational quadratics, including the full projective map.
//! Counting x-sample centres in each scanline span is exactly the same point
//! grid as testing every point, without its quadratic running cost. Compare
//! 32x32 with 64x64, then adapt through 128--1024 if convergence requires it.

use std::{ffi::CString, num::NonZeroU32, path::Path, sync::Arc};

use analytic_outline::{OutlineStore, Segment};
use bilinear_area_renderer::BilinearAreaRenderer;
use edge_flux_renderer::EdgeFluxRenderer;
use event_flux_renderer::EventFluxRenderer;
use glow::{HasContext as _, PixelPackData};
use glutin::{
    config::{ConfigTemplateBuilder, GlConfig as _},
    context::{ContextApi, ContextAttributesBuilder, NotCurrentGlContext as _, Version},
    display::{GetGlDisplay as _, GlDisplay as _},
    surface::{PbufferSurface, SurfaceAttributesBuilder},
};
use glutin_winit::DisplayBuilder;
use text_render_core::{
    Camera, FontData, GlyphInstance, GlyphScene, Layout, RenderFrame, Renderer, SceneGlyph,
    identity_matrix, orthographic_camera,
};
use winit::event_loop::EventLoop;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;

const WIDTH: usize = 160;
const HEIGHT: usize = 160;

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    px: f32,
    phase: [f32; 2],
    // Row-major 2D transform, applied after font units become pixel units.
    linear: [f32; 4],
    perspective: bool,
}

const CASES: &[Case] = &[
    Case {
        name: "tiny1",
        px: 1.0,
        phase: [0.25, 0.375],
        linear: [1.0, 0.0, 0.0, 1.0],
        perspective: false,
    },
    Case {
        name: "tiny2",
        px: 2.0,
        phase: [0.75, 0.875],
        linear: [1.0, 0.0, 0.0, 1.0],
        perspective: false,
    },
    Case {
        name: "tiny4",
        px: 4.0,
        phase: [0.0, 0.0],
        linear: [1.0, 0.0, 0.0, 1.0],
        perspective: false,
    },
    Case {
        name: "tiny8-phase-a",
        px: 8.0,
        phase: [0.25, 0.375],
        linear: [1.0, 0.0, 0.0, 1.0],
        perspective: false,
    },
    Case {
        name: "tiny8-phase-b",
        px: 8.0,
        phase: [0.75, 0.875],
        linear: [1.0, 0.0, 0.0, 1.0],
        perspective: false,
    },
    Case {
        name: "tiny12",
        px: 12.0,
        phase: [0.125, 0.625],
        linear: [1.0, 0.0, 0.0, 1.0],
        perspective: false,
    },
    Case {
        name: "normal48",
        px: 48.0,
        phase: [0.25, 0.375],
        linear: [1.0, 0.0, 0.0, 1.0],
        perspective: false,
    },
    Case {
        name: "magnified384-crop",
        px: 384.0,
        phase: [0.25, 0.375],
        linear: [1.0, 0.0, 0.0, 1.0],
        perspective: false,
    },
    Case {
        name: "magnified768-crop",
        px: 768.0,
        phase: [0.25, 0.375],
        linear: [1.0, 0.0, 0.0, 1.0],
        perspective: false,
    },
    Case {
        name: "rotated32",
        px: 32.0,
        phase: [0.25, 0.375],
        linear: [0.70710677, -0.70710677, 0.70710677, 0.70710677],
        perspective: false,
    },
    Case {
        name: "sheared16",
        px: 16.0,
        phase: [0.25, 0.375],
        linear: [1.7, 0.65, 0.15, 0.7],
        perspective: false,
    },
    Case {
        name: "mirrored16",
        px: 16.0,
        phase: [0.25, 0.375],
        linear: [-1.0, 0.0, 0.0, 1.0],
        perspective: false,
    },
];

#[test]
fn area_experiments_against_converged_cpu() {
    validate_oracle_known_regions();
    let (gl, _context, _surface) = create_context();
    unsafe {
        gl.viewport(0, 0, WIDTH as i32, HEIGHT as i32);
        gl.clear_color(0.0, 0.0, 0.0, 0.0);
        gl.disable(glow::MULTISAMPLE);
        gl.disable(glow::DEPTH_TEST);
        gl.disable(glow::CULL_FACE);
        gl.enable(glow::BLEND);
        gl.blend_equation(glow::FUNC_ADD);
        gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
        assert_eq!(gl.get_parameter_i32(glow::SAMPLES), 0);
        eprintln!(
            "AREA_GPU,{},{}",
            gl.get_parameter_string(glow::RENDERER),
            gl.get_parameter_string(glow::VERSION)
        );
    }
    eprintln!(
        "AREA_HEADER,font,glyph,case,method,reference_grid,edge_mae,max_alpha_error,energy_error_percent,flux_edge_mae,flux_max_error"
    );
    let mut violations = Vec::new();
    for (font_name, character) in [
        ("DejaVuSans.ttf", 'S'),
        ("DejaVuSerif-Italic.ttf", 'f'),
        ("DancingScript[wght].ttf", 'g'),
        ("RubikDirt-Regular.ttf", 'R'),
        ("UnifrakturCook-Bold.ttf", 'a'),
        ("ipag.ttf", '語'),
    ] {
        let font = FontData::load(font_path(font_name), 0).unwrap();
        let glyph_id = font
            .face()
            .glyph_index(character)
            .expect("actual corpus character must exist")
            .0;
        let store = OutlineStore::build(&font, [glyph_id]);
        let outline = store.glyphs[&glyph_id];
        let segments =
            &store.segments[outline.segment_start..outline.segment_start + outline.segment_count];
        assert_eq!(
            store.cubic_segments, 0,
            "this oracle corpus must contain original quadratics, not approximated cubics"
        );
        let layout = Layout {
            glyphs: vec![GlyphInstance {
                glyph_id,
                x: 0.0,
                baseline_y: 0.0,
                px: 48.0,
            }],
            ..Layout::default()
        };
        let mut renderers: Vec<(&str, Box<dyn Renderer>)> = vec![
            (
                "edge-flux",
                Box::new(EdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap()),
            ),
            (
                "event-flux",
                Box::new(EventFluxRenderer::new(gl.clone(), &font, &layout).unwrap()),
            ),
            (
                "bilinear-area",
                Box::new(BilinearAreaRenderer::new(gl.clone(), &font, &layout).unwrap()),
            ),
        ];
        let mut cases = CASES.to_vec();
        if font_name == "DejaVuSans.ttf" {
            cases.push(Case {
                name: "perspective32",
                px: 32.0,
                phase: [0.25, 0.375],
                linear: [1.0, 0.0, 0.0, 1.0],
                perspective: true,
            });
        }
        for case in cases {
            let (glyph, frame) = scene_case(&font, glyph_id, outline.bounds, segments, case);
            let homography = screen_homography(glyph.model, frame.camera);
            let projected: Vec<_> = segments
                .iter()
                .map(|segment| ProjectedCurve::new(*segment, homography))
                .collect();
            let cpu32 = sampled_scanlines(&projected, 32);
            let cpu64 = sampled_scanlines(&projected, 64);
            let convergence = errors(&cpu32, &cpu64);
            report(
                font_name,
                character,
                case.name,
                "cpu32-vs-cpu64",
                64,
                convergence,
                Errors::default(),
            );
            // Dense, nearly aligned CJK stems can alias even a 64x64 grid.
            // Increase oracle resolution rather than relaxing its accuracy gate.
            let (reference, reference_grid) =
                if convergence.edge_mae > 0.75 || convergence.maximum > 3 {
                    let mut previous = sampled_scanlines(&projected, 128);
                    let mut grid = 256;
                    loop {
                        let fine = sampled_scanlines(&projected, grid);
                        let fine_convergence = errors(&previous, &fine);
                        report(
                            font_name,
                            character,
                            case.name,
                            &format!("cpu{}-vs-cpu{grid}", grid / 2),
                            grid,
                            fine_convergence,
                            Errors::default(),
                        );
                        if fine_convergence.edge_mae <= 0.75 && fine_convergence.maximum <= 3 {
                            break (fine, grid);
                        }
                        if grid >= 1024 {
                            violations.push(format!(
                                "CPU convergence {font_name} {}: {fine_convergence:?}",
                                case.name
                            ));
                            break (fine, grid);
                        }
                        previous = fine;
                        grid *= 2;
                    }
                } else {
                    (cpu64, 64)
                };
            if case.perspective {
                // A separate inverse-projective implementation guards the oracle
                // against accidentally making the shader's local-affine assumption.
                let direct = inverse_sampled_reference(segments, homography, 32);
                let agreement = errors(&direct, &cpu32);
                assert!(
                    agreement.edge_mae < 0.03 && agreement.maximum <= 1,
                    "rational scanlines disagree with inverse homography: {agreement:?}"
                );
            }
            let scene = GlyphScene {
                glyphs: vec![glyph],
            };
            let reference_name = format!("cpu{reference_grid}");
            let mut images = vec![(reference_name.as_str(), reference.clone())];
            let mut baseline = Vec::new();
            let mut baseline_error = Errors::default();
            for (name, renderer) in &mut renderers {
                renderer.update_scene(&scene);
                let actual = render_alpha(&gl, renderer.as_mut(), frame);
                let error = errors(&actual, &reference);
                if *name == "edge-flux" {
                    baseline = actual.clone();
                    baseline_error = error;
                }
                let flux_difference = errors(&actual, &baseline);
                report(
                    font_name,
                    character,
                    case.name,
                    name,
                    reference_grid,
                    error,
                    flux_difference,
                );
                assert!(
                    actual.iter().any(|alpha| *alpha > 0),
                    "{name} lost {font_name} {}",
                    case.name
                );
                if *name == "event-flux" {
                    // Gate against the nonzero-fill CPU oracle. Baseline agreement
                    // is diagnostic only: old Flux has cancellation artifacts in
                    // some magnified crops that the event formulation can fix.
                    if error.edge_mae > baseline_error.edge_mae + 0.65
                        || u16::from(error.maximum) > u16::from(baseline_error.maximum) + 8
                        || error.edge_mae > 1.5
                        || error.maximum > 5
                    {
                        violations.push(format!("event-flux regression {font_name} {}: CPU {error:?}, baseline {baseline_error:?}, difference {flux_difference:?}", case.name));
                    }
                }
                if *name == "bilinear-area" && case.px <= 48.0 && !case.perspective {
                    // This approximation deliberately blurs edges; its meaningful
                    // invariant is integrated pixel energy for an uncropped glyph.
                    // Allow source rasterization error plus a few 8-bit rounding
                    // units, without presenting its edge error as exact coverage.
                    let expected_energy: u64 = reference.iter().map(|v| u64::from(*v)).sum();
                    let actual_energy: u64 = actual.iter().map(|v| u64::from(*v)).sum();
                    if actual_energy.abs_diff(expected_energy) as f64
                        > expected_energy as f64 * 0.03 + 4.0
                    {
                        violations.push(format!("bilinear-area energy loss {font_name} {}: expected {expected_energy}, actual {actual_energy}", case.name));
                    }
                }
                images.push((name, actual));
            }
            if matches!(
                case.name,
                "tiny8-phase-a"
                    | "magnified384-crop"
                    | "magnified768-crop"
                    | "rotated32"
                    | "perspective32"
            ) {
                save_strip(font_name, character, case.name, &images);
            }
        }
    }
    validate_atlas_growth(&gl);
    assert!(
        violations.is_empty(),
        "{} accuracy gates failed:\n{}",
        violations.len(),
        violations.join("\n")
    );
}

fn validate_oracle_known_regions() {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let rectangle = |corners: [[f32; 2]; 4]| -> Vec<Segment> {
        corners
            .iter()
            .zip(corners.iter().cycle().skip(1))
            .map(|(a, b)| Segment::line(*a, *b))
            .collect()
    };
    let outer = rectangle([[3.25, 4.5], [9.25, 4.5], [9.25, 10.5], [3.25, 10.5]]);
    let hole = rectangle([[4.25, 5.5], [4.25, 7.5], [6.25, 7.5], [6.25, 5.5]]);
    let same_direction_inner = rectangle([[4.25, 5.5], [6.25, 5.5], [6.25, 7.5], [4.25, 7.5]]);
    for (extra, area) in [(hole, 32.0), (same_direction_inner, 36.0)] {
        let curves: Vec<_> = outer
            .iter()
            .chain(&extra)
            .map(|s| ProjectedCurve::new(*s, identity))
            .collect();
        let image = sampled_scanlines(&curves, 32);
        let energy: u64 = image.iter().map(|v| u64::from(*v)).sum();
        // Every partially covered pixel rounds by at most half an alpha unit;
        // filled area itself is known independently of the scanline oracle.
        let boundary_pixels = image.iter().filter(|v| **v > 0 && **v < 255).count();
        assert!((energy as f64 - area * 255.0).abs() <= boundary_pixels as f64 * 0.5);
        let center = image[6 * WIDTH + 5];
        assert_eq!(
            center,
            if area == 32.0 { 0 } else { 255 },
            "CPU oracle must resolve nonzero fill, not clamp winding area"
        );
    }
}

fn validate_atlas_growth(gl: &Arc<glow::Context>) {
    let font = FontData::load(font_path("DejaVuSans.ttf"), 0).unwrap();
    let glyph_id = font.face().glyph_index('S').unwrap().0;
    let store = OutlineStore::build(&font, [glyph_id]);
    let outline = store.glyphs[&glyph_id];
    let segments =
        &store.segments[outline.segment_start..outline.segment_start + outline.segment_count];
    let single = Layout {
        glyphs: vec![GlyphInstance {
            glyph_id,
            x: 0.0,
            baseline_y: 0.0,
            px: 48.0,
        }],
        ..Layout::default()
    };
    let expanded = Layout {
        glyphs: "SM@RBW"
            .chars()
            .map(|c| GlyphInstance {
                glyph_id: font.face().glyph_index(c).unwrap().0,
                x: 0.0,
                baseline_y: 0.0,
                px: 48.0,
            })
            .collect(),
        ..Layout::default()
    };
    let cases: Vec<_> = CASES
        .iter()
        .copied()
        .filter(|c| matches!(c.name, "tiny1" | "tiny2" | "tiny8-phase-a" | "rotated32"))
        .collect();
    let renderers: Vec<(&str, Box<dyn Renderer>)> = vec![
        (
            "event-flux",
            Box::new(EventFluxRenderer::new(gl.clone(), &font, &single).unwrap()),
        ),
        (
            "bilinear-area",
            Box::new(BilinearAreaRenderer::new(gl.clone(), &font, &single).unwrap()),
        ),
    ];
    for (name, mut renderer) in renderers {
        let before: Vec<_> = cases
            .iter()
            .map(|case| {
                let (glyph, frame) = scene_case(&font, glyph_id, outline.bounds, segments, *case);
                renderer.update_scene(&GlyphScene {
                    glyphs: vec![glyph],
                });
                render_alpha(gl, renderer.as_mut(), frame)
            })
            .collect();
        renderer.prepare(&font, &expanded).unwrap();
        for (case, before) in cases.iter().zip(&before) {
            let (glyph, frame) = scene_case(&font, glyph_id, outline.bounds, segments, *case);
            renderer.update_scene(&GlyphScene {
                glyphs: vec![glyph],
            });
            let after = render_alpha(gl, renderer.as_mut(), frame);
            let change = errors(&after, before);
            eprintln!(
                "AREA_ATLAS,{name},{},{:.6},{},{:.6}",
                case.name, change.edge_mae, change.maximum, change.energy_percent
            );
            if name == "event-flux" {
                assert!(
                    change.maximum <= 1,
                    "outline atlas growth changed unchanged glyph coverage: {change:?}"
                );
            }
            // A repacked bitmap can change the phase of its downsampled mip grid,
            // so bitwise equality is not a valid requirement for that technique.
            // Require no coverage beyond a conservative glyph+filter footprint.
            let h = screen_homography(glyph.model, frame.camera);
            let projected: Vec<_> = segments
                .iter()
                .map(|s| ProjectedCurve::new(*s, h))
                .collect();
            let left = projected
                .iter()
                .map(|c| c.x_bounds[0])
                .fold(f64::INFINITY, f64::min)
                - 2.0;
            let right = projected
                .iter()
                .map(|c| c.x_bounds[1])
                .fold(f64::NEG_INFINITY, f64::max)
                + 2.0;
            let top = projected
                .iter()
                .map(|c| c.y_bounds[0])
                .fold(f64::INFINITY, f64::min)
                - 2.0;
            let bottom = projected
                .iter()
                .map(|c| c.y_bounds[1])
                .fold(f64::NEG_INFINITY, f64::max)
                + 2.0;
            let added_leak: u64 = after
                .iter()
                .enumerate()
                .filter(|(i, _)| {
                    let x = (i % WIDTH) as f64 + 0.5;
                    let y = (i / WIDTH) as f64 + 0.5;
                    x < left || x > right || y < top || y > bottom
                })
                .map(|(i, alpha)| u64::from(alpha.saturating_sub(before[i])))
                .sum();
            // A changed mip phase can move a final 1/255 rounding unit across
            // this conservative support boundary; larger new tails are suspect.
            assert!(
                added_leak <= 1,
                "{name} leaked outside the glyph footprint after atlas growth"
            );
            if case.name == "rotated32" {
                save_strip(
                    "DejaVuSans.ttf",
                    'S',
                    &format!("{name}-atlas-growth"),
                    &[("alone", before.clone()), ("repacked", after)],
                );
            }
        }
        // Preparation is called through the same trait object as the GUI. This
        // catches wrappers that accidentally inherit the trait's default no-op.
        let added_id = font.face().glyph_index('@').unwrap().0;
        let added = OutlineStore::build(&font, [added_id]);
        let added_outline = added.glyphs[&added_id];
        let added_segments = &added.segments[added_outline.segment_start
            ..added_outline.segment_start + added_outline.segment_count];
        let case = *CASES.iter().find(|case| case.name == "normal48").unwrap();
        let (glyph, frame) =
            scene_case(&font, added_id, added_outline.bounds, added_segments, case);
        renderer.update_scene(&GlyphScene {
            glyphs: vec![glyph],
        });
        let image = render_alpha(gl, renderer.as_mut(), frame);
        assert!(
            image.iter().filter(|alpha| **alpha > 8).count() > 50,
            "{name} did not prepare the newly added @ glyph"
        );
    }
}

fn scene_case(
    font: &FontData,
    glyph_id: u16,
    bounds: [f32; 4],
    segments: &[Segment],
    case: Case,
) -> (SceneGlyph, RenderFrame) {
    let scale = case.px / f32::from(font.summary().units_per_em);
    let mut centre = [bounds[0] + bounds[2] * 0.5, bounds[1] + bounds[3] * 0.5];
    if case.px > 160.0 {
        // Centre a true curve point in the fixed-size crop, rather than sampling
        // only a glyph interior when the glyph is larger than the framebuffer.
        let segment = segments
            .iter()
            .find(|segment| segment.is_quadratic())
            .unwrap_or(&segments[0]);
        let p0 = segment.p0();
        let p1 = if segment.is_quadratic() {
            segment.control()
        } else {
            [
                (p0[0] + segment.p2()[0]) * 0.5,
                (p0[1] + segment.p2()[1]) * 0.5,
            ]
        };
        let p2 = segment.p2();
        centre = [
            (p0[0] + 2.0 * p1[0] + p2[0]) * 0.25,
            (p0[1] + 2.0 * p1[1] + p2[1]) * 0.25,
        ];
    }
    let a = case.linear[0] * scale;
    let b = case.linear[2] * scale;
    let c = -case.linear[1] * scale;
    let d = -case.linear[3] * scale;
    let mut model = identity_matrix();
    model[0] = a;
    model[1] = b;
    model[4] = c;
    model[5] = d;
    model[12] = WIDTH as f32 * 0.5 + case.phase[0] - a * centre[0] - c * centre[1];
    model[13] = HEIGHT as f32 * 0.5 + case.phase[1] - b * centre[0] - d * centre[1];
    let mut camera = orthographic_camera([WIDTH as u32, HEIGHT as u32]);
    if case.perspective {
        let angle = 0.9_f32;
        let (sin, cos) = angle.sin_cos();
        let focal = 1.0 / (50.0_f32.to_radians() * 0.5).tan();
        let distance = 3.0;
        let world_scale = scale * 2.0 * distance / (HEIGHT as f32 * focal);
        model = identity_matrix();
        model[0] = cos * world_scale;
        model[2] = -sin * world_scale;
        model[5] = world_scale;
        model[12] = -model[0] * centre[0] + case.phase[0] * 2.0 * distance / (WIDTH as f32 * focal);
        model[13] =
            -model[5] * centre[1] - case.phase[1] * 2.0 * distance / (HEIGHT as f32 * focal);
        model[14] = -model[2] * centre[0];
        let mut view = identity_matrix();
        view[14] = -distance;
        let near = 0.1;
        let far = 20.0;
        camera = Camera {
            view,
            projection: [
                focal,
                0.0,
                0.0,
                0.0,
                0.0,
                focal,
                0.0,
                0.0,
                0.0,
                0.0,
                (far + near) / (near - far),
                -1.0,
                0.0,
                0.0,
                2.0 * far * near / (near - far),
                0.0,
            ],
        };
    }
    (
        SceneGlyph {
            glyph_id,
            model,
            color: [1.0; 4],
            order: 0,
        },
        RenderFrame {
            camera,
            viewport_px: [WIDTH as u32, HEIGHT as u32],
        },
    )
}

type Homography = [[f64; 3]; 3];

fn multiply(a: [f64; 16], b: [f64; 16]) -> [f64; 16] {
    let mut output = [0.0; 16];
    for c in 0..4 {
        for r in 0..4 {
            for k in 0..4 {
                output[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
            }
        }
    }
    output
}

fn screen_homography(model: [f32; 16], camera: Camera) -> Homography {
    let m = multiply(
        camera.projection.map(f64::from),
        multiply(camera.view.map(f64::from), model.map(f64::from)),
    );
    let indices = [0, 4, 12];
    [
        indices.map(|i| WIDTH as f64 * 0.5 * (m[i] + m[i + 3])),
        indices.map(|i| HEIGHT as f64 * 0.5 * (m[i + 3] - m[i + 1])),
        indices.map(|i| m[i + 3]),
    ]
}

fn map_homogeneous(h: Homography, point: [f64; 2]) -> [f64; 3] {
    h.map(|row| row[0] * point[0] + row[1] * point[1] + row[2])
}

fn inverse(h: Homography) -> Homography {
    let [a, b, c] = h[0];
    let [d, e, f] = h[1];
    let [g, j, k] = h[2];
    let det = a * (e * k - f * j) - b * (d * k - f * g) + c * (d * j - e * g);
    assert!(det.abs() > 1.0e-14);
    [
        [e * k - f * j, c * j - b * k, b * f - c * e],
        [f * g - d * k, a * k - c * g, c * d - a * f],
        [d * j - e * g, b * g - a * j, a * e - b * d],
    ]
    .map(|row| row.map(|v| v / det))
}

#[derive(Clone)]
struct ProjectedCurve {
    // Polynomial coefficients c + b*t + a*t*t of homogeneous x, y, w.
    c: [f64; 3],
    b: [f64; 3],
    a: [f64; 3],
    y_bounds: [f64; 2],
    x_bounds: [f64; 2],
}

impl ProjectedCurve {
    fn new(segment: Segment, h: Homography) -> Self {
        let start = segment.p0().map(f64::from);
        let end = segment.p2().map(f64::from);
        let control = if segment.is_quadratic() {
            segment.control().map(f64::from)
        } else {
            [(start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5]
        };
        let p0 = map_homogeneous(h, start);
        let p1 = map_homogeneous(h, control);
        let p2 = map_homogeneous(h, end);
        assert!(
            [p0[2], p1[2], p2[2]].iter().all(|w| *w > 0.0),
            "oracle cases must stay in front of the projective horizon"
        );
        let x = [p0[0] / p0[2], p1[0] / p1[2], p2[0] / p2[2]];
        let y = [p0[1] / p0[2], p1[1] / p1[2], p2[1] / p2[2]];
        Self {
            c: p0,
            b: std::array::from_fn(|i| 2.0 * (p1[i] - p0[i])),
            a: std::array::from_fn(|i| p0[i] - 2.0 * p1[i] + p2[i]),
            y_bounds: [
                y.into_iter().fold(f64::INFINITY, f64::min),
                y.into_iter().fold(f64::NEG_INFINITY, f64::max),
            ],
            x_bounds: [
                x.into_iter().fold(f64::INFINITY, f64::min),
                x.into_iter().fold(f64::NEG_INFINITY, f64::max),
            ],
        }
    }

    fn crossings(&self, y: f64, output: &mut Vec<(f64, i32)>) {
        if y < self.y_bounds[0] || y > self.y_bounds[1] {
            return;
        }
        let roots = roots(
            self.a[1] - y * self.a[2],
            self.b[1] - y * self.b[2],
            self.c[1] - y * self.c[2],
        );
        for t in roots.into_iter().flatten() {
            if !(-1.0e-10..=1.0 + 1.0e-10).contains(&t) {
                continue;
            }
            let p: [f64; 3] = std::array::from_fn(|i| (self.a[i] * t + self.b[i]) * t + self.c[i]);
            let dy =
                (2.0 * self.a[1] * t + self.b[1]) * p[2] - p[1] * (2.0 * self.a[2] * t + self.b[2]);
            if dy.abs() <= 1.0e-12 {
                continue;
            }
            if (t <= 1.0e-10 && dy < 0.0) || (t >= 1.0 - 1.0e-10 && dy > 0.0) {
                continue;
            }
            output.push((p[0] / p[2], if dy > 0.0 { 1 } else { -1 }));
        }
    }
}

fn roots(a: f64, b: f64, c: f64) -> [Option<f64>; 2] {
    let scale = a.abs().max(b.abs()).max(c.abs()).max(1.0);
    if a.abs() < 1.0e-13 * scale {
        return [
            if b.abs() > 1.0e-13 * scale {
                Some(-c / b)
            } else {
                None
            },
            None,
        ];
    }
    let discriminant = b * b - 4.0 * a * c;
    if discriminant < 0.0 {
        return [None, None];
    }
    let q = -0.5 * (b + discriminant.sqrt().copysign(b));
    if q.abs() < 1.0e-20 {
        return [Some(-b / (2.0 * a)), None];
    }
    let r0 = q / a;
    let r1 = c / q;
    [
        Some(r0),
        if (r1 - r0).abs() > 1.0e-12 {
            Some(r1)
        } else {
            None
        },
    ]
}

fn sampled_scanlines(curves: &[ProjectedCurve], grid: usize) -> Vec<u8> {
    let mut counts = vec![0_u32; WIDTH * HEIGHT];
    let mut crossings = Vec::with_capacity(curves.len() * 2);
    let first_y = curves
        .iter()
        .map(|curve| curve.y_bounds[0])
        .fold(f64::INFINITY, f64::min)
        .floor()
        .clamp(0.0, HEIGHT as f64) as usize;
    let last_y = curves
        .iter()
        .map(|curve| curve.y_bounds[1])
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil()
        .clamp(0.0, HEIGHT as f64) as usize;
    for y in first_y..last_y {
        for sy in 0..grid {
            let sample_y = y as f64 + (sy as f64 + 0.5) / grid as f64;
            crossings.clear();
            for curve in curves {
                curve.crossings(sample_y, &mut crossings);
            }
            crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut winding = 0;
            let mut previous = 0.0;
            for &(x, delta) in &crossings {
                if winding != 0 {
                    add_span(&mut counts[y * WIDTH..(y + 1) * WIDTH], previous, x, grid);
                }
                winding += delta;
                previous = x;
            }
            assert_eq!(
                winding, 0,
                "closed outline has unbalanced crossings at y={sample_y}"
            );
        }
    }
    counts
        .into_iter()
        .map(|v| (v as f64 * 255.0 / (grid * grid) as f64).round() as u8)
        .collect()
}

fn add_span(row: &mut [u32], left: f64, right: f64, grid: usize) {
    // k's sample centre is (k + 0.5)/grid. These are the integer bounds
    // for left <= sample < right, clipped to the viewport sample lattice.
    let first = (left * grid as f64 - 0.5)
        .ceil()
        .clamp(0.0, (WIDTH * grid) as f64) as usize;
    let last = (right * grid as f64 - 0.5)
        .ceil()
        .clamp(0.0, (WIDTH * grid) as f64) as usize;
    if first >= last {
        return;
    }
    for (x, count) in row
        .iter_mut()
        .enumerate()
        .take((last - 1) / grid + 1)
        .skip(first / grid)
    {
        *count += (last.min((x + 1) * grid) - first.max(x * grid)) as u32;
    }
}

fn inverse_sampled_reference(segments: &[Segment], h: Homography, grid: usize) -> Vec<u8> {
    let inv = inverse(h);
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let font_curves: Vec<_> = segments
        .iter()
        .map(|segment| ProjectedCurve::new(*segment, identity))
        .collect();
    let projected: Vec<_> = segments
        .iter()
        .map(|segment| ProjectedCurve::new(*segment, h))
        .collect();
    let min_x = projected
        .iter()
        .map(|c| c.x_bounds[0])
        .fold(f64::INFINITY, f64::min)
        .floor()
        .max(0.0) as usize;
    let max_x = projected
        .iter()
        .map(|c| c.x_bounds[1])
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil()
        .min(WIDTH as f64) as usize;
    let min_y = projected
        .iter()
        .map(|c| c.y_bounds[0])
        .fold(f64::INFINITY, f64::min)
        .floor()
        .max(0.0) as usize;
    let max_y = projected
        .iter()
        .map(|c| c.y_bounds[1])
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil()
        .min(HEIGHT as f64) as usize;
    let mut output = vec![0_u8; WIDTH * HEIGHT];
    let mut crossings = Vec::new();
    for y in min_y..max_y {
        for x in min_x..max_x {
            let mut count = 0;
            for sy in 0..grid {
                for sx in 0..grid {
                    let q = map_homogeneous(
                        inv,
                        [
                            x as f64 + (sx as f64 + 0.5) / grid as f64,
                            y as f64 + (sy as f64 + 0.5) / grid as f64,
                        ],
                    );
                    let point = [q[0] / q[2], q[1] / q[2]];
                    crossings.clear();
                    for curve in &font_curves {
                        curve.crossings(point[1], &mut crossings);
                    }
                    let winding: i32 = crossings
                        .iter()
                        .filter(|(crossing_x, _)| *crossing_x > point[0])
                        .map(|(_, direction)| *direction)
                        .sum();
                    count += usize::from(winding != 0);
                }
            }
            output[y * WIDTH + x] = (count as f64 * 255.0 / (grid * grid) as f64).round() as u8;
        }
    }
    output
}

#[derive(Clone, Copy, Debug, Default)]
struct Errors {
    edge_mae: f64,
    maximum: u8,
    energy_percent: f64,
}

fn errors(actual: &[u8], reference: &[u8]) -> Errors {
    assert_eq!(actual.len(), reference.len());
    let mut difference = 0_u64;
    let mut edge_count = 0_u64;
    let mut maximum = 0;
    let mut actual_energy = 0_u64;
    let mut reference_energy = 0_u64;
    for (&a, &r) in actual.iter().zip(reference) {
        let delta = a.abs_diff(r);
        if a != r || (a != 0 && a != 255) || (r != 0 && r != 255) {
            difference += u64::from(delta);
            edge_count += 1;
        }
        maximum = maximum.max(delta);
        actual_energy += u64::from(a);
        reference_energy += u64::from(r);
    }
    Errors {
        edge_mae: difference as f64 / edge_count.max(1) as f64,
        maximum,
        energy_percent: (actual_energy as f64 - reference_energy as f64) * 100.0
            / reference_energy.max(1) as f64,
    }
}

fn report(
    font: &str,
    glyph: char,
    case: &str,
    method: &str,
    reference_grid: usize,
    error: Errors,
    difference: Errors,
) {
    eprintln!(
        "AREA,{font},{glyph},{case},{method},{reference_grid},{:.6},{},{:.6},{:.6},{}",
        error.edge_mae,
        error.maximum,
        error.energy_percent,
        difference.edge_mae,
        difference.maximum
    );
}

fn render_alpha(gl: &glow::Context, renderer: &mut dyn Renderer, frame: RenderFrame) -> Vec<u8> {
    unsafe {
        gl.clear(glow::COLOR_BUFFER_BIT);
    }
    renderer.render(frame);
    let mut rgba = vec![0_u8; WIDTH * HEIGHT * 4];
    unsafe {
        gl.finish();
        gl.read_pixels(
            0,
            0,
            WIDTH as i32,
            HEIGHT as i32,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            PixelPackData::Slice(Some(&mut rgba)),
        );
        assert_eq!(gl.get_error(), glow::NO_ERROR);
    }
    (0..HEIGHT)
        .flat_map(|y| {
            let rgba = &rgba;
            (0..WIDTH).map(move |x| rgba[((HEIGHT - 1 - y) * WIDTH + x) * 4 + 3])
        })
        .collect()
}

fn save_strip(font: &str, glyph: char, case: &str, images: &[(&str, Vec<u8>)]) {
    let Some(directory) = std::env::var_os("TEXT_RENDER_AREA_IMAGES") else {
        return;
    };
    let directory = Path::new(&directory);
    std::fs::create_dir_all(directory).unwrap();
    let path = directory.join(format!("{font}-{:x}-{case}.ppm", glyph as u32));
    let mut ppm = format!(
        "P6\n# left to right: {}\n{} {}\n255\n",
        images
            .iter()
            .map(|(name, _)| *name)
            .collect::<Vec<_>>()
            .join(", "),
        WIDTH * images.len(),
        HEIGHT
    )
    .into_bytes();
    for y in 0..HEIGHT {
        for (_, image) in images {
            for x in 0..WIDTH {
                ppm.extend_from_slice(&[image[y * WIDTH + x]; 3]);
            }
        }
    }
    std::fs::write(&path, ppm).unwrap();
    eprintln!("AREA_IMAGE,{}", path.display());
}

fn font_path(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../test-fonts")
        .join(name)
}

fn create_context() -> (
    Arc<glow::Context>,
    glutin::context::PossiblyCurrentContext,
    glutin::surface::Surface<PbufferSurface>,
) {
    let mut builder = EventLoop::builder();
    #[cfg(target_os = "linux")]
    builder.with_any_thread(true);
    let event_loop = builder.build().unwrap();
    let (_window, config) = DisplayBuilder::new()
        .build(
            &event_loop,
            ConfigTemplateBuilder::new().with_alpha_size(8),
            |configs| configs.min_by_key(|c| c.num_samples()).unwrap(),
        )
        .unwrap();
    let display = config.display();
    let attributes = ContextAttributesBuilder::new()
        .with_context_api(ContextApi::OpenGl(Some(Version::new(3, 3))))
        .build(None);
    let context = unsafe { display.create_context(&config, &attributes) }.unwrap();
    let attributes = SurfaceAttributesBuilder::<PbufferSurface>::new().build(
        NonZeroU32::new(WIDTH as u32).unwrap(),
        NonZeroU32::new(HEIGHT as u32).unwrap(),
    );
    let surface = unsafe { display.create_pbuffer_surface(&config, &attributes) }.unwrap();
    let context = context.make_current(&surface).unwrap();
    let gl = Arc::new(unsafe {
        glow::Context::from_loader_function(|name| {
            display.get_proc_address(&CString::new(name).unwrap())
        })
    });
    (gl, context, surface)
}
