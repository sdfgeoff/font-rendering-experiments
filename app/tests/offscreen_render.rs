use std::{
    ffi::CString,
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::Arc,
};

use adaptive_renderer::AdaptiveRenderer;
use affine_coverage_renderer::AffineCoverageRenderer;
use analytic_haar_renderer::AnalyticHaarRenderer;
use analytic_outline::{OutlineStore, Segment};
use area_quadtree_renderer::IntegratedAreaTreeRenderer;
use bilinear_area_renderer::BilinearAreaRenderer;
use bitmap_renderer::BitmapRenderer;
use cell_axial_renderer::CellAxialRenderer;
use compact_flux_bvh_renderer::CompactFluxBvhRenderer;
use covariant_sdf_renderer::CovariantSdfRenderer;
use coverage_pyramid_renderer::CoveragePyramidRenderer;
use cubic_moment_grid_renderer::CubicMomentGridRenderer;
use cubic_sdf_renderer::CubicSdfRenderer;
use curvature_sdf_renderer::CurvatureSdfRenderer;
use curve_residual_tree_renderer::CurveResidualTreeRenderer;
use direct_outline_renderer::DirectOutlineRenderer;
use edge_flux_renderer::EdgeFluxRenderer;
use event_flux_renderer::EventFluxRenderer;
use ewa_coverage_renderer::EwaCoverageRenderer;
use exact_strip_renderer::ExactAreaStripRenderer;
use flux_bvh_renderer::FluxBvhRenderer;
use fontdue::{Font as CpuFont, FontSettings};
use full_moment_grid_renderer::FullMomentGridRenderer;
use glow::{HasContext as _, PixelPackData};
use glutin::{
    config::{ConfigTemplateBuilder, GlConfig as _},
    context::{ContextApi, ContextAttributesBuilder, NotCurrentGlContext as _, Version},
    display::{GetGlDisplay as _, GlDisplay as _},
    surface::{PbufferSurface, SurfaceAttributesBuilder},
};
use glutin_winit::DisplayBuilder;
use gradient_sdf_renderer::GradientSdfRenderer;
use half_edge_flux_renderer::HalfEdgeFluxRenderer;
use half_low_rank_integral_renderer::HalfLowRankIntegralRenderer;
use hybrid_renderer::HybridRenderer;
use implicit_quadratic_renderer::ImplicitQuadraticRenderer;
use implicit_quadrature_renderer::QuadratureImplicitRenderer;
use interval_strip_renderer::IntervalStripRenderer;
use legendre_glyph_renderer::LegendreGlyphRenderer;
use lod_renderer::LodRenderer;
use low_rank_integral_renderer::LowRankIntegralRenderer;
use mesh_renderer::MeshRenderer;
use moment_area_tree_renderer::MomentAreaTreeRenderer;
use moment_edge_grid_renderer::MomentEdgeGridRenderer;
use moment_grid_renderer::MomentGridRenderer;
use msdf_renderer::MsdfRenderer;
use outline_bvh_renderer::BvhOutlineRenderer;
use packed_edge_flux_renderer::PackedEdgeFluxRenderer;
use packed_moment_grid_renderer::PackedMomentGridRenderer;
use packed_sdf_sat_renderer::PackedSdfSatRenderer;
use polygon_flux_renderer::PolygonFluxRenderer;
use reference_renderer::ReferenceRenderer;
use scale_cache_renderer::ScaleCacheRenderer;
use scanline_strip_renderer::ScanlineStripRenderer;
use sdf_renderer::SdfRenderer;
use sdf_sat_renderer::SdfSatRenderer;
use second_moment_grid_renderer::SecondMomentGridRenderer;
use signed_displacement_field_renderer::DisplacementFieldRenderer;
use slug_renderer::SlugRenderer;
use spectral_glyph_renderer::SpectralGlyphRenderer;
use spline_area_tree_renderer::SplineAreaTreeRenderer;
use strip_cell_renderer::StripCellRenderer;
use summed_area_table_renderer::SummedAreaTableRenderer;
use text_render_core::{
    Camera, FontData, GlyphInstance, GlyphScene, Layout, LayoutEngine, LayoutOptions, RenderFrame,
    Renderer, SceneGlyph, Workload, layout_scene,
};
use triangle_area_renderer::TriangleAreaRenderer;
use unit_normal_sdf_renderer::UnitNormalSdfRenderer;
use winit::event_loop::EventLoop;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;

const WIDTH: usize = 512;
const HEIGHT: usize = 512;

#[test]
fn bundled_test_fonts_parse() {
    for name in [
        "DejaVuSans.ttf",
        "DejaVuSerif-Italic.ttf",
        "DancingScript[wght].ttf",
        "RubikDirt-Regular.ttf",
        "UnifrakturCook-Bold.ttf",
        "ipag.ttf",
    ] {
        let path = corpus_font(name);
        let font = FontData::load(&path, 0)
            .unwrap_or_else(|error| panic!("failed to load {}: {error:#}", path.display()));
        assert!(font.summary().glyph_count > 0, "{name} contains no glyphs");
    }
}

#[test]
fn cpu_supersampling_reference_converges() {
    let font = FontData::load(corpus_font("DejaVuSans.ttf"), 0).unwrap();
    let glyph_id = font.face().glyph_index('S').unwrap().0;
    let glyph = GlyphInstance {
        glyph_id,
        x: 120.0,
        baseline_y: 180.0,
        px: 8.0,
    };
    let reference_16x = cpu_supersampled_glyph(&font, &glyph, 16);
    let reference_32x = cpu_supersampled_glyph(&font, &glyph, 32);
    let bounds = font
        .face()
        .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
        .unwrap();
    let scale = glyph.px / f32::from(font.summary().units_per_em);
    let rect = [
        glyph.x + f32::from(bounds.x_min) * scale - 2.0,
        glyph.baseline_y - f32::from(bounds.y_max) * scale - 2.0,
        glyph.x + f32::from(bounds.x_max) * scale + 2.0,
        glyph.baseline_y - f32::from(bounds.y_min) * scale + 2.0,
    ];
    let difference = alpha_mean_absolute_difference_in_rect(&reference_16x, &reference_32x, rect);
    eprintln!("CPU reference 16× versus 32× cropped MAE: {difference:.4}");
    assert!(
        difference < 0.25,
        "CPU reference did not converge: {difference:.4}"
    );
}

fn triangle_area_matches_reference_offscreen(gl: Arc<glow::Context>) {
    let font = FontData::load(corpus_font("DejaVuSans.ttf"), 0).unwrap();
    let glyph_id = font.face().glyph_index('S').unwrap().0;
    let layout = Layout {
        glyphs: vec![GlyphInstance {
            glyph_id,
            x: 120.25,
            baseline_y: 220.375,
            px: 8.0,
        }],
        ..Layout::default()
    };
    unsafe {
        gl.viewport(0, 0, WIDTH as i32, HEIGHT as i32);
        gl.clear_color(0.0, 0.0, 0.0, 0.0);
    }
    let renderer = TriangleAreaRenderer::new(gl.clone(), &font, &layout).unwrap();
    let pixels = render_and_read(&gl, || {
        renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    let reference =
        cpu_outline_sampled_scene_glyph(&font, &layout_scene(&font, &layout).glyphs[0], 32);
    let mae = alpha_edge_mean_absolute_difference(&pixels, &reference);
    let maximum = alpha_maximum_difference(&pixels, &reference);
    eprintln!("triangle area 8px S CPU32 edge MAE/max: {mae:.3}/{maximum}");
    assert!(covered_pixel_count(&pixels) > 10);
    assert!(mae < 8.0, "triangle area integration lost accuracy: {mae}");

    let units = f32::from(font.summary().units_per_em);
    let scale = 32.0 / units;
    let (sin, cos) = 0.43_f32.sin_cos();
    let scene_glyph = SceneGlyph {
        glyph_id,
        model: [
            cos * scale,
            sin * scale,
            0.0,
            0.0,
            sin * scale,
            -cos * scale,
            0.0,
            0.0,
            0.0,
            0.0,
            scale,
            0.0,
            220.25,
            260.375,
            0.0,
            1.0,
        ],
        color: [1.0; 4],
        order: 0,
    };
    let mut renderer = renderer;
    Renderer::update_scene(
        &mut renderer,
        &GlyphScene {
            glyphs: vec![scene_glyph],
        },
    );
    let pixels = render_and_read(&gl, || {
        renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    let reference = cpu_outline_sampled_scene_glyph(&font, &scene_glyph, 32);
    let mae = alpha_edge_mean_absolute_difference(&pixels, &reference);
    let maximum = alpha_maximum_difference(&pixels, &reference);
    eprintln!("rotated triangle area 32px S CPU32 edge MAE/max: {mae:.3}/{maximum}");
    assert!(mae < 8.0, "rotated triangle area lost accuracy: {mae}");

    for (font_name, sample) in [
        ("DancingScript[wght].ttf", 'g'),
        ("RubikDirt-Regular.ttf", 'R'),
        ("ipag.ttf", '語'),
    ] {
        let font = FontData::load(corpus_font(font_name), 0).unwrap();
        let glyph_id = font.face().glyph_index(sample).unwrap().0;
        let layout = Layout {
            glyphs: vec![GlyphInstance {
                glyph_id,
                x: 120.25,
                baseline_y: 220.375,
                px: 8.0,
            }],
            ..Layout::default()
        };
        let renderer = TriangleAreaRenderer::new(gl.clone(), &font, &layout).unwrap();
        let pixels = render_and_read(&gl, || {
            renderer.render([WIDTH as f32, HEIGHT as f32]);
        });
        let scene = layout_scene(&font, &layout);
        let reference = cpu_outline_sampled_scene_glyph(&font, &scene.glyphs[0], 32);
        let mae = alpha_edge_mean_absolute_difference(&pixels, &reference);
        let maximum = alpha_maximum_difference(&pixels, &reference);
        eprintln!("triangle area {font_name} {sample} 8px CPU32 edge MAE/max: {mae:.3}/{maximum}");
        assert!(mae < 3.0, "triangle area failed for {font_name}: {mae}");
    }
}

fn edge_flux_matches_reference_offscreen(gl: Arc<glow::Context>) {
    unsafe {
        gl.viewport(0, 0, WIDTH as i32, HEIGHT as i32);
        gl.clear_color(0.0, 0.0, 0.0, 0.0);
    }
    for (font_name, sample) in [
        ("DejaVuSans.ttf", 'S'),
        ("DancingScript[wght].ttf", 'g'),
        ("RubikDirt-Regular.ttf", 'R'),
        ("ipag.ttf", '語'),
    ] {
        let font = FontData::load(corpus_font(font_name), 0).unwrap();
        let glyph_id = font.face().glyph_index(sample).unwrap().0;
        let layout = Layout {
            glyphs: vec![GlyphInstance {
                glyph_id,
                x: 120.25,
                baseline_y: 220.375,
                px: 8.0,
            }],
            ..Layout::default()
        };
        let renderer = EdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
        let pixels = render_and_read(&gl, || {
            renderer.render([WIDTH as f32, HEIGHT as f32]);
        });
        let scene = layout_scene(&font, &layout);
        let reference = cpu_outline_sampled_scene_glyph(&font, &scene.glyphs[0], 32);
        let mae = alpha_edge_mean_absolute_difference(&pixels, &reference);
        let maximum = alpha_maximum_difference(&pixels, &reference);
        let half = HalfEdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
        let half_pixels = render_and_read(&gl, || {
            half.render([WIDTH as f32, HEIGHT as f32]);
        });
        let half_mae = alpha_edge_mean_absolute_difference(&half_pixels, &reference);
        let half_maximum = alpha_maximum_difference(&half_pixels, &reference);
        let packed = PackedEdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
        let packed_pixels = render_and_read(&gl, || {
            packed.render([WIDTH as f32, HEIGHT as f32]);
        });
        let packed_mae = alpha_edge_mean_absolute_difference(&packed_pixels, &reference);
        let packed_maximum = alpha_maximum_difference(&packed_pixels, &reference);
        let flux_bvh = FluxBvhRenderer::new(gl.clone(), &font, &layout).unwrap();
        let flux_bvh_pixels = render_and_read(&gl, || {
            flux_bvh.render([WIDTH as f32, HEIGHT as f32]);
        });
        let flux_bvh_mae = alpha_edge_mean_absolute_difference(&flux_bvh_pixels, &reference);
        let flux_bvh_maximum = alpha_maximum_difference(&flux_bvh_pixels, &reference);
        let compact = CompactFluxBvhRenderer::new(gl.clone(), &font, &layout).unwrap();
        let compact_pixels = render_and_read(&gl, || {
            compact.render([WIDTH as f32, HEIGHT as f32]);
        });
        assert_eq!(
            alpha_maximum_difference(&compact_pixels, &flux_bvh_pixels),
            0,
            "compact bounds changed flux coverage for {font_name}"
        );
        let polygon = PolygonFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
        let polygon_pixels = render_and_read(&gl, || {
            polygon.render([WIDTH as f32, HEIGHT as f32]);
        });
        let polygon_mae = alpha_edge_mean_absolute_difference(&polygon_pixels, &reference);
        let polygon_maximum = alpha_maximum_difference(&polygon_pixels, &reference);
        eprintln!(
            "flux {font_name} {sample} 8px original/half/packed/BVH/polygon CPU32 edge MAE/max: {mae:.3}/{maximum}, {half_mae:.3}/{half_maximum}, {packed_mae:.3}/{packed_maximum}, {flux_bvh_mae:.3}/{flux_bvh_maximum}, {polygon_mae:.3}/{polygon_maximum}"
        );
        assert!(mae < 60.0, "edge flux failed for {font_name}: {mae}");
        assert!(
            half_mae < 8.0,
            "half edge flux failed for {font_name}: {half_mae}"
        );
        assert!(
            packed_mae < 8.0,
            "packed edge flux failed for {font_name}: {packed_mae}"
        );
        assert!(
            flux_bvh_mae < 8.0,
            "flux BVH failed for {font_name}: {flux_bvh_mae}"
        );
        assert!(
            polygon_mae < 8.0,
            "polygon flux failed for {font_name}: {polygon_mae}"
        );
    }

    for (font_name, sample, glyph_px, sample_grid) in [
        ("DejaVuSans.ttf", 'S', 192.0, 16),
        ("DejaVuSans.ttf", 'S', 768.0, 4),
    ] {
        let font = FontData::load(corpus_font(font_name), 0).unwrap();
        let glyph_id = font.face().glyph_index(sample).unwrap().0;
        let layout = Layout {
            glyphs: vec![GlyphInstance {
                glyph_id,
                x: 120.25,
                baseline_y: if glyph_px > 512.0 { 700.0 } else { 300.375 },
                px: glyph_px,
            }],
            ..Layout::default()
        };
        let scene = layout_scene(&font, &layout);
        let reference = cpu_outline_sampled_scene_glyph(&font, &scene.glyphs[0], sample_grid);
        let renderer = EdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
        let pixels = render_and_read(&gl, || {
            renderer.render([WIDTH as f32, HEIGHT as f32]);
        });
        let mae = alpha_edge_mean_absolute_difference(&pixels, &reference);
        let maximum = alpha_maximum_difference(&pixels, &reference);
        let half = HalfEdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
        let half_pixels = render_and_read(&gl, || {
            half.render([WIDTH as f32, HEIGHT as f32]);
        });
        let half_mae = alpha_edge_mean_absolute_difference(&half_pixels, &reference);
        let half_maximum = alpha_maximum_difference(&half_pixels, &reference);
        let packed = PackedEdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
        let packed_pixels = render_and_read(&gl, || {
            packed.render([WIDTH as f32, HEIGHT as f32]);
        });
        let packed_mae = alpha_edge_mean_absolute_difference(&packed_pixels, &reference);
        let packed_maximum = alpha_maximum_difference(&packed_pixels, &reference);
        let flux_bvh = FluxBvhRenderer::new(gl.clone(), &font, &layout).unwrap();
        let flux_bvh_pixels = render_and_read(&gl, || {
            flux_bvh.render([WIDTH as f32, HEIGHT as f32]);
        });
        let flux_bvh_mae = alpha_edge_mean_absolute_difference(&flux_bvh_pixels, &reference);
        let flux_bvh_maximum = alpha_maximum_difference(&flux_bvh_pixels, &reference);
        let compact = CompactFluxBvhRenderer::new(gl.clone(), &font, &layout).unwrap();
        let compact_pixels = render_and_read(&gl, || {
            compact.render([WIDTH as f32, HEIGHT as f32]);
        });
        assert_eq!(
            alpha_maximum_difference(&compact_pixels, &flux_bvh_pixels),
            0,
            "compact bounds changed magnified flux coverage"
        );
        let polygon = PolygonFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
        let polygon_pixels = render_and_read(&gl, || {
            polygon.render([WIDTH as f32, HEIGHT as f32]);
        });
        let polygon_mae = alpha_edge_mean_absolute_difference(&polygon_pixels, &reference);
        let polygon_maximum = alpha_maximum_difference(&polygon_pixels, &reference);
        eprintln!(
            "flux {font_name} {sample} {glyph_px}px original/half/packed/BVH/polygon CPU{sample_grid} edge MAE/max: {mae:.3}/{maximum}, {half_mae:.3}/{half_maximum}, {packed_mae:.3}/{packed_maximum}, {flux_bvh_mae:.3}/{flux_bvh_maximum}, {polygon_mae:.3}/{polygon_maximum}"
        );
        assert!(mae < 10.0, "magnified edge flux failed: {mae}");
        assert!(
            half_mae < 30.0,
            "magnified half edge flux failed: {half_mae}"
        );
        assert!(
            packed_mae < 40.0,
            "magnified packed edge flux failed: {packed_mae}"
        );
        assert!(
            flux_bvh_mae < 10.0,
            "magnified flux BVH failed: {flux_bvh_mae}"
        );
        assert!(
            polygon_mae < 12.0,
            "magnified polygon flux failed: {polygon_mae}"
        );
    }

    let font = FontData::load(corpus_font("DejaVuSans.ttf"), 0).unwrap();
    let glyph_id = font.face().glyph_index('S').unwrap().0;
    let units = f32::from(font.summary().units_per_em);
    let scale = 32.0 / units;
    let (sin, cos) = 0.43_f32.sin_cos();
    let scene_glyph = SceneGlyph {
        glyph_id,
        model: [
            cos * scale,
            sin * scale,
            0.0,
            0.0,
            sin * scale,
            -cos * scale,
            0.0,
            0.0,
            0.0,
            0.0,
            scale,
            0.0,
            220.25,
            260.375,
            0.0,
            1.0,
        ],
        color: [1.0; 4],
        order: 0,
    };
    let layout = Layout {
        glyphs: vec![GlyphInstance {
            glyph_id,
            x: 220.25,
            baseline_y: 260.375,
            px: 32.0,
        }],
        ..Layout::default()
    };
    let mut renderer = EdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(
        &mut renderer,
        &GlyphScene {
            glyphs: vec![scene_glyph],
        },
    );
    let pixels = render_and_read(&gl, || {
        renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    let reference = cpu_outline_sampled_scene_glyph(&font, &scene_glyph, 32);
    let mae = alpha_edge_mean_absolute_difference(&pixels, &reference);
    let maximum = alpha_maximum_difference(&pixels, &reference);
    eprintln!(
        "rotated edge flux 32px S CPU32 edge MAE/max/counts: {mae:.3}/{maximum}/{}/{}",
        covered_pixel_count(&pixels),
        covered_pixel_count(&reference)
    );
    assert!(mae < 60.0, "rotated edge flux lost accuracy: {mae}");

    let mut half = HalfEdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(
        &mut half,
        &GlyphScene {
            glyphs: vec![scene_glyph],
        },
    );
    let half_pixels = render_and_read(&gl, || {
        half.render([WIDTH as f32, HEIGHT as f32]);
    });
    let half_mae = alpha_edge_mean_absolute_difference(&half_pixels, &reference);
    let half_maximum = alpha_maximum_difference(&half_pixels, &reference);
    eprintln!("rotated half edge flux 32px S CPU32 edge MAE/max: {half_mae:.3}/{half_maximum}");
    assert!(
        half_mae < 8.0,
        "rotated half edge flux lost accuracy: {half_mae}"
    );

    let mut packed = PackedEdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(
        &mut packed,
        &GlyphScene {
            glyphs: vec![scene_glyph],
        },
    );
    let packed_pixels = render_and_read(&gl, || {
        packed.render([WIDTH as f32, HEIGHT as f32]);
    });
    let packed_mae = alpha_edge_mean_absolute_difference(&packed_pixels, &reference);
    let packed_maximum = alpha_maximum_difference(&packed_pixels, &reference);
    eprintln!(
        "rotated packed edge flux 32px S CPU32 edge MAE/max: {packed_mae:.3}/{packed_maximum}"
    );
    assert!(
        packed_mae < 8.0,
        "rotated packed edge flux lost accuracy: {packed_mae}"
    );

    let mut flux_bvh = FluxBvhRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(
        &mut flux_bvh,
        &GlyphScene {
            glyphs: vec![scene_glyph],
        },
    );
    let flux_bvh_pixels = render_and_read(&gl, || {
        flux_bvh.render([WIDTH as f32, HEIGHT as f32]);
    });
    let flux_bvh_mae = alpha_edge_mean_absolute_difference(&flux_bvh_pixels, &reference);
    let flux_bvh_maximum = alpha_maximum_difference(&flux_bvh_pixels, &reference);
    eprintln!("rotated flux BVH 32px S CPU32 edge MAE/max: {flux_bvh_mae:.3}/{flux_bvh_maximum}");
    assert!(
        flux_bvh_mae < 8.0,
        "rotated flux BVH lost accuracy: {flux_bvh_mae}"
    );
    let mut compact = CompactFluxBvhRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(
        &mut compact,
        &GlyphScene {
            glyphs: vec![scene_glyph],
        },
    );
    let compact_pixels = render_and_read(&gl, || {
        compact.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_maximum_difference(&compact_pixels, &flux_bvh_pixels),
        0,
        "compact bounds changed rotated flux coverage"
    );

    let mut polygon = PolygonFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(
        &mut polygon,
        &GlyphScene {
            glyphs: vec![scene_glyph],
        },
    );
    let polygon_pixels = render_and_read(&gl, || {
        polygon.render([WIDTH as f32, HEIGHT as f32]);
    });
    let polygon_mae = alpha_edge_mean_absolute_difference(&polygon_pixels, &reference);
    let polygon_maximum = alpha_maximum_difference(&polygon_pixels, &reference);
    eprintln!("rotated polygon flux 32px S CPU32 edge MAE/max: {polygon_mae:.3}/{polygon_maximum}");
    assert!(
        polygon_mae < 8.0,
        "rotated polygon flux lost accuracy: {polygon_mae}"
    );
}

#[test]
fn all_renderers_produce_valid_pixels_offscreen() {
    let Some(font_path) = find_test_font() else {
        eprintln!("skipping off-screen render: no system test font found");
        return;
    };
    let font = FontData::load(font_path, 0).unwrap();
    let workload = Workload::size_ladder();
    let layout = LayoutEngine.layout(
        &font,
        &workload,
        LayoutOptions {
            max_width: WIDTH as f32,
            ..LayoutOptions::default()
        },
    );
    let (gl, _current_context, _surface) = create_offscreen_context();
    let samples = unsafe { gl.get_parameter_i32(glow::SAMPLES) };
    eprintln!("offscreen framebuffer samples: {samples}");
    assert_eq!(samples, 0, "the rendering contract must not depend on MSAA");

    unsafe {
        gl.viewport(0, 0, WIDTH as i32, HEIGHT as i32);
        gl.clear_color(0.0, 0.0, 0.0, 0.0);
    }
    let bitmap = BitmapRenderer::new(gl.clone(), &font, &layout).unwrap();
    let bitmap_pixels = render_and_read(&gl, || {
        bitmap.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("bitmap", &bitmap_pixels);
    assert_gpu_timer(&gl, || bitmap.render([WIDTH as f32, HEIGHT as f32]));

    let scale_cache = ScaleCacheRenderer::new(gl.clone(), &font, &layout).unwrap();
    let scale_cache_pixels = render_and_read(&gl, || {
        scale_cache.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert!(
        covered_pixel_count(&scale_cache_pixels) > 1_000,
        "scale-keyed raster cache output is empty or badly truncated"
    );
    assert_gpu_timer(&gl, || scale_cache.render([WIDTH as f32, HEIGHT as f32]));

    let pyramid = CoveragePyramidRenderer::new(gl.clone(), &font, &layout).unwrap();
    let pyramid_pixels = render_and_read(&gl, || {
        pyramid.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("coverage pyramid", &pyramid_pixels);
    assert_gpu_timer(&gl, || pyramid.render([WIDTH as f32, HEIGHT as f32]));

    let ewa = EwaCoverageRenderer::new(gl.clone(), &font, &layout).unwrap();
    let ewa_pixels = render_and_read(&gl, || {
        ewa.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("EWA coverage", &ewa_pixels);
    assert_gpu_timer(&gl, || ewa.render([WIDTH as f32, HEIGHT as f32]));

    let affine = AffineCoverageRenderer::new(gl.clone(), &font, &layout).unwrap();
    let affine_pixels = render_and_read(&gl, || {
        affine.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("affine coverage quadrature", &affine_pixels);
    assert_gpu_timer(&gl, || affine.render([WIDTH as f32, HEIGHT as f32]));

    let analytic_haar = AnalyticHaarRenderer::new(gl.clone(), &font, &layout).unwrap();
    let analytic_haar_pixels = render_and_read(&gl, || {
        analytic_haar.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("analytic Haar tree", &analytic_haar_pixels);
    assert_gpu_timer(&gl, || analytic_haar.render([WIDTH as f32, HEIGHT as f32]));

    let spline_area_tree = SplineAreaTreeRenderer::new(gl.clone(), &font, &layout).unwrap();
    let spline_area_tree_pixels = render_and_read(&gl, || {
        spline_area_tree.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("spline area tree", &spline_area_tree_pixels);
    assert_gpu_timer(&gl, || {
        spline_area_tree.render([WIDTH as f32, HEIGHT as f32])
    });

    let area_quadtree = IntegratedAreaTreeRenderer::new(gl.clone(), &font, &layout).unwrap();
    let area_quadtree_pixels = render_and_read(&gl, || {
        area_quadtree.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("integrated area tree", &area_quadtree_pixels);
    assert_gpu_timer(&gl, || area_quadtree.render([WIDTH as f32, HEIGHT as f32]));

    let curve_residual_tree = CurveResidualTreeRenderer::new(gl.clone(), &font, &layout).unwrap();
    let curve_residual_pixels = render_and_read(&gl, || {
        curve_residual_tree.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("curve-residual area tree", &curve_residual_pixels);
    assert_gpu_timer(&gl, || {
        curve_residual_tree.render([WIDTH as f32, HEIGHT as f32])
    });

    let moment_area_tree = MomentAreaTreeRenderer::new(gl.clone(), &font, &layout).unwrap();
    let moment_area_tree_pixels = render_and_read(&gl, || {
        moment_area_tree.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("moment area tree", &moment_area_tree_pixels);
    assert_gpu_timer(&gl, || {
        moment_area_tree.render([WIDTH as f32, HEIGHT as f32])
    });

    let moment_grid = MomentGridRenderer::new(gl.clone(), &font, &layout).unwrap();
    let moment_grid_pixels = render_and_read(&gl, || {
        moment_grid.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("moment grid", &moment_grid_pixels);
    assert_gpu_timer(&gl, || moment_grid.render([WIDTH as f32, HEIGHT as f32]));

    let moment_edge_grid = MomentEdgeGridRenderer::new(gl.clone(), &font, &layout).unwrap();
    let moment_edge_grid_pixels = render_and_read(&gl, || {
        moment_edge_grid.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("moment edge grid", &moment_edge_grid_pixels);
    assert_gpu_timer(&gl, || {
        moment_edge_grid.render([WIDTH as f32, HEIGHT as f32])
    });

    let second_moment_grid = SecondMomentGridRenderer::new(gl.clone(), &font, &layout).unwrap();
    let second_moment_grid_pixels = render_and_read(&gl, || {
        second_moment_grid.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("second-moment grid", &second_moment_grid_pixels);
    assert_gpu_timer(&gl, || {
        second_moment_grid.render([WIDTH as f32, HEIGHT as f32])
    });

    let full_moment_grid = FullMomentGridRenderer::new(gl.clone(), &font, &layout).unwrap();
    let full_moment_grid_pixels = render_and_read(&gl, || {
        full_moment_grid.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("full-moment grid", &full_moment_grid_pixels);
    assert_gpu_timer(&gl, || {
        full_moment_grid.render([WIDTH as f32, HEIGHT as f32])
    });

    let packed_moment_grid = PackedMomentGridRenderer::new(gl.clone(), &font, &layout).unwrap();
    let packed_moment_grid_pixels = render_and_read(&gl, || {
        packed_moment_grid.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("packed full-moment grid", &packed_moment_grid_pixels);
    assert_eq!(
        alpha_maximum_difference(&full_moment_grid_pixels, &packed_moment_grid_pixels),
        0,
        "packed integer cells must preserve full-moment coverage"
    );
    assert_gpu_timer(&gl, || {
        packed_moment_grid.render([WIDTH as f32, HEIGHT as f32])
    });

    let cubic_moment_grid = CubicMomentGridRenderer::new(gl.clone(), &font, &layout).unwrap();
    let cubic_moment_grid_pixels = render_and_read(&gl, || {
        cubic_moment_grid.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("cubic-moment grid", &cubic_moment_grid_pixels);
    assert_gpu_timer(&gl, || {
        cubic_moment_grid.render([WIDTH as f32, HEIGHT as f32])
    });

    let spectral_glyph = SpectralGlyphRenderer::new(gl.clone(), &font, &layout).unwrap();
    let spectral_glyph_pixels = render_and_read(&gl, || {
        spectral_glyph.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("spectral glyph", &spectral_glyph_pixels);
    assert_gpu_timer(&gl, || spectral_glyph.render([WIDTH as f32, HEIGHT as f32]));

    let legendre_glyph = LegendreGlyphRenderer::new(gl.clone(), &font, &layout).unwrap();
    let legendre_glyph_pixels = render_and_read(&gl, || {
        legendre_glyph.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("Legendre glyph", &legendre_glyph_pixels);
    assert_gpu_timer(&gl, || legendre_glyph.render([WIDTH as f32, HEIGHT as f32]));

    let low_rank_integral = LowRankIntegralRenderer::new(gl.clone(), &font, &layout).unwrap();
    let low_rank_integral_pixels = render_and_read(&gl, || {
        low_rank_integral.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("low-rank integral", &low_rank_integral_pixels);
    assert_gpu_timer(&gl, || {
        low_rank_integral.render([WIDTH as f32, HEIGHT as f32])
    });

    let half_low_rank = HalfLowRankIntegralRenderer::new(gl.clone(), &font, &layout).unwrap();
    let half_low_rank_pixels = render_and_read(&gl, || {
        half_low_rank.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("half low-rank integral", &half_low_rank_pixels);
    assert_gpu_timer(&gl, || half_low_rank.render([WIDTH as f32, HEIGHT as f32]));

    let summed_area_table = SummedAreaTableRenderer::new(gl.clone(), &font, &layout).unwrap();
    let sat_pixels = render_and_read(&gl, || {
        summed_area_table.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("Summed Area Table", &sat_pixels);
    assert_gpu_timer(&gl, || {
        summed_area_table.render([WIDTH as f32, HEIGHT as f32])
    });

    let mesh = MeshRenderer::new(gl.clone(), &font, &layout).unwrap();
    let mesh_pixels = render_and_read(&gl, || {
        mesh.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("tessellated mesh", &mesh_pixels);
    assert_gpu_timer(&gl, || mesh.render([WIDTH as f32, HEIGHT as f32]));

    let triangle_area = TriangleAreaRenderer::new(gl.clone(), &font, &layout).unwrap();
    let triangle_area_pixels = render_and_read(&gl, || {
        triangle_area.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("triangle area integration", &triangle_area_pixels);
    assert_gpu_timer(&gl, || triangle_area.render([WIDTH as f32, HEIGHT as f32]));

    let sdf = SdfRenderer::new(gl.clone(), &font, &layout).unwrap();
    let sdf_pixels = render_and_read(&gl, || {
        sdf.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("SDF", &sdf_pixels);
    assert_gpu_timer(&gl, || sdf.render([WIDTH as f32, HEIGHT as f32]));

    let msdf = MsdfRenderer::new(gl.clone(), &font, &layout).unwrap();
    let msdf_pixels = render_and_read(&gl, || {
        msdf.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("multi-channel SDF", &msdf_pixels);
    assert_gpu_timer(&gl, || msdf.render([WIDTH as f32, HEIGHT as f32]));

    let displacement = DisplacementFieldRenderer::new(gl.clone(), &font, &layout).unwrap();
    let displacement_pixels = render_and_read(&gl, || {
        displacement.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("signed displacement field", &displacement_pixels);
    assert_gpu_timer(&gl, || displacement.render([WIDTH as f32, HEIGHT as f32]));

    let covariant = CovariantSdfRenderer::new(gl.clone(), &font, &layout).unwrap();
    let covariant_pixels = render_and_read(&gl, || {
        covariant.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("covariant SDF", &covariant_pixels);
    assert_gpu_timer(&gl, || covariant.render([WIDTH as f32, HEIGHT as f32]));

    let unit_normal = UnitNormalSdfRenderer::new(gl.clone(), &font, &layout).unwrap();
    let unit_normal_pixels = render_and_read(&gl, || {
        unit_normal.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("unit-normal SDF", &unit_normal_pixels);
    assert_gpu_timer(&gl, || unit_normal.render([WIDTH as f32, HEIGHT as f32]));

    let sdf_sat = SdfSatRenderer::new(gl.clone(), &font, &layout).unwrap();
    let sdf_sat_pixels = render_and_read(&gl, || {
        sdf_sat.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("SDF + SAT", &sdf_sat_pixels);
    assert_gpu_timer(&gl, || sdf_sat.render([WIDTH as f32, HEIGHT as f32]));

    let packed_sdf_sat = PackedSdfSatRenderer::new(gl.clone(), &font, &layout).unwrap();
    let packed_sdf_sat_pixels = render_and_read(&gl, || {
        packed_sdf_sat.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("packed SDF + SAT", &packed_sdf_sat_pixels);
    assert_gpu_timer(&gl, || packed_sdf_sat.render([WIDTH as f32, HEIGHT as f32]));

    let cubic_sdf = CubicSdfRenderer::new(gl.clone(), &font, &layout).unwrap();
    let cubic_sdf_pixels = render_and_read(&gl, || {
        cubic_sdf.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("cubic SDF", &cubic_sdf_pixels);
    assert_gpu_timer(&gl, || cubic_sdf.render([WIDTH as f32, HEIGHT as f32]));

    let gradient_sdf = GradientSdfRenderer::new(gl.clone(), &font, &layout).unwrap();
    let gradient_sdf_pixels = render_and_read(&gl, || {
        gradient_sdf.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("gradient SDF", &gradient_sdf_pixels);
    assert_gpu_timer(&gl, || gradient_sdf.render([WIDTH as f32, HEIGHT as f32]));

    let curvature_sdf = CurvatureSdfRenderer::new(gl.clone(), &font, &layout).unwrap();
    let curvature_sdf_pixels = render_and_read(&gl, || {
        curvature_sdf.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("curvature SDF", &curvature_sdf_pixels);
    assert_gpu_timer(&gl, || curvature_sdf.render([WIDTH as f32, HEIGHT as f32]));

    let slug = SlugRenderer::new(gl.clone(), &font, &layout).unwrap();
    let slug_pixels = render_and_read(&gl, || {
        slug.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("Slug bands", &slug_pixels);
    assert_gpu_timer(&gl, || slug.render([WIDTH as f32, HEIGHT as f32]));

    let adaptive = AdaptiveRenderer::new(gl.clone(), &font, &layout).unwrap();
    let adaptive_pixels = render_and_read(&gl, || {
        adaptive.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("adaptive bands", &adaptive_pixels);
    assert_gpu_timer(&gl, || adaptive.render([WIDTH as f32, HEIGHT as f32]));

    let lod = LodRenderer::new(gl.clone(), &font, &layout).unwrap();
    let lod_pixels = render_and_read(&gl, || {
        lod.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("scale-aware LOD", &lod_pixels);
    assert_gpu_timer(&gl, || lod.render([WIDTH as f32, HEIGHT as f32]));

    let hybrid = HybridRenderer::new(gl.clone(), &font, &layout).unwrap();
    let hybrid_pixels = render_and_read(&gl, || {
        hybrid.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("cell-seeded analytic", &hybrid_pixels);
    assert_gpu_timer(&gl, || hybrid.render([WIDTH as f32, HEIGHT as f32]));

    let cell_axial = CellAxialRenderer::new(gl.clone(), &font, &layout).unwrap();
    let cell_axial_pixels = render_and_read(&gl, || {
        cell_axial.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("cell-axial coverage", &cell_axial_pixels);
    assert_gpu_timer(&gl, || cell_axial.render([WIDTH as f32, HEIGHT as f32]));

    let implicit = ImplicitQuadraticRenderer::new(gl.clone(), &font, &layout).unwrap();
    let implicit_pixels = render_and_read(&gl, || {
        implicit.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("implicit quadratics", &implicit_pixels);
    assert_gpu_timer(&gl, || implicit.render([WIDTH as f32, HEIGHT as f32]));

    let implicit_quadrature = QuadratureImplicitRenderer::new(gl.clone(), &font, &layout).unwrap();
    let quadrature_pixels = render_and_read(&gl, || {
        implicit_quadrature.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("implicit quadrature", &quadrature_pixels);
    assert_gpu_timer(&gl, || {
        implicit_quadrature.render([WIDTH as f32, HEIGHT as f32])
    });

    let mut direct = DirectOutlineRenderer::new(gl.clone(), &font, &layout).unwrap();
    let mut moby_workload = Workload::lorem(1, 20.0);
    moby_workload.runs[0].text = include_str!("../assets/moby-dick-loomings.txt").to_owned();
    let moby_layout = LayoutEngine.layout(
        &font,
        &moby_workload,
        LayoutOptions {
            max_width: 720.0,
            ..LayoutOptions::default()
        },
    );
    direct.prepare(&font, &moby_layout).unwrap();
    direct.update_scene(&layout_scene(&font, &moby_layout));
    let mut added_glyph_workload = Workload::lorem(1, 192.0);
    added_glyph_workload.runs[0].text = "#-".to_owned();
    let added_glyph_layout = LayoutEngine.layout(
        &font,
        &added_glyph_workload,
        LayoutOptions {
            max_width: WIDTH as f32,
            ..LayoutOptions::default()
        },
    );
    direct.update_scene(&layout_scene(&font, &added_glyph_layout));
    let added_glyph_pixels = render_and_read(&gl, || {
        direct.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("direct outline incremental glyphs", &added_glyph_pixels);
    direct.update_scene(&layout_scene(&font, &layout));
    let direct_pixels = render_and_read(&gl, || {
        direct.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("direct outline", &direct_pixels);
    assert_gpu_timer(&gl, || direct.render([WIDTH as f32, HEIGHT as f32]));

    let edge_flux = EdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
    let edge_flux_pixels = render_and_read(&gl, || {
        edge_flux.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("edge flux integration", &edge_flux_pixels);
    assert_gpu_timer(&gl, || edge_flux.render([WIDTH as f32, HEIGHT as f32]));

    let event_flux = EventFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
    let event_pixels = render_and_read(&gl, || {
        event_flux.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("event-integrated flux", &event_pixels);
    assert_gpu_timer(&gl, || event_flux.render([WIDTH as f32, HEIGHT as f32]));
    let bilinear_area = BilinearAreaRenderer::new(gl.clone(), &font, &layout).unwrap();
    let bilinear_pixels = render_and_read(&gl, || {
        bilinear_area.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("bilinear area integration", &bilinear_pixels);
    assert_gpu_timer(&gl, || bilinear_area.render([WIDTH as f32, HEIGHT as f32]));

    let half_edge_flux = HalfEdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
    let half_edge_flux_pixels = render_and_read(&gl, || {
        half_edge_flux.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("half edge flux", &half_edge_flux_pixels);
    assert_gpu_timer(&gl, || half_edge_flux.render([WIDTH as f32, HEIGHT as f32]));

    let packed_edge_flux = PackedEdgeFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
    let packed_edge_flux_pixels = render_and_read(&gl, || {
        packed_edge_flux.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("packed edge flux", &packed_edge_flux_pixels);
    assert_gpu_timer(&gl, || {
        packed_edge_flux.render([WIDTH as f32, HEIGHT as f32])
    });

    let flux_bvh = FluxBvhRenderer::new(gl.clone(), &font, &layout).unwrap();
    let flux_bvh_pixels = render_and_read(&gl, || {
        flux_bvh.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("flux BVH", &flux_bvh_pixels);
    assert_gpu_timer(&gl, || flux_bvh.render([WIDTH as f32, HEIGHT as f32]));

    let compact_flux_bvh = CompactFluxBvhRenderer::new(gl.clone(), &font, &layout).unwrap();
    let compact_flux_bvh_pixels = render_and_read(&gl, || {
        compact_flux_bvh.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("compact flux BVH", &compact_flux_bvh_pixels);
    assert_gpu_timer(&gl, || {
        compact_flux_bvh.render([WIDTH as f32, HEIGHT as f32])
    });

    let polygon_flux = PolygonFluxRenderer::new(gl.clone(), &font, &layout).unwrap();
    let polygon_flux_pixels = render_and_read(&gl, || {
        polygon_flux.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("polygon-union flux", &polygon_flux_pixels);
    assert_gpu_timer(&gl, || polygon_flux.render([WIDTH as f32, HEIGHT as f32]));

    let outline_bvh = BvhOutlineRenderer::new(gl.clone(), &font, &layout).unwrap();
    let outline_bvh_pixels = render_and_read(&gl, || {
        outline_bvh.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("outline BVH", &outline_bvh_pixels);
    assert_gpu_timer(&gl, || outline_bvh.render([WIDTH as f32, HEIGHT as f32]));
    assert_eq!(
        alpha_maximum_difference(&direct_pixels, &outline_bvh_pixels),
        0,
        "outline BVH must preserve direct-outline coverage"
    );

    let reference = ReferenceRenderer::new(gl.clone(), &font, &layout).unwrap();
    let reference_pixels = render_and_read(&gl, || {
        reference.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("8×8 outline reference", &reference_pixels);
    assert_gpu_timer(&gl, || reference.render([WIDTH as f32, HEIGHT as f32]));

    let exact_strips = ExactAreaStripRenderer::new(gl.clone(), &font, &layout).unwrap();
    let exact_strip_pixels = render_and_read(&gl, || {
        exact_strips.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("exact strip area", &exact_strip_pixels);
    assert_gpu_timer(&gl, || exact_strips.render([WIDTH as f32, HEIGHT as f32]));

    let interval_strips = IntervalStripRenderer::new(gl.clone(), &font, &layout).unwrap();
    let interval_strip_pixels = render_and_read(&gl, || {
        interval_strips.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("interval-indexed strips", &interval_strip_pixels);
    assert_eq!(
        alpha_maximum_difference(&exact_strip_pixels, &interval_strip_pixels),
        0,
        "interval index must preserve exact strip coverage"
    );
    assert_gpu_timer(&gl, || {
        interval_strips.render([WIDTH as f32, HEIGHT as f32])
    });

    let scanline_strips = ScanlineStripRenderer::new(gl.clone(), &font, &layout).unwrap();
    let scanline_pixels = render_and_read(&gl, || {
        scanline_strips.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("scanline strips", &scanline_pixels);
    assert_gpu_timer(&gl, || {
        scanline_strips.render([WIDTH as f32, HEIGHT as f32])
    });

    let strip_cells = StripCellRenderer::new(gl.clone(), &font, &layout).unwrap();
    let strip_cell_pixels = render_and_read(&gl, || {
        strip_cells.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("strip cells", &strip_cell_pixels);
    assert_gpu_timer(&gl, || strip_cells.render([WIDTH as f32, HEIGHT as f32]));
    // The projective scanline implementation intentionally evaluates whole glyph
    // quads, so it is no longer expected to match the axis-specialized cell path.

    for renderer in [
        Box::new(bitmap) as Box<dyn Renderer>,
        Box::new(scale_cache),
        Box::new(pyramid),
        Box::new(ewa),
        Box::new(affine),
        Box::new(analytic_haar),
        Box::new(spline_area_tree),
        Box::new(area_quadtree),
        Box::new(curve_residual_tree),
        Box::new(moment_area_tree),
        Box::new(moment_grid),
        Box::new(moment_edge_grid),
        Box::new(second_moment_grid),
        Box::new(full_moment_grid),
        Box::new(packed_moment_grid),
        Box::new(cubic_moment_grid),
        Box::new(spectral_glyph),
        Box::new(legendre_glyph),
        Box::new(low_rank_integral),
        Box::new(half_low_rank),
        Box::new(summed_area_table),
        Box::new(mesh),
        Box::new(triangle_area),
        Box::new(sdf),
        Box::new(msdf),
        Box::new(displacement),
        Box::new(covariant),
        Box::new(unit_normal),
        Box::new(sdf_sat),
        Box::new(packed_sdf_sat),
        Box::new(cubic_sdf),
        Box::new(gradient_sdf),
        Box::new(curvature_sdf),
        Box::new(slug),
        Box::new(adaptive),
        Box::new(lod),
        Box::new(hybrid),
        Box::new(cell_axial),
        Box::new(implicit),
        Box::new(implicit_quadrature),
        Box::new(direct),
        Box::new(edge_flux),
        Box::new(event_flux),
        Box::new(bilinear_area),
        Box::new(half_edge_flux),
        Box::new(packed_edge_flux),
        Box::new(flux_bvh),
        Box::new(compact_flux_bvh),
        Box::new(polygon_flux),
        Box::new(outline_bvh),
        Box::new(reference),
        Box::new(exact_strips),
        Box::new(interval_strips),
        Box::new(scanline_strips),
        Box::new(strip_cells),
    ] {
        validate_common_scene_contract(&gl, &font, &layout, renderer);
    }

    // A missing or partial texture upload produces a dramatically sparse frame.
    let bitmap_covered = covered_pixel_count(&bitmap_pixels);
    let pyramid_covered = covered_pixel_count(&pyramid_pixels);
    let analytic_haar_covered = covered_pixel_count(&analytic_haar_pixels);
    let spline_area_tree_covered = covered_pixel_count(&spline_area_tree_pixels);
    let area_quadtree_covered = covered_pixel_count(&area_quadtree_pixels);
    let moment_area_tree_covered = covered_pixel_count(&moment_area_tree_pixels);
    let moment_grid_covered = covered_pixel_count(&moment_grid_pixels);
    let moment_edge_grid_covered = covered_pixel_count(&moment_edge_grid_pixels);
    let second_moment_grid_covered = covered_pixel_count(&second_moment_grid_pixels);
    let full_moment_grid_covered = covered_pixel_count(&full_moment_grid_pixels);
    let packed_moment_grid_covered = covered_pixel_count(&packed_moment_grid_pixels);
    let cubic_moment_grid_covered = covered_pixel_count(&cubic_moment_grid_pixels);
    let spectral_glyph_covered = covered_pixel_count(&spectral_glyph_pixels);
    let low_rank_integral_covered = covered_pixel_count(&low_rank_integral_pixels);
    let half_low_rank_covered = covered_pixel_count(&half_low_rank_pixels);
    let mesh_covered = covered_pixel_count(&mesh_pixels);
    let sat_covered = covered_pixel_count(&sat_pixels);
    let sdf_covered = covered_pixel_count(&sdf_pixels);
    let msdf_covered = covered_pixel_count(&msdf_pixels);
    let sdf_sat_covered = covered_pixel_count(&sdf_sat_pixels);
    let packed_sdf_sat_covered = covered_pixel_count(&packed_sdf_sat_pixels);
    let cubic_sdf_covered = covered_pixel_count(&cubic_sdf_pixels);
    let gradient_sdf_covered = covered_pixel_count(&gradient_sdf_pixels);
    let curvature_sdf_covered = covered_pixel_count(&curvature_sdf_pixels);
    let slug_covered = covered_pixel_count(&slug_pixels);
    let hybrid_covered = covered_pixel_count(&hybrid_pixels);
    let cell_axial_covered = covered_pixel_count(&cell_axial_pixels);
    let implicit_covered = covered_pixel_count(&implicit_pixels);
    let direct_covered = covered_pixel_count(&direct_pixels);
    let adaptive_covered = covered_pixel_count(&adaptive_pixels);
    let lod_covered = covered_pixel_count(&lod_pixels);
    assert!(
        sdf_covered > bitmap_covered / 3 && sdf_covered < bitmap_covered * 3,
        "SDF coverage {sdf_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        msdf_covered > bitmap_covered / 3 && msdf_covered < bitmap_covered * 3,
        "MSDF coverage {msdf_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        sdf_sat_covered > bitmap_covered / 3 && sdf_sat_covered < bitmap_covered * 3,
        "combined SDF/SAT coverage {sdf_sat_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        packed_sdf_sat_covered > bitmap_covered / 3 && packed_sdf_sat_covered < bitmap_covered * 3,
        "packed SDF/SAT coverage {packed_sdf_sat_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        pyramid_covered > bitmap_covered / 3 && pyramid_covered < bitmap_covered * 3,
        "coverage pyramid coverage {pyramid_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        analytic_haar_covered > bitmap_covered / 3 && analytic_haar_covered < bitmap_covered * 3,
        "analytic Haar coverage {analytic_haar_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        spline_area_tree_covered > bitmap_covered / 3
            && spline_area_tree_covered < bitmap_covered * 3,
        "spline area-tree coverage {spline_area_tree_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        area_quadtree_covered > bitmap_covered / 3 && area_quadtree_covered < bitmap_covered * 3,
        "integrated area-tree coverage {area_quadtree_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        moment_area_tree_covered > bitmap_covered / 3
            && moment_area_tree_covered < bitmap_covered * 3,
        "moment area-tree coverage {moment_area_tree_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        moment_grid_covered > bitmap_covered / 3 && moment_grid_covered < bitmap_covered * 3,
        "moment-grid coverage {moment_grid_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        moment_edge_grid_covered > bitmap_covered / 3
            && moment_edge_grid_covered < bitmap_covered * 3,
        "moment-edge-grid coverage {moment_edge_grid_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        second_moment_grid_covered > bitmap_covered / 3
            && second_moment_grid_covered < bitmap_covered * 3,
        "second-moment-grid coverage {second_moment_grid_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        full_moment_grid_covered > bitmap_covered / 3
            && full_moment_grid_covered < bitmap_covered * 3,
        "full-moment-grid coverage {full_moment_grid_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert_eq!(
        packed_moment_grid_covered, full_moment_grid_covered,
        "packed full moments changed covered-pixel count"
    );
    assert!(
        cubic_moment_grid_covered > bitmap_covered / 3
            && cubic_moment_grid_covered < bitmap_covered * 3,
        "cubic-moment-grid coverage {cubic_moment_grid_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        spectral_glyph_covered > bitmap_covered / 3 && spectral_glyph_covered < bitmap_covered * 3,
        "spectral-glyph coverage {spectral_glyph_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        low_rank_integral_covered > bitmap_covered / 3
            && low_rank_integral_covered < bitmap_covered * 3,
        "low-rank integral coverage {low_rank_integral_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        half_low_rank_covered > bitmap_covered / 3 && half_low_rank_covered < bitmap_covered * 3,
        "half low-rank coverage {half_low_rank_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        mesh_covered > bitmap_covered / 3 && mesh_covered < bitmap_covered * 3,
        "mesh coverage {mesh_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        sat_covered > bitmap_covered / 3 && sat_covered < bitmap_covered * 3,
        "Summed Area Table {sat_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        gradient_sdf_covered > bitmap_covered / 3 && gradient_sdf_covered < bitmap_covered * 3,
        "gradient SDF coverage {gradient_sdf_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        cubic_sdf_covered > bitmap_covered / 3 && cubic_sdf_covered < bitmap_covered * 3,
        "cubic SDF coverage {cubic_sdf_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        curvature_sdf_covered > bitmap_covered / 3 && curvature_sdf_covered < bitmap_covered * 3,
        "curvature SDF coverage {curvature_sdf_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        slug_covered > bitmap_covered / 3 && slug_covered < bitmap_covered * 3,
        "Slug coverage {slug_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        hybrid_covered > bitmap_covered / 3 && hybrid_covered < bitmap_covered * 3,
        "hybrid coverage {hybrid_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        cell_axial_covered > bitmap_covered / 3 && cell_axial_covered < bitmap_covered * 3,
        "cell-axial coverage {cell_axial_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        implicit_covered > bitmap_covered / 3 && implicit_covered < bitmap_covered * 3,
        "implicit-quadratic coverage {implicit_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        direct_covered > bitmap_covered / 3 && direct_covered < bitmap_covered * 3,
        "direct-outline coverage {direct_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        adaptive_covered > bitmap_covered / 3 && adaptive_covered < bitmap_covered * 3,
        "adaptive coverage {adaptive_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    assert!(
        lod_covered > bitmap_covered / 3 && lod_covered < bitmap_covered * 3,
        "LOD coverage {lod_covered} is implausible versus bitmap coverage {bitmap_covered}"
    );
    let adaptive_difference = alpha_mean_absolute_difference(&slug_pixels, &adaptive_pixels);
    assert!(
        adaptive_difference < 1.0,
        "adaptive bands changed Slug coverage by {adaptive_difference:.2} alpha levels on average"
    );
    let analytic_difference = alpha_mean_absolute_difference(&slug_pixels, &hybrid_pixels);
    assert!(
        analytic_difference < 6.0,
        "cell acceleration changed analytic coverage by {analytic_difference:.2} alpha levels on average"
    );
    let cell_axial_difference = alpha_mean_absolute_difference(&slug_pixels, &cell_axial_pixels);
    eprintln!("cell-axial versus Slug whole-frame MAE: {cell_axial_difference:.3}");
    assert!(
        cell_axial_difference < 9.0,
        "cell-axial coverage differs excessively from Slug: {cell_axial_difference:.3}"
    );
    let implicit_difference = alpha_mean_absolute_difference(&slug_pixels, &implicit_pixels);
    eprintln!("implicit quadratics versus Slug whole-frame MAE: {implicit_difference:.3}");
    assert!(
        implicit_difference < 6.0,
        "implicit quadratics differ excessively from Slug: {implicit_difference:.3}"
    );

    let face = font.face();
    let glyph_id = face.glyph_index('O').unwrap().0;
    let bounds = face
        .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
        .unwrap();
    let glyph_px = 300.0;
    let glyph_x = 70.0;
    let baseline_y = 400.0;
    let hole_layout = Layout {
        glyphs: vec![GlyphInstance {
            glyph_id,
            x: glyph_x,
            baseline_y,
            px: glyph_px,
        }],
        ..Layout::default()
    };
    let hole_renderer = SlugRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let hole_pixels = render_and_read(&gl, || {
        hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    let scale = glyph_px / f32::from(font.summary().units_per_em);
    let center_x = glyph_x + f32::from(bounds.x_min + bounds.x_max) * 0.5 * scale;
    let center_y = baseline_y - f32::from(bounds.y_min + bounds.y_max) * 0.5 * scale;
    assert_eq!(
        alpha_at_screen_point(&hole_pixels, center_x, center_y),
        0,
        "Slug non-zero winding must preserve the counter of O"
    );
    let hybrid_hole_renderer = HybridRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let hybrid_hole_pixels = render_and_read(&gl, || {
        hybrid_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&hybrid_hole_pixels, center_x, center_y),
        0,
        "cell-seeded winding must preserve the counter of O"
    );
    let cell_axial_hole_renderer = CellAxialRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let cell_axial_hole_pixels = render_and_read(&gl, || {
        cell_axial_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&cell_axial_hole_pixels, center_x, center_y),
        0,
        "cell-axial winding must preserve the counter of O"
    );
    let implicit_hole_renderer =
        ImplicitQuadraticRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let implicit_hole_pixels = render_and_read(&gl, || {
        implicit_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&implicit_hole_pixels, center_x, center_y),
        0,
        "implicit-quadratic fill must preserve the counter of O"
    );
    let adaptive_hole_renderer = AdaptiveRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let adaptive_hole_pixels = render_and_read(&gl, || {
        adaptive_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&adaptive_hole_pixels, center_x, center_y),
        0,
        "adaptive bands must preserve the counter of O"
    );
    let gradient_hole_renderer = GradientSdfRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let gradient_hole_pixels = render_and_read(&gl, || {
        gradient_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&gradient_hole_pixels, center_x, center_y),
        0,
        "gradient SDF must preserve the counter of O"
    );
    let cubic_hole_renderer = CubicSdfRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let cubic_hole_pixels = render_and_read(&gl, || {
        cubic_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&cubic_hole_pixels, center_x, center_y),
        0,
        "cubic SDF must preserve the counter of O"
    );
    let pyramid_hole_renderer =
        CoveragePyramidRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let pyramid_hole_pixels = render_and_read(&gl, || {
        pyramid_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&pyramid_hole_pixels, center_x, center_y),
        0,
        "coverage pyramid must preserve the counter of O"
    );
    let haar_hole_renderer = AnalyticHaarRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let haar_hole_pixels = render_and_read(&gl, || {
        haar_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&haar_hole_pixels, center_x, center_y),
        0,
        "analytic Haar tree must preserve the counter of O"
    );
    let spline_hole_renderer =
        SplineAreaTreeRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let spline_hole_pixels = render_and_read(&gl, || {
        spline_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&spline_hole_pixels, center_x, center_y),
        0,
        "spline area tree must preserve the counter of O"
    );
    let area_tree_hole_renderer =
        IntegratedAreaTreeRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let area_tree_hole_pixels = render_and_read(&gl, || {
        area_tree_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&area_tree_hole_pixels, center_x, center_y),
        0,
        "integrated area tree must preserve the counter of O"
    );
    let moment_tree_hole_renderer =
        MomentAreaTreeRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let moment_tree_hole_pixels = render_and_read(&gl, || {
        moment_tree_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&moment_tree_hole_pixels, center_x, center_y),
        0,
        "moment area tree must preserve the counter of O"
    );
    let moment_grid_hole_renderer =
        MomentGridRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let moment_grid_hole_pixels = render_and_read(&gl, || {
        moment_grid_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&moment_grid_hole_pixels, center_x, center_y),
        0,
        "moment grid must preserve the counter of O"
    );
    let mesh_hole_renderer = MeshRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let mesh_hole_pixels = render_and_read(&gl, || {
        mesh_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&mesh_hole_pixels, center_x, center_y),
        0,
        "tessellated mesh must preserve the counter of O"
    );
    let sat_hole_renderer = SummedAreaTableRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let sat_hole_pixels = render_and_read(&gl, || {
        sat_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&sat_hole_pixels, center_x, center_y),
        0,
        "Summed Area Table must preserve the counter of O"
    );
    let curvature_hole_renderer =
        CurvatureSdfRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let curvature_hole_pixels = render_and_read(&gl, || {
        curvature_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&curvature_hole_pixels, center_x, center_y),
        0,
        "curvature SDF must preserve the counter of O"
    );
    let sdf_sat_hole_renderer = SdfSatRenderer::new(gl.clone(), &font, &hole_layout).unwrap();
    let sdf_sat_hole_pixels = render_and_read(&gl, || {
        sdf_sat_hole_renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&sdf_sat_hole_pixels, center_x, center_y),
        0,
        "combined SDF/SAT must preserve the counter of O"
    );

    for glyph_px in [4.0, 4096.0] {
        assert_extreme_scale_agreement(&gl, &font, glyph_id, bounds, glyph_px);
    }
    validate_sdf_moderate_zoom(&gl, &font);
    validate_gradient_sdf_zoom(&gl, &font);
    validate_sdf_sat_transition(&gl, &font);
    validate_tiny_lod(&gl, &font);
    validate_tiny_quality_corpus(&gl);
    validate_spline_area_tree(&gl);
    validate_reference_renderer(&gl);
    validate_matched_reference_32x(&gl, &font);
    validate_exact_strip_area(&gl);
    validate_rotated_exact_strip_area(&gl);
    validate_signed_displacement_transform(&gl);
    validate_signed_displacement_scales(&gl);
    validate_ewa_quality(&gl);
    validate_direct_outline(&gl);
    validate_complex_cjk_ttf(&gl);
    validate_rough_decorative_ttf(&gl);
    validate_styled_font_lod(&gl);
    let msdf_font = FontData::load(corpus_font("DejaVuSans.ttf"), 0).unwrap();
    validate_msdf_quality(&gl, &msdf_font);
    validate_msdf_complex_quality(&gl);
    triangle_area_matches_reference_offscreen(gl.clone());
    edge_flux_matches_reference_offscreen(gl);
}

fn validate_exact_strip_area(gl: &Arc<glow::Context>) {
    for (font_name, sample, glyph_px) in [
        ("DejaVuSans.ttf", 'S', 8.0),
        ("DejaVuSans.ttf", 'S', 48.0),
        ("DejaVuSans.ttf", 'S', 384.0),
        ("DancingScript[wght].ttf", 'g', 48.0),
        ("RubikDirt-Regular.ttf", 'R', 8.0),
        ("ipag.ttf", '語', 8.0),
    ] {
        let font = FontData::load(corpus_font(font_name), 0).unwrap();
        let glyph_id = font.face().glyph_index(sample).unwrap().0;
        let glyph = GlyphInstance {
            glyph_id,
            x: 120.25,
            baseline_y: 220.375,
            px: glyph_px,
        };
        let layout = Layout {
            glyphs: vec![glyph],
            ..Layout::default()
        };
        let cpu_grid = if font_name == "ipag.ttf" {
            64
        } else if glyph_px >= 192.0 {
            8
        } else {
            32
        };
        let cpu = cpu_outline_sampled_glyph(&font, &glyph, cpu_grid);
        let exact = ExactAreaStripRenderer::new(gl.clone(), &font, &layout).unwrap();
        let exact_pixels = render_and_read(gl, || {
            exact.render([WIDTH as f32, HEIGHT as f32]);
        });
        let residual = CurveResidualTreeRenderer::new(gl.clone(), &font, &layout).unwrap();
        let residual_pixels = render_and_read(gl, || {
            residual.render([WIDTH as f32, HEIGHT as f32]);
        });
        let interval = IntervalStripRenderer::new(gl.clone(), &font, &layout).unwrap();
        let interval_pixels = render_and_read(gl, || {
            interval.render([WIDTH as f32, HEIGHT as f32]);
        });
        assert_eq!(
            alpha_maximum_difference(&exact_pixels, &interval_pixels),
            0,
            "interval index changed exact coverage for {font_name} {sample} at {glyph_px}px"
        );
        let sampled = ScanlineStripRenderer::new(gl.clone(), &font, &layout).unwrap();
        let sampled_pixels = render_and_read(gl, || {
            sampled.render([WIDTH as f32, HEIGHT as f32]);
        });
        let bounds = font
            .face()
            .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
            .unwrap();
        let scale = glyph.px / f32::from(font.summary().units_per_em);
        let rect = [
            glyph.x + f32::from(bounds.x_min) * scale - 2.0,
            glyph.baseline_y - f32::from(bounds.y_max) * scale - 2.0,
            glyph.x + f32::from(bounds.x_max) * scale + 2.0,
            glyph.baseline_y - f32::from(bounds.y_min) * scale + 2.0,
        ];
        let exact_mae = alpha_mean_absolute_difference_in_rect(&exact_pixels, &cpu, rect);
        let sampled_mae = alpha_mean_absolute_difference_in_rect(&sampled_pixels, &cpu, rect);
        let exact_max = alpha_maximum_difference_in_rect(&exact_pixels, &cpu, rect);
        let sampled_max = alpha_maximum_difference_in_rect(&sampled_pixels, &cpu, rect);
        let residual_mae = alpha_mean_absolute_difference_in_rect(&residual_pixels, &cpu, rect);
        let residual_max = alpha_maximum_difference_in_rect(&residual_pixels, &cpu, rect);
        let residual_exact_mae =
            alpha_mean_absolute_difference_in_rect(&residual_pixels, &exact_pixels, rect);
        let residual_exact_max =
            alpha_maximum_difference_in_rect(&residual_pixels, &exact_pixels, rect);
        eprintln!(
            "{font_name} {sample} {glyph_px}px exact/residual-tree/sample CPU{cpu_grid} MAE/max: {exact_mae:.6}/{exact_max}, {residual_mae:.6}/{residual_max}, {sampled_mae:.6}/{sampled_max}; residual/exact {residual_exact_mae:.6}/{residual_exact_max}"
        );
        if glyph_px < 192.0 {
            assert!(
                exact_mae * 3.0 < sampled_mae && exact_max <= 3,
                "exact integration did not improve {font_name} {sample} at {glyph_px}px: exact {exact_mae:.6}, sampled {sampled_mae:.6}"
            );
        }
        if glyph_px >= 48.0 {
            assert!(
                residual_exact_mae <= 0.02 && residual_exact_max <= 1,
                "curve residuals did not converge to exact strips for {font_name} {sample}: {residual_exact_mae:.6}/{residual_exact_max}"
            );
        }
    }
}

fn validate_rotated_exact_strip_area(gl: &Arc<glow::Context>) {
    let font = FontData::load(corpus_font("DejaVuSans.ttf"), 0).unwrap();
    let glyph_id = font.face().glyph_index('S').unwrap().0;
    let glyph_px = 48.0;
    let units = f32::from(font.summary().units_per_em);
    let scale = glyph_px / units;
    let (sin, cos) = 0.37_f32.sin_cos();
    let scene_glyph = SceneGlyph {
        glyph_id,
        model: [
            cos * scale,
            sin * scale,
            0.0,
            0.0,
            sin * scale,
            -cos * scale,
            0.0,
            0.0,
            0.0,
            0.0,
            scale,
            0.0,
            180.25,
            220.375,
            0.0,
            1.0,
        ],
        color: [1.0; 4],
        order: 0,
    };
    let scene = GlyphScene {
        glyphs: vec![scene_glyph],
    };
    let layout = Layout {
        glyphs: vec![GlyphInstance {
            glyph_id,
            x: 180.25,
            baseline_y: 220.375,
            px: glyph_px,
        }],
        ..Layout::default()
    };
    let cpu = cpu_outline_sampled_scene_glyph(&font, &scene_glyph, 32);
    let mut exact = ExactAreaStripRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(&mut exact, &scene);
    let exact_pixels = render_and_read(gl, || {
        exact.render([WIDTH as f32, HEIGHT as f32]);
    });
    let mut interval = IntervalStripRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(&mut interval, &scene);
    let interval_pixels = render_and_read(gl, || {
        interval.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_maximum_difference(&exact_pixels, &interval_pixels),
        0,
        "interval index changed rotated exact-strip coverage"
    );
    let mut sampled = ScanlineStripRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(&mut sampled, &scene);
    let sampled_pixels = render_and_read(gl, || {
        sampled.render([WIDTH as f32, HEIGHT as f32]);
    });
    let mut spectral = SpectralGlyphRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(&mut spectral, &scene);
    let spectral_pixels = render_and_read(gl, || {
        spectral.render([WIDTH as f32, HEIGHT as f32]);
    });
    let mut legendre = LegendreGlyphRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(&mut legendre, &scene);
    let legendre_pixels = render_and_read(gl, || {
        legendre.render([WIDTH as f32, HEIGHT as f32]);
    });
    let mut low_rank = LowRankIntegralRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(&mut low_rank, &scene);
    let low_rank_pixels = render_and_read(gl, || {
        low_rank.render([WIDTH as f32, HEIGHT as f32]);
    });
    let exact_mae = alpha_edge_mean_absolute_difference(&exact_pixels, &cpu);
    let sampled_mae = alpha_edge_mean_absolute_difference(&sampled_pixels, &cpu);
    let exact_max = alpha_maximum_difference(&exact_pixels, &cpu);
    let sampled_max = alpha_maximum_difference(&sampled_pixels, &cpu);
    let spectral_mae = alpha_edge_mean_absolute_difference(&spectral_pixels, &cpu);
    let spectral_max = alpha_maximum_difference(&spectral_pixels, &cpu);
    let legendre_mae = alpha_edge_mean_absolute_difference(&legendre_pixels, &cpu);
    let legendre_max = alpha_maximum_difference(&legendre_pixels, &cpu);
    let low_rank_mae = alpha_edge_mean_absolute_difference(&low_rank_pixels, &cpu);
    let low_rank_max = alpha_maximum_difference(&low_rank_pixels, &cpu);
    eprintln!(
        "rotated exact/sample/spectral/legendre/low-rank CPU32 edge MAE/max: {exact_mae:.6}/{exact_max}, {sampled_mae:.6}/{sampled_max}, {spectral_mae:.6}/{spectral_max}, {legendre_mae:.6}/{legendre_max}, {low_rank_mae:.6}/{low_rank_max}"
    );
    assert!(
        exact_mae < sampled_mae && exact_mae < 0.3 && exact_max <= 3,
        "rotated exact integration did not improve sampled strips: exact {exact_mae:.6}/{exact_max}, sampled {sampled_mae:.6}/{sampled_max}"
    );
}

fn validate_signed_displacement_transform(gl: &Arc<glow::Context>) {
    let font = FontData::load(corpus_font("DejaVuSans.ttf"), 0).unwrap();
    let glyph_id = font.face().glyph_index('S').unwrap().0;
    let units = f32::from(font.summary().units_per_em);
    let base_scale = 72.0 / units;
    let similarity = measure_signed_displacement_transform(
        gl,
        &font,
        glyph_id,
        base_scale * 1.35,
        base_scale * 1.35,
    );
    let anisotropic = measure_signed_displacement_transform(
        gl,
        &font,
        glyph_id,
        base_scale * 2.4,
        base_scale * 0.34,
    );
    for (label, quality) in [
        ("rotated similarity", similarity),
        ("anisotropic rotated", anisotropic),
    ] {
        eprintln!(
            "{label} scalar/gradient/vector/covariant/unit-normal CPU32 edge MAE/max: {:.3}/{}, {:.3}/{}, {:.3}/{}, {:.3}/{}, {:.3}/{}",
            quality.scalar.0,
            quality.scalar.1,
            quality.gradient.0,
            quality.gradient.1,
            quality.displacement.0,
            quality.displacement.1,
            quality.covariant.0,
            quality.covariant.1,
            quality.unit_normal.0,
            quality.unit_normal.1
        );
        assert!(
            quality.covariant.0 < 40.0,
            "covariant SDF reconstruction became implausible"
        );
    }
}

struct SdfTransformQuality {
    scalar: (f32, u8),
    gradient: (f32, u8),
    displacement: (f32, u8),
    covariant: (f32, u8),
    unit_normal: (f32, u8),
}

fn measure_signed_displacement_transform(
    gl: &Arc<glow::Context>,
    font: &FontData,
    glyph_id: u16,
    scale_x: f32,
    scale_y: f32,
) -> SdfTransformQuality {
    let units = f32::from(font.summary().units_per_em);
    let base_scale = 72.0 / units;
    let (sin, cos) = 0.61_f32.sin_cos();
    let scene_glyph = SceneGlyph {
        glyph_id,
        model: [
            cos * scale_x,
            sin * scale_x,
            0.0,
            0.0,
            sin * scale_y,
            -cos * scale_y,
            0.0,
            0.0,
            0.0,
            0.0,
            base_scale,
            0.0,
            190.25,
            260.375,
            0.0,
            1.0,
        ],
        color: [1.0; 4],
        order: 0,
    };
    let scene = GlyphScene {
        glyphs: vec![scene_glyph],
    };
    let layout = Layout {
        glyphs: vec![GlyphInstance {
            glyph_id,
            x: 190.25,
            baseline_y: 260.375,
            px: 72.0,
        }],
        ..Layout::default()
    };
    let cpu = cpu_outline_sampled_scene_glyph(font, &scene_glyph, 32);
    let mut scalar = SdfRenderer::new(gl.clone(), font, &layout).unwrap();
    Renderer::update_scene(&mut scalar, &scene);
    let scalar_pixels = render_and_read(gl, || {
        scalar.render([WIDTH as f32, HEIGHT as f32]);
    });
    let mut gradient = GradientSdfRenderer::new(gl.clone(), font, &layout).unwrap();
    Renderer::update_scene(&mut gradient, &scene);
    let gradient_pixels = render_and_read(gl, || {
        gradient.render([WIDTH as f32, HEIGHT as f32]);
    });
    let mut displacement = DisplacementFieldRenderer::new(gl.clone(), font, &layout).unwrap();
    Renderer::update_scene(&mut displacement, &scene);
    let displacement_pixels = render_and_read(gl, || {
        displacement.render([WIDTH as f32, HEIGHT as f32]);
    });
    let mut covariant = CovariantSdfRenderer::new(gl.clone(), font, &layout).unwrap();
    Renderer::update_scene(&mut covariant, &scene);
    let covariant_pixels = render_and_read(gl, || {
        covariant.render([WIDTH as f32, HEIGHT as f32]);
    });
    let mut unit_normal = UnitNormalSdfRenderer::new(gl.clone(), font, &layout).unwrap();
    Renderer::update_scene(&mut unit_normal, &scene);
    let unit_normal_pixels = render_and_read(gl, || {
        unit_normal.render([WIDTH as f32, HEIGHT as f32]);
    });
    let quality = |pixels: &[u8]| {
        (
            alpha_edge_mean_absolute_difference(pixels, &cpu),
            alpha_maximum_difference(pixels, &cpu),
        )
    };
    SdfTransformQuality {
        scalar: quality(&scalar_pixels),
        gradient: quality(&gradient_pixels),
        displacement: quality(&displacement_pixels),
        covariant: quality(&covariant_pixels),
        unit_normal: quality(&unit_normal_pixels),
    }
}

fn validate_signed_displacement_scales(gl: &Arc<glow::Context>) {
    for (font_name, sample) in [
        ("DejaVuSans.ttf", 'S'),
        ("DancingScript[wght].ttf", 'g'),
        ("RubikDirt-Regular.ttf", 'R'),
        ("ipag.ttf", '語'),
    ] {
        let font = FontData::load(corpus_font(font_name), 0).unwrap();
        let glyph_id = font.face().glyph_index(sample).unwrap().0;
        for glyph_px in [8.0_f32, 192.0] {
            let layout = Layout {
                glyphs: vec![GlyphInstance {
                    glyph_id,
                    x: 96.25,
                    baseline_y: 350.375,
                    px: glyph_px,
                }],
                ..Layout::default()
            };
            let reference = gpu_reference(gl, &font, &layout);
            let scalar = SdfRenderer::new(gl.clone(), &font, &layout).unwrap();
            let scalar_pixels = render_and_read(gl, || {
                scalar.render([WIDTH as f32, HEIGHT as f32]);
            });
            let displacement = DisplacementFieldRenderer::new(gl.clone(), &font, &layout).unwrap();
            let displacement_pixels = render_and_read(gl, || {
                displacement.render([WIDTH as f32, HEIGHT as f32]);
            });
            let gradient = GradientSdfRenderer::new(gl.clone(), &font, &layout).unwrap();
            let gradient_pixels = render_and_read(gl, || {
                gradient.render([WIDTH as f32, HEIGHT as f32]);
            });
            let covariant = CovariantSdfRenderer::new(gl.clone(), &font, &layout).unwrap();
            let covariant_pixels = render_and_read(gl, || {
                covariant.render([WIDTH as f32, HEIGHT as f32]);
            });
            let unit_normal = UnitNormalSdfRenderer::new(gl.clone(), &font, &layout).unwrap();
            let unit_normal_pixels = render_and_read(gl, || {
                unit_normal.render([WIDTH as f32, HEIGHT as f32]);
            });
            let scalar_mae = alpha_edge_mean_absolute_difference(&scalar_pixels, &reference);
            let gradient_mae = alpha_edge_mean_absolute_difference(&gradient_pixels, &reference);
            let displacement_mae =
                alpha_edge_mean_absolute_difference(&displacement_pixels, &reference);
            let covariant_mae = alpha_edge_mean_absolute_difference(&covariant_pixels, &reference);
            let unit_normal_mae =
                alpha_edge_mean_absolute_difference(&unit_normal_pixels, &reference);
            let scalar_max = alpha_maximum_difference(&scalar_pixels, &reference);
            let gradient_max = alpha_maximum_difference(&gradient_pixels, &reference);
            let displacement_max = alpha_maximum_difference(&displacement_pixels, &reference);
            let covariant_max = alpha_maximum_difference(&covariant_pixels, &reference);
            let unit_normal_max = alpha_maximum_difference(&unit_normal_pixels, &reference);
            eprintln!(
                "unit-normal {font_name} {sample} {glyph_px}px scalar/gradient/vector/covariant/unit-normal edge MAE/max: {scalar_mae:.3}/{scalar_max}, {gradient_mae:.3}/{gradient_max}, {displacement_mae:.3}/{displacement_max}, {covariant_mae:.3}/{covariant_max}, {unit_normal_mae:.3}/{unit_normal_max}"
            );
            assert!(
                unit_normal_mae < 90.0,
                "unit-normal SDF reconstruction failed for {font_name} at {glyph_px}px"
            );
        }
    }
}

fn validate_ewa_quality(gl: &Arc<glow::Context>) {
    let font = FontData::load(corpus_font("DejaVuSans.ttf"), 0).unwrap();
    let glyph_id = font.face().glyph_index('S').unwrap().0;
    let units = f32::from(font.summary().units_per_em);
    let base_scale = 9.0 / units;
    let (sin, cos) = 0.57_f32.sin_cos();
    let scene_glyph = SceneGlyph {
        glyph_id,
        model: [
            cos * base_scale * 3.8,
            sin * base_scale * 3.8,
            0.0,
            0.0,
            sin * base_scale * 0.45,
            -cos * base_scale * 0.45,
            0.0,
            0.0,
            0.0,
            0.0,
            base_scale,
            0.0,
            190.25,
            260.375,
            0.0,
            1.0,
        ],
        color: [1.0; 4],
        order: 0,
    };
    let scene = GlyphScene {
        glyphs: vec![scene_glyph],
    };
    let layout = Layout {
        glyphs: vec![GlyphInstance {
            glyph_id,
            x: 190.25,
            baseline_y: 260.375,
            px: 9.0,
        }],
        ..Layout::default()
    };
    let cpu = cpu_outline_sampled_scene_glyph(&font, &scene_glyph, 32);
    let mut pyramid = CoveragePyramidRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(&mut pyramid, &scene);
    let pyramid_pixels = render_and_read(gl, || {
        pyramid.render([WIDTH as f32, HEIGHT as f32]);
    });
    let mut ewa = EwaCoverageRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(&mut ewa, &scene);
    let ewa_pixels = render_and_read(gl, || {
        ewa.render([WIDTH as f32, HEIGHT as f32]);
    });
    let mut affine = AffineCoverageRenderer::new(gl.clone(), &font, &layout).unwrap();
    Renderer::update_scene(&mut affine, &scene);
    let affine_pixels = render_and_read(gl, || {
        affine.render([WIDTH as f32, HEIGHT as f32]);
    });
    let pyramid_mae = alpha_edge_mean_absolute_difference(&pyramid_pixels, &cpu);
    let ewa_mae = alpha_edge_mean_absolute_difference(&ewa_pixels, &cpu);
    let affine_mae = alpha_edge_mean_absolute_difference(&affine_pixels, &cpu);
    let pyramid_max = alpha_maximum_difference(&pyramid_pixels, &cpu);
    let ewa_max = alpha_maximum_difference(&ewa_pixels, &cpu);
    let affine_max = alpha_maximum_difference(&affine_pixels, &cpu);
    eprintln!(
        "anisotropic tiny pyramid/EWA/affine CPU32 edge MAE/max: {pyramid_mae:.3}/{pyramid_max}, {ewa_mae:.3}/{ewa_max}, {affine_mae:.3}/{affine_max}"
    );
    assert!(ewa_mae < 60.0, "EWA reconstruction became implausible");
    assert!(
        affine_mae < 60.0,
        "affine quadrature reconstruction became implausible"
    );

    for (font_name, sample) in [
        ("DejaVuSans.ttf", 'S'),
        ("DancingScript[wght].ttf", 'g'),
        ("RubikDirt-Regular.ttf", 'R'),
        ("ipag.ttf", '語'),
    ] {
        let font = FontData::load(corpus_font(font_name), 0).unwrap();
        let glyph_id = font.face().glyph_index(sample).unwrap().0;
        let layout = Layout {
            glyphs: vec![GlyphInstance {
                glyph_id,
                x: 120.25,
                baseline_y: 220.375,
                px: 8.0,
            }],
            ..Layout::default()
        };
        let reference = gpu_reference(gl, &font, &layout);
        let pyramid = CoveragePyramidRenderer::new(gl.clone(), &font, &layout).unwrap();
        let pyramid_pixels = render_and_read(gl, || {
            pyramid.render([WIDTH as f32, HEIGHT as f32]);
        });
        let ewa = EwaCoverageRenderer::new(gl.clone(), &font, &layout).unwrap();
        let ewa_pixels = render_and_read(gl, || {
            ewa.render([WIDTH as f32, HEIGHT as f32]);
        });
        let affine = AffineCoverageRenderer::new(gl.clone(), &font, &layout).unwrap();
        let affine_pixels = render_and_read(gl, || {
            affine.render([WIDTH as f32, HEIGHT as f32]);
        });
        let pyramid_mae = alpha_edge_mean_absolute_difference(&pyramid_pixels, &reference);
        let ewa_mae = alpha_edge_mean_absolute_difference(&ewa_pixels, &reference);
        let affine_mae = alpha_edge_mean_absolute_difference(&affine_pixels, &reference);
        let pyramid_max = alpha_maximum_difference(&pyramid_pixels, &reference);
        let ewa_max = alpha_maximum_difference(&ewa_pixels, &reference);
        let affine_max = alpha_maximum_difference(&affine_pixels, &reference);
        eprintln!(
            "coverage {font_name} {sample} 8px pyramid/EWA/affine edge MAE/max: {pyramid_mae:.3}/{pyramid_max}, {ewa_mae:.3}/{ewa_max}, {affine_mae:.3}/{affine_max}"
        );
        assert!(ewa_mae < 90.0, "EWA failed for {font_name}");
        assert!(
            affine_mae < 90.0,
            "affine quadrature failed for {font_name}"
        );
    }
}

fn validate_spline_area_tree(gl: &Arc<glow::Context>) {
    let mut tiny = [0.0_f32; 3];
    let mut large = [0.0_f32; 3];
    for (font_name, sample) in [
        ("DejaVuSans.ttf", 'S'),
        ("DancingScript[wght].ttf", 'g'),
        ("RubikDirt-Regular.ttf", 'R'),
        ("ipag.ttf", '語'),
    ] {
        let font = FontData::load(corpus_font(font_name), 0).unwrap();
        let glyph_id = font.face().glyph_index(sample).unwrap().0;
        let bounds = font
            .face()
            .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
            .unwrap();
        for glyph_px in [8.0_f32, 192.0_f32] {
            let glyph = GlyphInstance {
                glyph_id,
                x: 120.25,
                baseline_y: 280.375,
                px: glyph_px,
            };
            let layout = Layout {
                glyphs: vec![glyph],
                ..Layout::default()
            };
            let reference = gpu_reference(gl, &font, &layout);
            let haar = AnalyticHaarRenderer::new(gl.clone(), &font, &layout).unwrap();
            let haar_pixels = render_and_read(gl, || {
                haar.render([WIDTH as f32, HEIGHT as f32]);
            });
            let spline = SplineAreaTreeRenderer::new(gl.clone(), &font, &layout).unwrap();
            let spline_pixels = render_and_read(gl, || {
                spline.render([WIDTH as f32, HEIGHT as f32]);
            });
            let moments = MomentGridRenderer::new(gl.clone(), &font, &layout).unwrap();
            let moment_pixels = render_and_read(gl, || {
                moments.render([WIDTH as f32, HEIGHT as f32]);
            });
            let scale = glyph_px / f32::from(font.summary().units_per_em);
            let rect = [
                glyph.x + f32::from(bounds.x_min) * scale - 2.0,
                glyph.baseline_y - f32::from(bounds.y_max) * scale - 2.0,
                glyph.x + f32::from(bounds.x_max) * scale + 2.0,
                glyph.baseline_y - f32::from(bounds.y_min) * scale + 2.0,
            ];
            let scores = [
                alpha_mean_absolute_difference_in_rect(&haar_pixels, &reference, rect),
                alpha_mean_absolute_difference_in_rect(&spline_pixels, &reference, rect),
                alpha_mean_absolute_difference_in_rect(&moment_pixels, &reference, rect),
            ];
            let maximum = alpha_maximum_difference_in_rect(&spline_pixels, &reference, rect);
            eprintln!(
                "{font_name} {sample} {glyph_px}px Haar/spline/moment-grid MAE, spline max: {:.3}/{:.3}/{:.3}, {maximum}",
                scores[0], scores[1], scores[2]
            );
            assert!(
                scores[1] < 64.0 && maximum < 255,
                "spline reconstruction failed for {font_name} {sample} at {glyph_px}px: {:.3}/{maximum}",
                scores[1]
            );
            let totals = if glyph_px < 16.0 {
                &mut tiny
            } else {
                &mut large
            };
            for (total, score) in totals.iter_mut().zip(scores) {
                *total += score;
            }
        }
    }
    eprintln!(
        "spline experiment aggregate Haar/spline/moment-grid MAE: 8px {:.3}/{:.3}/{:.3}, 192px {:.3}/{:.3}/{:.3}",
        tiny[0], tiny[1], tiny[2], large[0], large[1], large[2]
    );
}

fn validate_tiny_quality_corpus(gl: &Arc<glow::Context>) {
    let mut mae_totals = [0.0_f32; 21];
    let mut maximum_totals = [0_u16; 21];
    for (name, sample) in [
        ("DejaVuSans.ttf", 'S'),
        ("DejaVuSerif-Italic.ttf", 'S'),
        ("DancingScript[wght].ttf", 'g'),
        ("UnifrakturCook-Bold.ttf", 'W'),
        ("RubikDirt-Regular.ttf", 'R'),
        ("ipag.ttf", '語'),
    ] {
        let font = FontData::load(corpus_font(name), 0).unwrap();
        let glyph_id = font.face().glyph_index(sample).unwrap().0;
        let bounds = font
            .face()
            .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
            .unwrap();
        let glyph_px = 8.0;
        let glyph_x = 120.0;
        let baseline_y = 180.0;
        let layout = Layout {
            glyphs: vec![GlyphInstance {
                glyph_id,
                x: glyph_x,
                baseline_y,
                px: glyph_px,
            }],
            ..Layout::default()
        };
        let analytic_pixels = gpu_reference(gl, &font, &layout);
        let bitmap = BitmapRenderer::new(gl.clone(), &font, &layout).unwrap();
        let bitmap_pixels = render_and_read(gl, || {
            bitmap.render([WIDTH as f32, HEIGHT as f32]);
        });
        let sdf = SdfRenderer::new(gl.clone(), &font, &layout).unwrap();
        let sdf_pixels = render_and_read(gl, || {
            sdf.render([WIDTH as f32, HEIGHT as f32]);
        });
        let sdf_sat = SdfSatRenderer::new(gl.clone(), &font, &layout).unwrap();
        let sdf_sat_pixels = render_and_read(gl, || {
            sdf_sat.render([WIDTH as f32, HEIGHT as f32]);
        });
        let packed_sdf_sat = PackedSdfSatRenderer::new(gl.clone(), &font, &layout).unwrap();
        let packed_sdf_sat_pixels = render_and_read(gl, || {
            packed_sdf_sat.render([WIDTH as f32, HEIGHT as f32]);
        });
        let pyramid = CoveragePyramidRenderer::new(gl.clone(), &font, &layout).unwrap();
        let pyramid_pixels = render_and_read(gl, || {
            pyramid.render([WIDTH as f32, HEIGHT as f32]);
        });
        let analytic_haar = AnalyticHaarRenderer::new(gl.clone(), &font, &layout).unwrap();
        let analytic_haar_pixels = render_and_read(gl, || {
            analytic_haar.render([WIDTH as f32, HEIGHT as f32]);
        });
        let area_quadtree = IntegratedAreaTreeRenderer::new(gl.clone(), &font, &layout).unwrap();
        let area_quadtree_pixels = render_and_read(gl, || {
            area_quadtree.render([WIDTH as f32, HEIGHT as f32]);
        });
        let moment_area_tree = MomentAreaTreeRenderer::new(gl.clone(), &font, &layout).unwrap();
        let moment_area_tree_pixels = render_and_read(gl, || {
            moment_area_tree.render([WIDTH as f32, HEIGHT as f32]);
        });
        let moment_grid = MomentGridRenderer::new(gl.clone(), &font, &layout).unwrap();
        let moment_grid_pixels = render_and_read(gl, || {
            moment_grid.render([WIDTH as f32, HEIGHT as f32]);
        });
        let moment_edge_grid = MomentEdgeGridRenderer::new(gl.clone(), &font, &layout).unwrap();
        let moment_edge_grid_pixels = render_and_read(gl, || {
            moment_edge_grid.render([WIDTH as f32, HEIGHT as f32]);
        });
        let second_moment_grid = SecondMomentGridRenderer::new(gl.clone(), &font, &layout).unwrap();
        let second_moment_grid_pixels = render_and_read(gl, || {
            second_moment_grid.render([WIDTH as f32, HEIGHT as f32]);
        });
        let full_moment_grid = FullMomentGridRenderer::new(gl.clone(), &font, &layout).unwrap();
        let full_moment_grid_pixels = render_and_read(gl, || {
            full_moment_grid.render([WIDTH as f32, HEIGHT as f32]);
        });
        let cubic_moment_grid = CubicMomentGridRenderer::new(gl.clone(), &font, &layout).unwrap();
        let cubic_moment_grid_pixels = render_and_read(gl, || {
            cubic_moment_grid.render([WIDTH as f32, HEIGHT as f32]);
        });
        let spectral_glyph = SpectralGlyphRenderer::new(gl.clone(), &font, &layout).unwrap();
        let spectral_glyph_pixels = render_and_read(gl, || {
            spectral_glyph.render([WIDTH as f32, HEIGHT as f32]);
        });
        let legendre_glyph = LegendreGlyphRenderer::new(gl.clone(), &font, &layout).unwrap();
        let legendre_glyph_pixels = render_and_read(gl, || {
            legendre_glyph.render([WIDTH as f32, HEIGHT as f32]);
        });
        let low_rank_integral = LowRankIntegralRenderer::new(gl.clone(), &font, &layout).unwrap();
        let low_rank_integral_pixels = render_and_read(gl, || {
            low_rank_integral.render([WIDTH as f32, HEIGHT as f32]);
        });
        let half_low_rank = HalfLowRankIntegralRenderer::new(gl.clone(), &font, &layout).unwrap();
        let half_low_rank_pixels = render_and_read(gl, || {
            half_low_rank.render([WIDTH as f32, HEIGHT as f32]);
        });
        let summed_area_table = SummedAreaTableRenderer::new(gl.clone(), &font, &layout).unwrap();
        let sat_pixels = render_and_read(gl, || {
            summed_area_table.render([WIDTH as f32, HEIGHT as f32]);
        });
        let mesh = MeshRenderer::new(gl.clone(), &font, &layout).unwrap();
        let mesh_pixels = render_and_read(gl, || {
            mesh.render([WIDTH as f32, HEIGHT as f32]);
        });
        let implicit = ImplicitQuadraticRenderer::new(gl.clone(), &font, &layout).unwrap();
        let implicit_pixels = render_and_read(gl, || {
            implicit.render([WIDTH as f32, HEIGHT as f32]);
        });
        let scanline = ScanlineStripRenderer::new(gl.clone(), &font, &layout).unwrap();
        let scanline_pixels = render_and_read(gl, || {
            scanline.render([WIDTH as f32, HEIGHT as f32]);
        });
        let scale = glyph_px / f32::from(font.summary().units_per_em);
        let rect = [
            glyph_x + f32::from(bounds.x_min) * scale - 2.0,
            baseline_y - f32::from(bounds.y_max) * scale - 2.0,
            glyph_x + f32::from(bounds.x_max) * scale + 2.0,
            baseline_y - f32::from(bounds.y_min) * scale + 2.0,
        ];
        let score = |pixels: &[u8]| {
            (
                alpha_mean_absolute_difference_in_rect(pixels, &analytic_pixels, rect),
                alpha_maximum_difference_in_rect(pixels, &analytic_pixels, rect),
            )
        };
        let bitmap_score = score(&bitmap_pixels);
        let sdf_score = score(&sdf_pixels);
        let sdf_sat_score = score(&sdf_sat_pixels);
        let packed_sdf_sat_score = score(&packed_sdf_sat_pixels);
        let pyramid_score = score(&pyramid_pixels);
        let analytic_haar_score = score(&analytic_haar_pixels);
        let area_quadtree_score = score(&area_quadtree_pixels);
        let moment_area_tree_score = score(&moment_area_tree_pixels);
        let moment_grid_score = score(&moment_grid_pixels);
        let moment_edge_grid_score = score(&moment_edge_grid_pixels);
        let second_moment_grid_score = score(&second_moment_grid_pixels);
        let full_moment_grid_score = score(&full_moment_grid_pixels);
        let cubic_moment_grid_score = score(&cubic_moment_grid_pixels);
        let sat_score = score(&sat_pixels);
        let mesh_score = score(&mesh_pixels);
        let implicit_score = score(&implicit_pixels);
        let scanline_score = score(&scanline_pixels);
        let spectral_glyph_score = score(&spectral_glyph_pixels);
        let low_rank_integral_score = score(&low_rank_integral_pixels);
        let half_low_rank_score = score(&half_low_rank_pixels);
        let legendre_glyph_score = score(&legendre_glyph_pixels);
        for (index, score) in [
            bitmap_score,
            sdf_score,
            pyramid_score,
            analytic_haar_score,
            area_quadtree_score,
            moment_area_tree_score,
            moment_grid_score,
            moment_edge_grid_score,
            second_moment_grid_score,
            full_moment_grid_score,
            cubic_moment_grid_score,
            sat_score,
            mesh_score,
            implicit_score,
            sdf_sat_score,
            packed_sdf_sat_score,
            scanline_score,
            spectral_glyph_score,
            low_rank_integral_score,
            half_low_rank_score,
            legendre_glyph_score,
        ]
        .into_iter()
        .enumerate()
        {
            mae_totals[index] += score.0;
            maximum_totals[index] += u16::from(score.1);
        }
        eprintln!(
            "8px {name} {sample} MAE/max: bitmap {:.3}/{}, SDF {:.3}/{}, pyramid {:.3}/{}, analytic_haar {:.3}/{}, area_tree {:.3}/{}, moment_tree {:.3}/{}, moment_grid {:.3}/{}, moment_edge {:.3}/{}, second_moment {:.3}/{}, full_moment {:.3}/{}, cubic_moment {:.3}/{}, summed_area_table {:.3}/{}, mesh {:.3}/{}, implicit {:.3}/{}, SDF+SAT {:.3}/{}, packed {:.3}/{}, strips {:.3}/{}, spectral {:.3}/{}, low_rank {:.3}/{}, half_low_rank {:.3}/{}, legendre {:.3}/{}",
            bitmap_score.0,
            bitmap_score.1,
            sdf_score.0,
            sdf_score.1,
            pyramid_score.0,
            pyramid_score.1,
            analytic_haar_score.0,
            analytic_haar_score.1,
            area_quadtree_score.0,
            area_quadtree_score.1,
            moment_area_tree_score.0,
            moment_area_tree_score.1,
            moment_grid_score.0,
            moment_grid_score.1,
            moment_edge_grid_score.0,
            moment_edge_grid_score.1,
            second_moment_grid_score.0,
            second_moment_grid_score.1,
            full_moment_grid_score.0,
            full_moment_grid_score.1,
            cubic_moment_grid_score.0,
            cubic_moment_grid_score.1,
            sat_score.0,
            sat_score.1,
            mesh_score.0,
            mesh_score.1,
            implicit_score.0,
            implicit_score.1,
            sdf_sat_score.0,
            sdf_sat_score.1,
            packed_sdf_sat_score.0,
            packed_sdf_sat_score.1,
            scanline_score.0,
            scanline_score.1,
            spectral_glyph_score.0,
            spectral_glyph_score.1,
            low_rank_integral_score.0,
            low_rank_integral_score.1,
            half_low_rank_score.0,
            half_low_rank_score.1,
            legendre_glyph_score.0,
            legendre_glyph_score.1,
        );
        assert!(
            [
                bitmap_score.0,
                sdf_score.0,
                pyramid_score.0,
                analytic_haar_score.0,
                area_quadtree_score.0,
                moment_area_tree_score.0,
                moment_grid_score.0,
                moment_edge_grid_score.0,
                second_moment_grid_score.0,
                full_moment_grid_score.0,
                cubic_moment_grid_score.0,
                sat_score.0,
                mesh_score.0,
                implicit_score.0,
                sdf_sat_score.0,
                packed_sdf_sat_score.0,
                scanline_score.0,
                spectral_glyph_score.0,
                low_rank_integral_score.0,
                half_low_rank_score.0,
                legendre_glyph_score.0
            ]
            .iter()
            .all(|value| value.is_finite()),
            "{name} produced a non-finite quality score"
        );
    }
    eprintln!(
        "8px corpus totals MAE/max: bitmap {:.3}/{}, SDF {:.3}/{}, pyramid {:.3}/{}, analytic_haar {:.3}/{}, area_tree {:.3}/{}, moment_tree {:.3}/{}, moment_grid {:.3}/{}, moment_edge {:.3}/{}, second_moment {:.3}/{}, full_moment {:.3}/{}, cubic_moment {:.3}/{}, summed_area_table {:.3}/{}, mesh {:.3}/{}, implicit {:.3}/{}, SDF+SAT {:.3}/{}, packed {:.3}/{}, strips {:.3}/{}, spectral {:.3}/{}, low_rank {:.3}/{}, half_low_rank {:.3}/{}, legendre {:.3}/{}",
        mae_totals[0],
        maximum_totals[0],
        mae_totals[1],
        maximum_totals[1],
        mae_totals[2],
        maximum_totals[2],
        mae_totals[3],
        maximum_totals[3],
        mae_totals[4],
        maximum_totals[4],
        mae_totals[5],
        maximum_totals[5],
        mae_totals[6],
        maximum_totals[6],
        mae_totals[7],
        maximum_totals[7],
        mae_totals[8],
        maximum_totals[8],
        mae_totals[9],
        maximum_totals[9],
        mae_totals[10],
        maximum_totals[10],
        mae_totals[11],
        maximum_totals[11],
        mae_totals[12],
        maximum_totals[12],
        mae_totals[13],
        maximum_totals[13],
        mae_totals[14],
        maximum_totals[14],
        mae_totals[15],
        maximum_totals[15],
        mae_totals[16],
        maximum_totals[16],
        mae_totals[17],
        maximum_totals[17],
        mae_totals[18],
        maximum_totals[18],
        mae_totals[19],
        maximum_totals[19],
        mae_totals[20],
        maximum_totals[20],
    );
    assert!(
        mae_totals[2] < mae_totals[0]
            && mae_totals[2] < mae_totals[1]
            && maximum_totals[2] < maximum_totals[0]
            && maximum_totals[2] < maximum_totals[1],
        "coverage pyramid must beat bitmap and SDF aggregate MAE/max across the tiny font corpus"
    );
    assert!(
        mae_totals[11] < mae_totals[1] && maximum_totals[11] < maximum_totals[1],
        "Summed Area Table must beat SDF aggregate MAE/max across the tiny font corpus"
    );
    assert!(
        mae_totals[3] < mae_totals[2] && maximum_totals[3] < maximum_totals[2],
        "analytic Haar tree must improve on the coverage-pyramid aggregate: Haar {:.3}/{}, pyramid {:.3}/{}",
        mae_totals[3],
        maximum_totals[3],
        mae_totals[2],
        maximum_totals[2]
    );
    assert!(
        mae_totals[4] < mae_totals[3] && maximum_totals[4] < maximum_totals[3],
        "direct area-tree integration must improve on Haar reconstruction: area {:.3}/{}, Haar {:.3}/{}",
        mae_totals[4],
        maximum_totals[4],
        mae_totals[3],
        maximum_totals[3]
    );
    assert!(
        mae_totals[5] < mae_totals[4] && maximum_totals[5] < maximum_totals[4],
        "first moments must improve uniform area-tree residuals: moment {:.3}/{}, area {:.3}/{}",
        mae_totals[5],
        maximum_totals[5],
        mae_totals[4],
        maximum_totals[4]
    );
    assert!(
        mae_totals[5] <= mae_totals[11] + 0.5 && maximum_totals[5] <= maximum_totals[11] + 12,
        "moment tree must stay near dense-SAT corpus quality: moment {:.3}/{}, SAT {:.3}/{}",
        mae_totals[5],
        maximum_totals[5],
        mae_totals[11],
        maximum_totals[11]
    );
    assert!(
        mae_totals[6] <= mae_totals[11] + 1.0 && maximum_totals[6] <= maximum_totals[11] + 16,
        "fixed moment grid must stay near dense-SAT corpus quality: grid {:.3}/{}, SAT {:.3}/{}",
        mae_totals[6],
        maximum_totals[6],
        mae_totals[11],
        maximum_totals[11]
    );
    assert!(
        mae_totals[7] <= mae_totals[11] + 1.0 && maximum_totals[7] <= maximum_totals[11] + 12,
        "moment edge grid must stay near dense-SAT corpus quality: edge {:.3}/{}, SAT {:.3}/{}",
        mae_totals[7],
        maximum_totals[7],
        mae_totals[11],
        maximum_totals[11]
    );
    assert!(
        mae_totals[8] <= mae_totals[11] + 1.0 && maximum_totals[8] <= maximum_totals[11] + 16,
        "second-moment grid must stay near dense-SAT corpus quality: second {:.3}/{}, SAT {:.3}/{}",
        mae_totals[8],
        maximum_totals[8],
        mae_totals[11],
        maximum_totals[11]
    );
    assert!(
        mae_totals[9] <= mae_totals[11] + 1.0 && maximum_totals[9] <= maximum_totals[11] + 16,
        "full-moment grid must stay near dense-SAT corpus quality: full {:.3}/{}, SAT {:.3}/{}",
        mae_totals[9],
        maximum_totals[9],
        mae_totals[11],
        maximum_totals[11]
    );
    assert!(
        mae_totals[10] <= mae_totals[11] + 0.5 && maximum_totals[10] <= maximum_totals[11] + 16,
        "cubic-moment grid must stay near dense-SAT corpus quality: cubic {:.3}/{}, SAT {:.3}/{}",
        mae_totals[10],
        maximum_totals[10],
        mae_totals[11],
        maximum_totals[11]
    );
    assert!(
        mae_totals[13] < mae_totals[0]
            && mae_totals[13] < mae_totals[1]
            && maximum_totals[13] < maximum_totals[0]
            && maximum_totals[13] < maximum_totals[1],
        "implicit quadratics must beat bitmap and SDF aggregate MAE/max across the tiny font corpus"
    );
    assert!(
        mae_totals[14] < mae_totals[1]
            && mae_totals[14] < mae_totals[2]
            && maximum_totals[14] < maximum_totals[1]
            && maximum_totals[14] < maximum_totals[2],
        "combined SDF/SAT must beat scalar SDF and the coverage pyramid across the outline-reference corpus"
    );
    assert!(
        mae_totals[15] <= mae_totals[14] + 4.0 && maximum_totals[15] <= maximum_totals[14] + 80,
        "packed SDF/SAT lost too much corpus quality: packed {:.3}/{}, R32F {:.3}/{}",
        mae_totals[15],
        maximum_totals[15],
        mae_totals[14],
        maximum_totals[14]
    );
    assert!(
        mae_totals[16] < mae_totals[12] && maximum_totals[16] < maximum_totals[12],
        "scanline strips must improve on mesh aggregate tiny quality: strips {:.3}/{}, mesh {:.3}/{}",
        mae_totals[16],
        maximum_totals[16],
        mae_totals[12],
        maximum_totals[12]
    );
    assert!(
        mae_totals[17] < mae_totals[2] && maximum_totals[17] < maximum_totals[2],
        "spectral glyph must improve on coverage-pyramid aggregate tiny quality: spectral {:.3}/{}, pyramid {:.3}/{}",
        mae_totals[17],
        maximum_totals[17],
        mae_totals[2],
        maximum_totals[2]
    );
    assert!(
        mae_totals[18] <= mae_totals[11] + 2.0 && maximum_totals[18] <= maximum_totals[11] + 16,
        "low-rank integral must stay near dense-SAT corpus quality: low rank {:.3}/{}, SAT {:.3}/{}",
        mae_totals[18],
        maximum_totals[18],
        mae_totals[11],
        maximum_totals[11]
    );
    assert!(
        mae_totals[19] <= mae_totals[18] + 2.0 && maximum_totals[19] <= maximum_totals[18] + 32,
        "half-float low-rank prefixes lost too much corpus quality: half {:.3}/{}, full {:.3}/{}",
        mae_totals[19],
        maximum_totals[19],
        mae_totals[18],
        maximum_totals[18]
    );
}

fn validate_reference_renderer(gl: &Arc<glow::Context>) {
    let font = FontData::load(corpus_font("DejaVuSans.ttf"), 0).unwrap();
    let glyph_id = font.face().glyph_index('S').unwrap().0;
    let glyph = GlyphInstance {
        glyph_id,
        x: 120.0,
        baseline_y: 180.0,
        px: 8.0,
    };
    let layout = Layout {
        glyphs: vec![glyph],
        ..Layout::default()
    };
    let gpu = gpu_reference(gl, &font, &layout);
    let cpu = cpu_supersampled_glyph(&font, &glyph, 32);
    let bounds = font
        .face()
        .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
        .unwrap();
    let scale = glyph.px / f32::from(font.summary().units_per_em);
    let rect = [
        glyph.x + f32::from(bounds.x_min) * scale - 2.0,
        glyph.baseline_y - f32::from(bounds.y_max) * scale - 2.0,
        glyph.x + f32::from(bounds.x_max) * scale + 2.0,
        glyph.baseline_y - f32::from(bounds.y_min) * scale + 2.0,
    ];
    let difference = alpha_mean_absolute_difference_in_rect(&gpu, &cpu, rect);
    eprintln!("GPU 8×8 outline reference versus CPU 32× reference MAE: {difference:.4}");
    assert!(
        difference < 2.0,
        "GPU outline reference disagrees with independent CPU reference: {difference:.4}"
    );
}

fn validate_matched_reference_32x(gl: &Arc<glow::Context>, font: &FontData) {
    let glyph_id = font.face().glyph_index('S').unwrap().0;
    let bounds = font
        .face()
        .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
        .unwrap();
    let glyph = GlyphInstance {
        glyph_id,
        x: 120.25,
        baseline_y: 220.375,
        px: 48.0,
    };
    let layout = Layout {
        glyphs: vec![glyph],
        ..Layout::default()
    };
    let gpu_32x = gpu_reference_with_grid(gl, font, &layout, 32);
    let cpu_32x = cpu_outline_sampled_glyph(font, &glyph, 32);
    let scale = glyph.px / f32::from(font.summary().units_per_em);
    let rect = [
        glyph.x + f32::from(bounds.x_min) * scale - 2.0,
        glyph.baseline_y - f32::from(bounds.y_max) * scale - 2.0,
        glyph.x + f32::from(bounds.x_max) * scale + 2.0,
        glyph.baseline_y - f32::from(bounds.y_min) * scale + 2.0,
    ];
    let mean = alpha_mean_absolute_difference_in_rect(&gpu_32x, &cpu_32x, rect);
    let maximum = alpha_maximum_difference_in_rect(&gpu_32x, &cpu_32x, rect);
    eprintln!("matched CPU/GPU 32× outline reference MAE/max: {mean:.6}/{maximum}");
    assert!(
        mean < 0.05 && maximum <= 1,
        "32× GPU outline evaluation disagrees with the matched CPU implementation: {mean:.6}/{maximum}"
    );
}

fn validate_direct_outline(gl: &Arc<glow::Context>) {
    let mut tiny_total = 0.0;
    let mut large_total = 0.0;
    let mut strip_tiny_total = 0.0;
    let mut strip_large_total = 0.0;
    let mut quadrature_tiny_total = 0.0;
    let mut quadrature_large_total = 0.0;
    let mut cache_tiny_total = 0.0;
    let mut cache_large_total = 0.0;
    for (name, sample) in [
        ("DejaVuSans.ttf", 'S'),
        ("DancingScript[wght].ttf", 'g'),
        ("RubikDirt-Regular.ttf", 'R'),
        ("ipag.ttf", '語'),
    ] {
        let font = FontData::load(corpus_font(name), 0).unwrap();
        let glyph_id = font.face().glyph_index(sample).unwrap().0;
        let bounds = font
            .face()
            .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
            .unwrap();
        for glyph_px in [8.0, 192.0] {
            let glyph = GlyphInstance {
                glyph_id,
                x: 120.0,
                baseline_y: 280.0,
                px: glyph_px,
            };
            let layout = Layout {
                glyphs: vec![glyph],
                ..Layout::default()
            };
            let reference = gpu_reference(gl, &font, &layout);
            let direct = DirectOutlineRenderer::new(gl.clone(), &font, &layout).unwrap();
            let pixels = render_and_read(gl, || {
                direct.render([WIDTH as f32, HEIGHT as f32]);
            });
            let outline_bvh = BvhOutlineRenderer::new(gl.clone(), &font, &layout).unwrap();
            let bvh_pixels = render_and_read(gl, || {
                outline_bvh.render([WIDTH as f32, HEIGHT as f32]);
            });
            assert_eq!(
                alpha_maximum_difference(&pixels, &bvh_pixels),
                0,
                "outline BVH changed direct coverage for {name} {sample} at {glyph_px}px"
            );
            let scanline = ScanlineStripRenderer::new(gl.clone(), &font, &layout).unwrap();
            let scanline_pixels = render_and_read(gl, || {
                scanline.render([WIDTH as f32, HEIGHT as f32]);
            });
            let quadrature = QuadratureImplicitRenderer::new(gl.clone(), &font, &layout).unwrap();
            let quadrature_pixels = render_and_read(gl, || {
                quadrature.render([WIDTH as f32, HEIGHT as f32]);
            });
            let scale_cache = ScaleCacheRenderer::new(gl.clone(), &font, &layout).unwrap();
            let cache_pixels = render_and_read(gl, || {
                scale_cache.render([WIDTH as f32, HEIGHT as f32]);
            });
            let covered = covered_pixel_count(&pixels);
            eprintln!("direct outline {name} {sample} {glyph_px}px covered pixels: {covered}");
            assert!(
                covered > 0,
                "direct outline produced no coverage for {name} {sample} at {glyph_px}px"
            );
            let scale = glyph_px / f32::from(font.summary().units_per_em);
            let rect = [
                glyph.x + f32::from(bounds.x_min) * scale - 2.0,
                glyph.baseline_y - f32::from(bounds.y_max) * scale - 2.0,
                glyph.x + f32::from(bounds.x_max) * scale + 2.0,
                glyph.baseline_y - f32::from(bounds.y_min) * scale + 2.0,
            ];
            let mae = alpha_mean_absolute_difference_in_rect(&pixels, &reference, rect);
            let maximum = alpha_maximum_difference_in_rect(&pixels, &reference, rect);
            let strip_mae =
                alpha_mean_absolute_difference_in_rect(&scanline_pixels, &reference, rect);
            let strip_maximum =
                alpha_maximum_difference_in_rect(&scanline_pixels, &reference, rect);
            let quadrature_mae =
                alpha_mean_absolute_difference_in_rect(&quadrature_pixels, &reference, rect);
            let quadrature_maximum =
                alpha_maximum_difference_in_rect(&quadrature_pixels, &reference, rect);
            let cache_mae = alpha_mean_absolute_difference_in_rect(&cache_pixels, &reference, rect);
            let cache_maximum = alpha_maximum_difference_in_rect(&cache_pixels, &reference, rect);
            eprintln!(
                "direct/strip/quadrature/cache {name} {sample} {glyph_px}px outline-reference MAE/max: {mae:.3}/{maximum}, {strip_mae:.3}/{strip_maximum}, {quadrature_mae:.3}/{quadrature_maximum}, {cache_mae:.3}/{cache_maximum}"
            );
            assert!(
                mae.is_finite() && mae < 40.0,
                "direct outline quality failure for {name} {sample} at {glyph_px}px: {mae:.3}/{maximum}"
            );
            if glyph_px <= 8.0 {
                tiny_total += mae;
                strip_tiny_total += strip_mae;
                quadrature_tiny_total += quadrature_mae;
                cache_tiny_total += cache_mae;
            } else {
                large_total += mae;
                strip_large_total += strip_mae;
                quadrature_large_total += quadrature_mae;
                cache_large_total += cache_mae;
            }
        }
    }
    eprintln!(
        "direct/strip/quadrature/cache four-font outline-reference totals: 8px {tiny_total:.3}/{strip_tiny_total:.3}/{quadrature_tiny_total:.3}/{cache_tiny_total:.3}, 192px {large_total:.3}/{strip_large_total:.3}/{quadrature_large_total:.3}/{cache_large_total:.3}"
    );
    assert!(
        strip_tiny_total < 60.0 && strip_large_total < 40.0,
        "scanline-strip quality is implausible: {strip_tiny_total:.3}/{strip_large_total:.3}"
    );

    let font = FontData::load(corpus_font("DejaVuSans.ttf"), 0).unwrap();
    let glyph_id = font.face().glyph_index('O').unwrap().0;
    let layout = Layout {
        glyphs: vec![GlyphInstance {
            glyph_id,
            x: 70.0,
            baseline_y: 400.0,
            px: 300.0,
        }],
        ..Layout::default()
    };
    let renderer = DirectOutlineRenderer::new(gl.clone(), &font, &layout).unwrap();
    let pixels = render_and_read(gl, || {
        renderer.render([WIDTH as f32, HEIGHT as f32]);
    });
    let bounds = font
        .face()
        .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
        .unwrap();
    let scale = 300.0 / f32::from(font.summary().units_per_em);
    let center_x = 70.0 + f32::from(bounds.x_min + bounds.x_max) * 0.5 * scale;
    let center_y = 400.0 - f32::from(bounds.y_min + bounds.y_max) * 0.5 * scale;
    assert_eq!(
        alpha_at_screen_point(&pixels, center_x, center_y),
        0,
        "direct outline must preserve O's counter"
    );
    let scanline = ScanlineStripRenderer::new(gl.clone(), &font, &layout).unwrap();
    let scanline_pixels = render_and_read(gl, || {
        scanline.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_eq!(
        alpha_at_screen_point(&scanline_pixels, center_x, center_y),
        0,
        "scanline strips must preserve O's counter"
    );
}

fn validate_gradient_sdf_zoom(gl: &Arc<glow::Context>, font: &FontData) {
    for sample in ['A', 'S'] {
        let glyph_id = font.face().glyph_index(sample).unwrap().0;
        let bounds = font
            .face()
            .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
            .unwrap();
        for glyph_px in [192.0, 384.0, 768.0] {
            let scale = glyph_px / f32::from(font.summary().units_per_em);
            let glyph_x = WIDTH as f32 * 0.5 - f32::from(bounds.x_min + bounds.x_max) * 0.5 * scale;
            let baseline_y =
                HEIGHT as f32 * 0.5 + f32::from(bounds.y_min + bounds.y_max) * 0.5 * scale;
            let layout = Layout {
                glyphs: vec![GlyphInstance {
                    glyph_id,
                    x: glyph_x,
                    baseline_y,
                    px: glyph_px,
                }],
                ..Layout::default()
            };
            let analytic_pixels = gpu_reference(gl, font, &layout);
            let sdf = SdfRenderer::new(gl.clone(), font, &layout).unwrap();
            let sdf_pixels = render_and_read(gl, || {
                sdf.render([WIDTH as f32, HEIGHT as f32]);
            });
            let sdf_sat = SdfSatRenderer::new(gl.clone(), font, &layout).unwrap();
            let sdf_sat_pixels = render_and_read(gl, || {
                sdf_sat.render([WIDTH as f32, HEIGHT as f32]);
            });
            let packed_sdf_sat = PackedSdfSatRenderer::new(gl.clone(), font, &layout).unwrap();
            let packed_sdf_sat_pixels = render_and_read(gl, || {
                packed_sdf_sat.render([WIDTH as f32, HEIGHT as f32]);
            });
            let gradient = GradientSdfRenderer::new(gl.clone(), font, &layout).unwrap();
            let gradient_pixels = render_and_read(gl, || {
                gradient.render([WIDTH as f32, HEIGHT as f32]);
            });
            let cubic = CubicSdfRenderer::new(gl.clone(), font, &layout).unwrap();
            let cubic_pixels = render_and_read(gl, || {
                cubic.render([WIDTH as f32, HEIGHT as f32]);
            });
            let curvature = CurvatureSdfRenderer::new(gl.clone(), font, &layout).unwrap();
            let curvature_pixels = render_and_read(gl, || {
                curvature.render([WIDTH as f32, HEIGHT as f32]);
            });
            let mesh = MeshRenderer::new(gl.clone(), font, &layout).unwrap();
            let mesh_pixels = render_and_read(gl, || {
                mesh.render([WIDTH as f32, HEIGHT as f32]);
            });
            let implicit = ImplicitQuadraticRenderer::new(gl.clone(), font, &layout).unwrap();
            let implicit_pixels = render_and_read(gl, || {
                implicit.render([WIDTH as f32, HEIGHT as f32]);
            });
            let scanline = ScanlineStripRenderer::new(gl.clone(), font, &layout).unwrap();
            let scanline_pixels = render_and_read(gl, || {
                scanline.render([WIDTH as f32, HEIGHT as f32]);
            });
            let moment_grid = MomentGridRenderer::new(gl.clone(), font, &layout).unwrap();
            let moment_grid_pixels = render_and_read(gl, || {
                moment_grid.render([WIDTH as f32, HEIGHT as f32]);
            });
            let moment_edge_grid = MomentEdgeGridRenderer::new(gl.clone(), font, &layout).unwrap();
            let moment_edge_grid_pixels = render_and_read(gl, || {
                moment_edge_grid.render([WIDTH as f32, HEIGHT as f32]);
            });
            let second_moment_grid =
                SecondMomentGridRenderer::new(gl.clone(), font, &layout).unwrap();
            let second_moment_grid_pixels = render_and_read(gl, || {
                second_moment_grid.render([WIDTH as f32, HEIGHT as f32]);
            });
            let full_moment_grid = FullMomentGridRenderer::new(gl.clone(), font, &layout).unwrap();
            let full_moment_grid_pixels = render_and_read(gl, || {
                full_moment_grid.render([WIDTH as f32, HEIGHT as f32]);
            });
            let cubic_moment_grid =
                CubicMomentGridRenderer::new(gl.clone(), font, &layout).unwrap();
            let cubic_moment_grid_pixels = render_and_read(gl, || {
                cubic_moment_grid.render([WIDTH as f32, HEIGHT as f32]);
            });
            let spectral_glyph = SpectralGlyphRenderer::new(gl.clone(), font, &layout).unwrap();
            let spectral_glyph_pixels = render_and_read(gl, || {
                spectral_glyph.render([WIDTH as f32, HEIGHT as f32]);
            });
            let legendre_glyph = LegendreGlyphRenderer::new(gl.clone(), font, &layout).unwrap();
            let legendre_glyph_pixels = render_and_read(gl, || {
                legendre_glyph.render([WIDTH as f32, HEIGHT as f32]);
            });
            let low_rank_integral =
                LowRankIntegralRenderer::new(gl.clone(), font, &layout).unwrap();
            let low_rank_integral_pixels = render_and_read(gl, || {
                low_rank_integral.render([WIDTH as f32, HEIGHT as f32]);
            });
            let scalar_error = alpha_edge_mean_absolute_difference(&sdf_pixels, &analytic_pixels);
            let sdf_sat_error =
                alpha_edge_mean_absolute_difference(&sdf_sat_pixels, &analytic_pixels);
            let packed_sdf_sat_error =
                alpha_edge_mean_absolute_difference(&packed_sdf_sat_pixels, &analytic_pixels);
            let gradient_error =
                alpha_edge_mean_absolute_difference(&gradient_pixels, &analytic_pixels);
            let cubic_error = alpha_edge_mean_absolute_difference(&cubic_pixels, &analytic_pixels);
            let curvature_error =
                alpha_edge_mean_absolute_difference(&curvature_pixels, &analytic_pixels);
            let mesh_error = alpha_edge_mean_absolute_difference(&mesh_pixels, &analytic_pixels);
            let implicit_error =
                alpha_edge_mean_absolute_difference(&implicit_pixels, &analytic_pixels);
            let scanline_error =
                alpha_edge_mean_absolute_difference(&scanline_pixels, &analytic_pixels);
            let moment_grid_error =
                alpha_edge_mean_absolute_difference(&moment_grid_pixels, &analytic_pixels);
            let moment_edge_grid_error =
                alpha_edge_mean_absolute_difference(&moment_edge_grid_pixels, &analytic_pixels);
            let second_moment_grid_error =
                alpha_edge_mean_absolute_difference(&second_moment_grid_pixels, &analytic_pixels);
            let full_moment_grid_error =
                alpha_edge_mean_absolute_difference(&full_moment_grid_pixels, &analytic_pixels);
            let cubic_moment_grid_error =
                alpha_edge_mean_absolute_difference(&cubic_moment_grid_pixels, &analytic_pixels);
            let spectral_glyph_error =
                alpha_edge_mean_absolute_difference(&spectral_glyph_pixels, &analytic_pixels);
            let legendre_glyph_error =
                alpha_edge_mean_absolute_difference(&legendre_glyph_pixels, &analytic_pixels);
            let low_rank_integral_error =
                alpha_edge_mean_absolute_difference(&low_rank_integral_pixels, &analytic_pixels);
            eprintln!(
                "{sample} {glyph_px}px edge MAE: scalar {scalar_error:.3}, SDF+SAT {sdf_sat_error:.3}, packed {packed_sdf_sat_error:.3}, cubic {cubic_error:.3}, gradient {gradient_error:.3}, curvature {curvature_error:.3}, mesh {mesh_error:.3}, implicit {implicit_error:.3}, strips {scanline_error:.3}, moment grid {moment_grid_error:.3}, moment edge {moment_edge_grid_error:.3}, second moment {second_moment_grid_error:.3}, full moment {full_moment_grid_error:.3}, cubic moment {cubic_moment_grid_error:.3}, spectral {spectral_glyph_error:.3}, legendre {legendre_glyph_error:.3}, low rank {low_rank_integral_error:.3}"
            );
            assert!(
                sdf_sat_error <= scalar_error + 1.0,
                "combined SDF/SAT regressed magnified {sample} at {glyph_px}px: scalar {scalar_error:.3}, combined {sdf_sat_error:.3}"
            );
            assert!(
                packed_sdf_sat_error <= scalar_error + 1.5,
                "packed SDF/SAT regressed magnified {sample} at {glyph_px}px: scalar {scalar_error:.3}, packed {packed_sdf_sat_error:.3}"
            );
            if unsafe { gl.get_parameter_i32(glow::SAMPLES) } >= 8 {
                assert!(
                    mesh_error < 65.0,
                    "analytic-fringe mesh regressed {sample} at {glyph_px}px: edge MAE {mesh_error:.3}"
                );
            }
            assert!(
                implicit_error < 65.0,
                "implicit quadratics regressed {sample} at {glyph_px}px: edge MAE {implicit_error:.3}"
            );
            assert!(
                scanline_error < mesh_error + 5.0,
                "scanline strips regressed versus mesh for {sample} at {glyph_px}px: strips {scanline_error:.3}, mesh {mesh_error:.3}"
            );
            assert!(
                moment_grid_error <= scalar_error + 1.0,
                "moment grid regressed scalar SDF magnification for {sample} at {glyph_px}px: grid {moment_grid_error:.3}, SDF {scalar_error:.3}"
            );
            assert!(
                moment_edge_grid_error < 35.0,
                "moment edge grid has implausible magnification error for {sample} at {glyph_px}px: {moment_edge_grid_error:.3}"
            );
            assert!(
                second_moment_grid_error <= scalar_error + 1.0,
                "second-moment grid regressed scalar SDF magnification for {sample} at {glyph_px}px: second {second_moment_grid_error:.3}, SDF {scalar_error:.3}"
            );
            assert!(
                full_moment_grid_error <= scalar_error + 1.0,
                "full-moment grid regressed scalar SDF magnification for {sample} at {glyph_px}px: full {full_moment_grid_error:.3}, SDF {scalar_error:.3}"
            );
            assert!(
                cubic_moment_grid_error <= scalar_error + 1.0,
                "cubic-moment grid regressed scalar SDF magnification for {sample} at {glyph_px}px: cubic {cubic_moment_grid_error:.3}, SDF {scalar_error:.3}"
            );
            assert!(
                spectral_glyph_error.is_finite() && spectral_glyph_error < 100.0,
                "spectral glyph has implausible magnification error for {sample} at {glyph_px}px: {spectral_glyph_error:.3}"
            );
            assert!(
                low_rank_integral_error.is_finite() && low_rank_integral_error < 100.0,
                "low-rank integral has implausible magnification error for {sample} at {glyph_px}px: {low_rank_integral_error:.3}"
            );
        }
    }
}

fn validate_sdf_sat_transition(gl: &Arc<glow::Context>, font: &FontData) {
    let glyph_id = font.face().glyph_index('S').unwrap().0;
    let bounds = font
        .face()
        .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
        .unwrap();
    for glyph_px in [64.0, 80.0, 96.0, 120.0] {
        let glyph = GlyphInstance {
            glyph_id,
            x: 180.0,
            baseline_y: 300.0,
            px: glyph_px,
        };
        let layout = Layout {
            glyphs: vec![glyph],
            ..Layout::default()
        };
        let reference = gpu_reference(gl, font, &layout);
        let renderer = SdfSatRenderer::new(gl.clone(), font, &layout).unwrap();
        let pixels = render_and_read(gl, || {
            renderer.render([WIDTH as f32, HEIGHT as f32]);
        });
        let scale = glyph_px / f32::from(font.summary().units_per_em);
        let rect = [
            glyph.x + f32::from(bounds.x_min) * scale - 2.0,
            glyph.baseline_y - f32::from(bounds.y_max) * scale - 2.0,
            glyph.x + f32::from(bounds.x_max) * scale + 2.0,
            glyph.baseline_y - f32::from(bounds.y_min) * scale + 2.0,
        ];
        let mae = alpha_mean_absolute_difference_in_rect(&pixels, &reference, rect);
        let maximum = alpha_maximum_difference_in_rect(&pixels, &reference, rect);
        eprintln!("SDF+SAT transition {glyph_px}px MAE/max: {mae:.3}/{maximum}");
        assert!(
            mae < 8.0 && maximum < 180,
            "combined SDF/SAT handoff regressed at {glyph_px}px: {mae:.3}/{maximum}"
        );
    }
}

fn validate_tiny_lod(gl: &Arc<glow::Context>, font: &FontData) {
    let glyph_id = font.face().glyph_index('S').unwrap().0;
    let bounds = font
        .face()
        .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
        .unwrap();
    let mut bitmap_total = 0.0;
    let mut sdf_total = 0.0;
    let mut pyramid_total = 0.0;
    let mut sdf_sat_total = 0.0;
    let mut packed_sdf_sat_total = 0.0;
    let mut bitmap_max_total = 0_u16;
    let mut sdf_max_total = 0_u16;
    let mut pyramid_max_total = 0_u16;
    let mut sat_max_total = 0_u16;
    let mut sdf_sat_max_total = 0_u16;
    let mut packed_sdf_sat_max_total = 0_u16;
    let mut strip_total = 0.0;
    let mut strip_max_total = 0_u16;
    for glyph_px in [4.0, 6.0, 8.0, 10.0] {
        let glyph_x = 120.0;
        let baseline_y = 180.0;
        let layout = Layout {
            glyphs: vec![GlyphInstance {
                glyph_id,
                x: glyph_x,
                baseline_y,
                px: glyph_px,
            }],
            ..Layout::default()
        };
        let analytic = AdaptiveRenderer::new(gl.clone(), font, &layout).unwrap();
        let analytic_pixels = render_and_read(gl, || {
            analytic.render([WIDTH as f32, HEIGHT as f32]);
        });
        let reference_pixels = gpu_reference(gl, font, &layout);
        let bitmap = BitmapRenderer::new(gl.clone(), font, &layout).unwrap();
        let bitmap_pixels = render_and_read(gl, || {
            bitmap.render([WIDTH as f32, HEIGHT as f32]);
        });
        let sdf = SdfRenderer::new(gl.clone(), font, &layout).unwrap();
        let sdf_pixels = render_and_read(gl, || {
            sdf.render([WIDTH as f32, HEIGHT as f32]);
        });
        let sdf_sat = SdfSatRenderer::new(gl.clone(), font, &layout).unwrap();
        let sdf_sat_pixels = render_and_read(gl, || {
            sdf_sat.render([WIDTH as f32, HEIGHT as f32]);
        });
        let packed_sdf_sat = PackedSdfSatRenderer::new(gl.clone(), font, &layout).unwrap();
        let packed_sdf_sat_pixels = render_and_read(gl, || {
            packed_sdf_sat.render([WIDTH as f32, HEIGHT as f32]);
        });
        let pyramid = CoveragePyramidRenderer::new(gl.clone(), font, &layout).unwrap();
        let pyramid_pixels = render_and_read(gl, || {
            pyramid.render([WIDTH as f32, HEIGHT as f32]);
        });
        let mesh = MeshRenderer::new(gl.clone(), font, &layout).unwrap();
        let mesh_pixels = render_and_read(gl, || {
            mesh.render([WIDTH as f32, HEIGHT as f32]);
        });
        let implicit = ImplicitQuadraticRenderer::new(gl.clone(), font, &layout).unwrap();
        let implicit_pixels = render_and_read(gl, || {
            implicit.render([WIDTH as f32, HEIGHT as f32]);
        });
        let scanline = ScanlineStripRenderer::new(gl.clone(), font, &layout).unwrap();
        let scanline_pixels = render_and_read(gl, || {
            scanline.render([WIDTH as f32, HEIGHT as f32]);
        });
        let summed_area_table = SummedAreaTableRenderer::new(gl.clone(), font, &layout).unwrap();
        let sat_pixels = render_and_read(gl, || {
            summed_area_table.render([WIDTH as f32, HEIGHT as f32]);
        });
        let lod = LodRenderer::new(gl.clone(), font, &layout).unwrap();
        let lod_pixels = render_and_read(gl, || {
            lod.render([WIDTH as f32, HEIGHT as f32]);
        });
        assert_eq!(
            (
                lod.stats().small_analytic_instances,
                lod.stats().sdf_instances,
                lod.stats().large_analytic_instances,
            ),
            (1, 0, 0)
        );
        assert!(
            alpha_mean_absolute_difference(&analytic_pixels, &lod_pixels) < 0.01,
            "{glyph_px}px LOD must select analytic coverage"
        );
        assert!(
            lod_pixels
                .chunks_exact(4)
                .any(|pixel| pixel[3] > 8 && pixel[3] < 247),
            "{glyph_px}px analytic LOD glyph has no antialiased pixels"
        );
        let scale = glyph_px / f32::from(font.summary().units_per_em);
        let rect = [
            glyph_x + f32::from(bounds.x_min) * scale - 2.0,
            baseline_y - f32::from(bounds.y_max) * scale - 2.0,
            glyph_x + f32::from(bounds.x_max) * scale + 2.0,
            baseline_y - f32::from(bounds.y_min) * scale + 2.0,
        ];
        let bitmap_error =
            alpha_mean_absolute_difference_in_rect(&bitmap_pixels, &reference_pixels, rect);
        let sdf_error =
            alpha_mean_absolute_difference_in_rect(&sdf_pixels, &reference_pixels, rect);
        let sdf_sat_error =
            alpha_mean_absolute_difference_in_rect(&sdf_sat_pixels, &reference_pixels, rect);
        let packed_sdf_sat_error =
            alpha_mean_absolute_difference_in_rect(&packed_sdf_sat_pixels, &reference_pixels, rect);
        let pyramid_error =
            alpha_mean_absolute_difference_in_rect(&pyramid_pixels, &reference_pixels, rect);
        bitmap_total += bitmap_error;
        sdf_total += sdf_error;
        pyramid_total += pyramid_error;
        let bitmap_max = alpha_maximum_difference_in_rect(&bitmap_pixels, &reference_pixels, rect);
        let sdf_max = alpha_maximum_difference_in_rect(&sdf_pixels, &reference_pixels, rect);
        let sdf_sat_max =
            alpha_maximum_difference_in_rect(&sdf_sat_pixels, &reference_pixels, rect);
        let packed_sdf_sat_max =
            alpha_maximum_difference_in_rect(&packed_sdf_sat_pixels, &reference_pixels, rect);
        let pyramid_max =
            alpha_maximum_difference_in_rect(&pyramid_pixels, &reference_pixels, rect);
        let mesh_error =
            alpha_mean_absolute_difference_in_rect(&mesh_pixels, &reference_pixels, rect);
        let mesh_max = alpha_maximum_difference_in_rect(&mesh_pixels, &reference_pixels, rect);
        let implicit_error =
            alpha_mean_absolute_difference_in_rect(&implicit_pixels, &reference_pixels, rect);
        let implicit_max =
            alpha_maximum_difference_in_rect(&implicit_pixels, &reference_pixels, rect);
        let strip_error =
            alpha_mean_absolute_difference_in_rect(&scanline_pixels, &reference_pixels, rect);
        let strip_max = alpha_maximum_difference_in_rect(&scanline_pixels, &reference_pixels, rect);
        let sat_error =
            alpha_mean_absolute_difference_in_rect(&sat_pixels, &reference_pixels, rect);
        let sat_max = alpha_maximum_difference_in_rect(&sat_pixels, &reference_pixels, rect);
        sat_max_total += u16::from(sat_max);
        sdf_sat_total += sdf_sat_error;
        sdf_sat_max_total += u16::from(sdf_sat_max);
        packed_sdf_sat_total += packed_sdf_sat_error;
        packed_sdf_sat_max_total += u16::from(packed_sdf_sat_max);
        bitmap_max_total += u16::from(bitmap_max);
        sdf_max_total += u16::from(sdf_max);
        pyramid_max_total += u16::from(pyramid_max);
        strip_total += strip_error;
        strip_max_total += u16::from(strip_max);
        eprintln!(
            "tiny S {glyph_px}px cropped MAE/max: bitmap {bitmap_error:.3}/{bitmap_max}, SDF {sdf_error:.3}/{sdf_max}, SDF+SAT {sdf_sat_error:.3}/{sdf_sat_max}, packed {packed_sdf_sat_error:.3}/{packed_sdf_sat_max}, pyramid {pyramid_error:.3}/{pyramid_max}, summed_area_table {sat_error:.3}/{sat_max}, mesh {mesh_error:.3}/{mesh_max}, implicit {implicit_error:.3}/{implicit_max}, strips {strip_error:.3}/{strip_max}"
        );
        assert!(
            alpha_maximum_difference_in_rect(&lod_pixels, &analytic_pixels, rect) == 0,
            "{glyph_px}px cropped LOD output must exactly match analytic coverage"
        );
    }
    assert!(
        pyramid_total < bitmap_total && pyramid_total < sdf_total,
        "coverage pyramid aggregate tiny MAE {pyramid_total:.3} must beat bitmap {bitmap_total:.3} and SDF {sdf_total:.3}"
    );
    assert!(
        pyramid_max_total < bitmap_max_total && pyramid_max_total < sdf_max_total,
        "coverage pyramid aggregate maximum error {pyramid_max_total} must beat bitmap {bitmap_max_total} and SDF {sdf_max_total}"
    );
    assert!(
        sat_max_total < pyramid_max_total,
        "summed_area_table aggregate maximum error {sat_max_total} must beat pyramid {pyramid_max_total}"
    );
    assert!(
        sdf_sat_total < sdf_total
            && sdf_sat_total < pyramid_total
            && sdf_sat_max_total < sdf_max_total
            && sdf_sat_max_total < pyramid_max_total,
        "combined SDF/SAT aggregate MAE/max {sdf_sat_total:.3}/{sdf_sat_max_total} must beat SDF {sdf_total:.3}/{sdf_max_total} and pyramid {pyramid_total:.3}/{pyramid_max_total}"
    );
    assert!(
        packed_sdf_sat_total <= sdf_sat_total + 2.0
            && packed_sdf_sat_max_total <= sdf_sat_max_total + 40,
        "packed SDF/SAT lost too much quality: packed {packed_sdf_sat_total:.3}/{packed_sdf_sat_max_total}, R32F {sdf_sat_total:.3}/{sdf_sat_max_total}"
    );
    assert!(
        strip_total < 12.0 && strip_max_total < 145,
        "scanline-strip aggregate tiny quality regressed: {strip_total:.3}/{strip_max_total}"
    );
}

fn validate_styled_font_lod(gl: &Arc<glow::Context>) {
    for (name, sample) in [
        ("DejaVuSerif-Italic.ttf", 'S'),
        ("DancingScript[wght].ttf", 'g'),
        ("UnifrakturCook-Bold.ttf", 'W'),
    ] {
        let font = FontData::load(corpus_font(name), 0).unwrap();
        let glyph_id = font
            .face()
            .glyph_index(sample)
            .unwrap_or_else(|| panic!("{name} does not map {sample}"))
            .0;
        let layout = Layout {
            glyphs: vec![
                GlyphInstance {
                    glyph_id,
                    x: 40.0,
                    baseline_y: 180.0,
                    px: 128.0,
                },
                GlyphInstance {
                    glyph_id,
                    x: 220.0,
                    baseline_y: 390.0,
                    px: 256.0,
                },
            ],
            ..Layout::default()
        };
        let lod = LodRenderer::new(gl.clone(), &font, &layout).unwrap();
        assert_eq!(
            (
                lod.stats().small_analytic_instances,
                lod.stats().sdf_instances,
                lod.stats().large_analytic_instances,
            ),
            (0, 1, 1)
        );
        let pixels = render_and_read(gl, || {
            lod.render([WIDTH as f32, HEIGHT as f32]);
        });
        assert_visible_output(&format!("{name} scale-aware LOD"), &pixels);
    }
}

fn validate_rough_decorative_ttf(gl: &Arc<glow::Context>) {
    let font = FontData::load(corpus_font("RubikDirt-Regular.ttf"), 0).unwrap();
    let glyph_id = font.face().glyph_index('R').unwrap().0;
    let layout = Layout {
        glyphs: vec![GlyphInstance {
            glyph_id,
            x: 100.0,
            baseline_y: 350.0,
            px: 256.0,
        }],
        ..Layout::default()
    };
    let slug = SlugRenderer::new(gl.clone(), &font, &layout).unwrap();
    let slug_pixels = render_and_read(gl, || {
        slug.render([WIDTH as f32, HEIGHT as f32]);
    });
    let adaptive = AdaptiveRenderer::new(gl.clone(), &font, &layout).unwrap();
    let adaptive_pixels = render_and_read(gl, || {
        adaptive.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("rough decorative adaptive bands", &adaptive_pixels);
    let difference = alpha_mean_absolute_difference(&slug_pixels, &adaptive_pixels);
    assert!(
        difference < 1.0,
        "rough adaptive coverage differs from fixed Slug by {difference:.2} alpha levels"
    );
    let lod = LodRenderer::new(gl.clone(), &font, &layout).unwrap();
    assert_eq!(lod.stats().large_analytic_instances, 1);
    let lod_pixels = render_and_read(gl, || {
        lod.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert!(
        alpha_mean_absolute_difference(&adaptive_pixels, &lod_pixels) < 0.01,
        "rough 256 px LOD must select analytic coverage"
    );
    let pyramid = CoveragePyramidRenderer::new(gl.clone(), &font, &layout).unwrap();
    let pyramid_pixels = render_and_read(gl, || {
        pyramid.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("rough decorative coverage pyramid", &pyramid_pixels);
    let mesh = MeshRenderer::new(gl.clone(), &font, &layout).unwrap();
    let mesh_pixels = render_and_read(gl, || {
        mesh.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("rough decorative tessellated mesh", &mesh_pixels);
    let summed_area_table = SummedAreaTableRenderer::new(gl.clone(), &font, &layout).unwrap();
    let sat_pixels = render_and_read(gl, || {
        summed_area_table.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("rough decorative Summed Area Table", &sat_pixels);
    let sdf_sat = SdfSatRenderer::new(gl.clone(), &font, &layout).unwrap();
    let sdf_sat_pixels = render_and_read(gl, || {
        sdf_sat.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("rough decorative combined SDF/SAT", &sdf_sat_pixels);
}

fn validate_sdf_moderate_zoom(gl: &Arc<glow::Context>, font: &FontData) {
    let glyph_id = font.face().glyph_index('S').unwrap().0;
    let bounds = font
        .face()
        .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
        .unwrap();
    let glyph_px = 192.0;
    let glyph_x = 120.0;
    let baseline_y = 350.0;
    let layout = Layout {
        glyphs: vec![GlyphInstance {
            glyph_id,
            x: glyph_x,
            baseline_y,
            px: glyph_px,
        }],
        ..Layout::default()
    };
    let sdf = SdfRenderer::new(gl.clone(), font, &layout).unwrap();
    let sdf_pixels = render_and_read(gl, || {
        sdf.render([WIDTH as f32, HEIGHT as f32]);
    });
    let slug = SlugRenderer::new(gl.clone(), font, &layout).unwrap();
    let slug_pixels = render_and_read(gl, || {
        slug.render([WIDTH as f32, HEIGHT as f32]);
    });
    let scale = glyph_px / f32::from(font.summary().units_per_em);
    let rect = [
        glyph_x + f32::from(bounds.x_min) * scale - 3.0,
        baseline_y - f32::from(bounds.y_max) * scale - 3.0,
        glyph_x + f32::from(bounds.x_max) * scale + 3.0,
        baseline_y - f32::from(bounds.y_min) * scale + 3.0,
    ];
    let difference = alpha_mean_absolute_difference_in_rect(&sdf_pixels, &slug_pixels, rect);
    assert!(
        difference < 4.0,
        "192 px continuous-outline SDF differs from analytic coverage by {difference:.2} mean alpha levels"
    );
    let lod = LodRenderer::new(gl.clone(), font, &layout).unwrap();
    assert_eq!(lod.stats().sdf_instances, 1);
    let lod_pixels = render_and_read(gl, || {
        lod.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert!(
        alpha_mean_absolute_difference(&sdf_pixels, &lod_pixels) < 0.01,
        "192 px LOD must select SDF coverage"
    );
}

fn validate_msdf_quality(gl: &Arc<glow::Context>, font: &FontData) {
    let mut scalar_totals = [0.0_f32; 3];
    let mut msdf_totals = [0.0_f32; 3];
    for sample in ['A', 'M', 'S'] {
        let glyph_id = font.face().glyph_index(sample).unwrap().0;
        let bounds = font
            .face()
            .glyph_bounding_box(ttf_parser::GlyphId(glyph_id))
            .unwrap();
        for (size_index, glyph_px) in [8.0_f32, 192.0, 384.0].into_iter().enumerate() {
            let glyph = GlyphInstance {
                glyph_id,
                x: 80.25,
                baseline_y: 420.375,
                px: glyph_px,
            };
            let layout = Layout {
                glyphs: vec![glyph],
                ..Layout::default()
            };
            let reference = gpu_reference(gl, font, &layout);
            let scalar = SdfRenderer::new(gl.clone(), font, &layout).unwrap();
            let scalar_pixels = render_and_read(gl, || {
                scalar.render([WIDTH as f32, HEIGHT as f32]);
            });
            let multi = MsdfRenderer::new(gl.clone(), font, &layout).unwrap();
            let multi_pixels = render_and_read(gl, || {
                multi.render([WIDTH as f32, HEIGHT as f32]);
            });
            let scale = glyph_px / f32::from(font.summary().units_per_em);
            let rect = [
                glyph.x + f32::from(bounds.x_min) * scale - 3.0,
                glyph.baseline_y - f32::from(bounds.y_max) * scale - 3.0,
                glyph.x + f32::from(bounds.x_max) * scale + 3.0,
                glyph.baseline_y - f32::from(bounds.y_min) * scale + 3.0,
            ];
            let scalar_error = alpha_edge_mean_absolute_difference(&scalar_pixels, &reference);
            let multi_error = alpha_edge_mean_absolute_difference(&multi_pixels, &reference);
            let scalar_max = alpha_maximum_difference_in_rect(&scalar_pixels, &reference, rect);
            let multi_max = alpha_maximum_difference_in_rect(&multi_pixels, &reference, rect);
            scalar_totals[size_index] += scalar_error;
            msdf_totals[size_index] += multi_error;
            eprintln!(
                "MSDF {sample} {glyph_px}px scalar/multi edge MAE and max: {scalar_error:.3}/{multi_error:.3}, {scalar_max}/{multi_max}"
            );
            assert!(
                multi_error < 80.0,
                "MSDF reconstruction failed for {sample} at {glyph_px}px: {multi_error:.3}/{multi_max}"
            );
        }
    }
    eprintln!(
        "MSDF A/M/S aggregate scalar/multi edge MAE: 8px {:.3}/{:.3}, 192px {:.3}/{:.3}, 384px {:.3}/{:.3}",
        scalar_totals[0],
        msdf_totals[0],
        scalar_totals[1],
        msdf_totals[1],
        scalar_totals[2],
        msdf_totals[2]
    );
}

fn validate_msdf_complex_quality(gl: &Arc<glow::Context>) {
    for (font_name, sample) in [
        ("DancingScript[wght].ttf", 'g'),
        ("UnifrakturCook-Bold.ttf", 'W'),
        ("RubikDirt-Regular.ttf", 'R'),
        ("ipag.ttf", '語'),
    ] {
        let font = FontData::load(corpus_font(font_name), 0).unwrap();
        let glyph_id = font.face().glyph_index(sample).unwrap().0;
        for glyph_px in [8.0_f32, 192.0] {
            let layout = Layout {
                glyphs: vec![GlyphInstance {
                    glyph_id,
                    x: 80.25,
                    baseline_y: 360.375,
                    px: glyph_px,
                }],
                ..Layout::default()
            };
            let reference = gpu_reference(gl, &font, &layout);
            let scalar = SdfRenderer::new(gl.clone(), &font, &layout).unwrap();
            let scalar_pixels = render_and_read(gl, || {
                scalar.render([WIDTH as f32, HEIGHT as f32]);
            });
            let multi = MsdfRenderer::new(gl.clone(), &font, &layout).unwrap();
            let multi_pixels = render_and_read(gl, || {
                multi.render([WIDTH as f32, HEIGHT as f32]);
            });
            let scalar_mean = alpha_edge_mean_absolute_difference(&scalar_pixels, &reference);
            let multi_mean = alpha_edge_mean_absolute_difference(&multi_pixels, &reference);
            let scalar_max = alpha_maximum_difference(&scalar_pixels, &reference);
            let multi_max = alpha_maximum_difference(&multi_pixels, &reference);
            eprintln!(
                "MSDF {font_name} {sample} {glyph_px}px scalar/multi edge MAE and max: {scalar_mean:.3}/{multi_mean:.3}, {scalar_max}/{multi_max}"
            );
            assert!(
                multi_mean < 112.0,
                "MSDF complex-font reconstruction failed for {font_name} at {glyph_px}px"
            );
        }
    }
}

fn validate_complex_cjk_ttf(gl: &Arc<glow::Context>) {
    let path = corpus_font("ipag.ttf");
    if !path.is_file() {
        eprintln!("skipping complex CJK TTF validation: {path:?} not installed");
        return;
    }
    let font = FontData::load(&path, 0).unwrap();
    let glyph_id = font.face().glyph_index('語').unwrap().0;
    let layout = Layout {
        glyphs: vec![GlyphInstance {
            glyph_id,
            x: 80.0,
            baseline_y: 300.0,
            px: 256.0,
        }],
        ..Layout::default()
    };
    let bitmap = BitmapRenderer::new(gl.clone(), &font, &layout).unwrap();
    let bitmap_pixels = render_and_read(gl, || {
        bitmap.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("complex CJK bitmap", &bitmap_pixels);
    let sdf = SdfRenderer::new(gl.clone(), &font, &layout).unwrap();
    let sdf_pixels = render_and_read(gl, || {
        sdf.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("complex CJK SDF", &sdf_pixels);
    let msdf = MsdfRenderer::new(gl.clone(), &font, &layout).unwrap();
    let msdf_pixels = render_and_read(gl, || {
        msdf.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("complex CJK MSDF", &msdf_pixels);
    let pyramid = CoveragePyramidRenderer::new(gl.clone(), &font, &layout).unwrap();
    let pyramid_pixels = render_and_read(gl, || {
        pyramid.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("complex CJK coverage pyramid", &pyramid_pixels);
    let mesh = MeshRenderer::new(gl.clone(), &font, &layout).unwrap();
    let mesh_pixels = render_and_read(gl, || {
        mesh.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("complex CJK tessellated mesh", &mesh_pixels);
    let summed_area_table = SummedAreaTableRenderer::new(gl.clone(), &font, &layout).unwrap();
    let sat_pixels = render_and_read(gl, || {
        summed_area_table.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("complex CJK Summed Area Table", &sat_pixels);
    let sdf_sat = SdfSatRenderer::new(gl.clone(), &font, &layout).unwrap();
    let sdf_sat_pixels = render_and_read(gl, || {
        sdf_sat.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("complex CJK combined SDF/SAT", &sdf_sat_pixels);
    let slug = SlugRenderer::new(gl.clone(), &font, &layout).unwrap();
    let slug_pixels = render_and_read(gl, || {
        slug.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("complex CJK Slug bands", &slug_pixels);
    let hybrid = HybridRenderer::new(gl.clone(), &font, &layout).unwrap();
    let hybrid_pixels = render_and_read(gl, || {
        hybrid.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("complex CJK cell-seeded", &hybrid_pixels);
    let difference = alpha_mean_absolute_difference(&slug_pixels, &hybrid_pixels);
    assert!(
        difference < 3.0,
        "complex CJK analytic coverage differs by {difference:.2} alpha levels"
    );
    let adaptive = AdaptiveRenderer::new(gl.clone(), &font, &layout).unwrap();
    let adaptive_pixels = render_and_read(gl, || {
        adaptive.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("complex CJK adaptive bands", &adaptive_pixels);
    let difference = alpha_mean_absolute_difference(&slug_pixels, &adaptive_pixels);
    assert!(
        difference < 1.0,
        "complex CJK adaptive coverage differs by {difference:.2} alpha levels"
    );
    let gradient = GradientSdfRenderer::new(gl.clone(), &font, &layout).unwrap();
    let gradient_pixels = render_and_read(gl, || {
        gradient.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("complex CJK gradient SDF", &gradient_pixels);
    let curvature = CurvatureSdfRenderer::new(gl.clone(), &font, &layout).unwrap();
    let curvature_pixels = render_and_read(gl, || {
        curvature.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert_visible_output("complex CJK curvature SDF", &curvature_pixels);
    let lod = LodRenderer::new(gl.clone(), &font, &layout).unwrap();
    assert_eq!(lod.stats().large_analytic_instances, 1);
    let lod_pixels = render_and_read(gl, || {
        lod.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert!(
        alpha_mean_absolute_difference(&adaptive_pixels, &lod_pixels) < 0.01,
        "256 px complex CJK LOD must select analytic coverage"
    );
}

fn assert_extreme_scale_agreement(
    gl: &Arc<glow::Context>,
    font: &FontData,
    glyph_id: u16,
    bounds: ttf_parser::Rect,
    glyph_px: f32,
) {
    let scale = glyph_px / f32::from(font.summary().units_per_em);
    let boundary_x = WIDTH as f32 * 0.5;
    let boundary_y = HEIGHT as f32 * 0.5;
    let glyph_x = boundary_x - f32::from(bounds.x_max) * scale;
    let baseline_y = boundary_y + f32::from(bounds.y_min + bounds.y_max) * 0.5 * scale;
    let layout = Layout {
        glyphs: vec![GlyphInstance {
            glyph_id,
            x: glyph_x,
            baseline_y,
            px: glyph_px,
        }],
        ..Layout::default()
    };
    let slug = SlugRenderer::new(gl.clone(), font, &layout).unwrap();
    let slug_pixels = render_and_read(gl, || {
        slug.render([WIDTH as f32, HEIGHT as f32]);
    });
    let hybrid = HybridRenderer::new(gl.clone(), font, &layout).unwrap();
    let hybrid_pixels = render_and_read(gl, || {
        hybrid.render([WIDTH as f32, HEIGHT as f32]);
    });
    assert!(
        hybrid_pixels
            .chunks_exact(4)
            .any(|pixel| pixel[3] > 8 && pixel[3] < 247),
        "{glyph_px}px analytic glyph has no antialiased boundary"
    );
    let difference = alpha_mean_absolute_difference(&slug_pixels, &hybrid_pixels);
    assert!(
        difference < 1.0,
        "{glyph_px}px cell acceleration differs by {difference:.2} mean alpha levels"
    );
    let adaptive = AdaptiveRenderer::new(gl.clone(), font, &layout).unwrap();
    let adaptive_pixels = render_and_read(gl, || {
        adaptive.render([WIDTH as f32, HEIGHT as f32]);
    });
    let difference = alpha_mean_absolute_difference(&slug_pixels, &adaptive_pixels);
    assert!(
        difference < 1.0,
        "{glyph_px}px adaptive bands differ by {difference:.2} mean alpha levels"
    );
    let lod = LodRenderer::new(gl.clone(), font, &layout).unwrap();
    let lod_pixels = render_and_read(gl, || {
        lod.render([WIDTH as f32, HEIGHT as f32]);
    });
    let (expected, stats) = if glyph_px <= lod_renderer::SDF_MIN_PX {
        (adaptive_pixels, (1, 0, 0))
    } else if glyph_px <= lod_renderer::ANALYTIC_THRESHOLD_PX {
        let sdf = SdfRenderer::new(gl.clone(), font, &layout).unwrap();
        let pixels = render_and_read(gl, || {
            sdf.render([WIDTH as f32, HEIGHT as f32]);
        });
        (pixels, (0, 1, 0))
    } else {
        (adaptive_pixels, (0, 0, 1))
    };
    assert_eq!(
        (
            lod.stats().small_analytic_instances,
            lod.stats().sdf_instances,
            lod.stats().large_analytic_instances,
        ),
        stats
    );
    assert!(
        alpha_mean_absolute_difference(&expected, &lod_pixels) < 0.01,
        "{glyph_px}px LOD output does not match its selected renderer"
    );
}

fn validate_common_scene_contract(
    gl: &Arc<glow::Context>,
    font: &FontData,
    layout: &Layout,
    mut renderer: Box<dyn Renderer>,
) {
    let units = f32::from(font.summary().units_per_em);
    let extent = layout.width.max(layout.height).max(1.0);
    let world_per_pixel = 2.7 / extent;
    let scene = GlyphScene {
        glyphs: layout
            .glyphs
            .iter()
            .rev()
            .take(12)
            .enumerate()
            .map(|(index, glyph)| {
                let x = (glyph.x - layout.width * 0.5) * world_per_pixel;
                let y = (layout.height * 0.5 - glyph.baseline_y) * world_per_pixel;
                SceneGlyph {
                    glyph_id: glyph.glyph_id,
                    model: matrix_multiply(
                        matrix_translation(x, y, 0.0),
                        matrix_multiply(
                            matrix_rotation_y(-0.38 + index as f32 * 0.025),
                            matrix_scale(glyph.px / units * world_per_pixel),
                        ),
                    ),
                    color: if index % 2 == 0 {
                        [1.0, 0.18, 0.08, 0.92]
                    } else {
                        [0.08, 0.32, 1.0, 0.82]
                    },
                    order: index as u32,
                }
            })
            .collect(),
    };
    let near = 0.1;
    let far = 20.0;
    let f = 1.0 / (50.0_f32.to_radians() * 0.5).tan();
    let frame = RenderFrame {
        camera: Camera {
            view: matrix_translation(0.0, 0.0, -4.0),
            projection: [
                f,
                0.0,
                0.0,
                0.0,
                0.0,
                f,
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
        },
        viewport_px: [WIDTH as u32, HEIGHT as u32],
    };
    renderer.update_scene(&scene);
    unsafe {
        gl.disable(glow::MULTISAMPLE);
        gl.enable(glow::DEPTH_TEST);
        gl.depth_func(glow::LEQUAL);
        gl.enable(glow::BLEND);
        gl.blend_equation(glow::FUNC_ADD);
        gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
        gl.active_texture(glow::TEXTURE0);
        gl.depth_mask(true);
        gl.clear_depth_f32(1.0);
        gl.clear(glow::DEPTH_BUFFER_BIT);
        gl.depth_mask(false);
    }
    let name = renderer.info().name;
    let pixels = render_and_read(gl, || {
        let metrics = renderer.render(frame);
        eprintln!("{name} perspective metrics: {metrics:?}");
    });
    let covered = covered_pixel_count(&pixels);
    eprintln!("{name} perspective scene: {covered} covered pixels");
    assert!(covered > 30, "{name} failed the perspective scene contract");
    assert!(
        pixels.chunks_exact(4).any(|pixel| {
            pixel[3] > 8 && (i16::from(pixel[0]) - i16::from(pixel[2])).unsigned_abs() > 12
        }),
        "{name} ignored per-glyph colour"
    );
}

fn matrix_identity() -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn matrix_multiply(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    let mut result = [0.0; 16];
    for column in 0..4 {
        for row in 0..4 {
            for k in 0..4 {
                result[column * 4 + row] += a[k * 4 + row] * b[column * 4 + k];
            }
        }
    }
    result
}

fn matrix_translation(x: f32, y: f32, z: f32) -> [f32; 16] {
    let mut result = matrix_identity();
    result[12] = x;
    result[13] = y;
    result[14] = z;
    result
}

fn matrix_scale(value: f32) -> [f32; 16] {
    let mut result = matrix_identity();
    result[0] = value;
    result[5] = value;
    result[10] = value;
    result
}

fn matrix_rotation_y(radians: f32) -> [f32; 16] {
    let (sin, cos) = radians.sin_cos();
    [
        cos, 0.0, -sin, 0.0, 0.0, 1.0, 0.0, 0.0, sin, 0.0, cos, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn create_offscreen_context() -> (
    Arc<glow::Context>,
    glutin::context::PossiblyCurrentContext,
    glutin::surface::Surface<PbufferSurface>,
) {
    let mut event_loop_builder = EventLoop::builder();
    #[cfg(target_os = "linux")]
    event_loop_builder.with_any_thread(true);
    let event_loop = event_loop_builder.build().unwrap();
    let template = ConfigTemplateBuilder::new().with_alpha_size(8);
    let (_window, config) = DisplayBuilder::new()
        .build(&event_loop, template, |configs| {
            configs
                .min_by_key(|config| config.num_samples())
                .expect("at least one GL configuration")
        })
        .unwrap();
    let display = config.display();
    let context_attributes = ContextAttributesBuilder::new()
        .with_context_api(ContextApi::OpenGl(Some(Version::new(3, 3))))
        .build(None);
    let context = unsafe { display.create_context(&config, &context_attributes) }.unwrap();
    let surface_attributes = SurfaceAttributesBuilder::<PbufferSurface>::new().build(
        NonZeroU32::new(WIDTH as u32).unwrap(),
        NonZeroU32::new(HEIGHT as u32).unwrap(),
    );
    let surface = unsafe { display.create_pbuffer_surface(&config, &surface_attributes) }.unwrap();
    let current_context = context.make_current(&surface).unwrap();
    let gl = Arc::new(unsafe {
        glow::Context::from_loader_function(|name| {
            display.get_proc_address(&CString::new(name).unwrap())
        })
    });
    (gl, current_context, surface)
}

fn render_and_read(gl: &glow::Context, render: impl FnOnce()) -> Vec<u8> {
    unsafe {
        gl.clear(glow::COLOR_BUFFER_BIT);
    }
    render();
    let mut pixels = vec![0; WIDTH * HEIGHT * 4];
    unsafe {
        gl.finish();
        gl.read_pixels(
            0,
            0,
            WIDTH as i32,
            HEIGHT as i32,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            PixelPackData::Slice(Some(&mut pixels)),
        );
    }
    pixels
}

fn gpu_reference(gl: &Arc<glow::Context>, font: &FontData, layout: &Layout) -> Vec<u8> {
    gpu_reference_with_grid(gl, font, layout, reference_renderer::SAMPLE_GRID)
}

fn gpu_reference_with_grid(
    gl: &Arc<glow::Context>,
    font: &FontData,
    layout: &Layout,
    sample_grid: usize,
) -> Vec<u8> {
    let renderer =
        ReferenceRenderer::new_with_sample_grid(gl.clone(), font, layout, sample_grid).unwrap();
    render_and_read(gl, || {
        renderer.render([WIDTH as f32, HEIGHT as f32]);
    })
}

fn cpu_outline_sampled_glyph(
    font: &FontData,
    glyph: &GlyphInstance,
    sample_grid: usize,
) -> Vec<u8> {
    let outlines = OutlineStore::build(font, [glyph.glyph_id]);
    let outline = outlines.glyphs[&glyph.glyph_id];
    let segments =
        &outlines.segments[outline.segment_start..outline.segment_start + outline.segment_count];
    let units = f32::from(font.summary().units_per_em);
    let scale = glyph.px / units;
    let bounds = outline.bounds;
    let min_x = (glyph.x + bounds[0] * scale - 1.0).floor().max(0.0) as usize;
    let max_x = (glyph.x + (bounds[0] + bounds[2]) * scale + 1.0)
        .ceil()
        .min(WIDTH as f32) as usize;
    let min_y = (glyph.baseline_y - (bounds[1] + bounds[3]) * scale - 1.0)
        .floor()
        .max(0.0) as usize;
    let max_y = (glyph.baseline_y - bounds[1] * scale + 1.0)
        .ceil()
        .min(HEIGHT as f32) as usize;
    let sample_count = sample_grid * sample_grid;
    let mut pixels = vec![0_u8; WIDTH * HEIGHT * 4];
    for screen_y in min_y..max_y {
        for screen_x in min_x..max_x {
            let mut covered = 0_usize;
            for sample_y in 0..sample_grid {
                for sample_x in 0..sample_grid {
                    let x = screen_x as f32 + (sample_x as f32 + 0.5) / sample_grid as f32;
                    let y = screen_y as f32 + (sample_y as f32 + 0.5) / sample_grid as f32;
                    let font_point = [(x - glyph.x) / scale, (glyph.baseline_y - y) / scale];
                    covered += usize::from(cpu_inside_outline(font_point, segments));
                }
            }
            let alpha = (covered as f32 / sample_count as f32 * 255.0).round() as u8;
            let output_y = HEIGHT - 1 - screen_y;
            pixels[(output_y * WIDTH + screen_x) * 4 + 3] = alpha;
        }
    }
    pixels
}

fn cpu_outline_sampled_scene_glyph(
    font: &FontData,
    glyph: &SceneGlyph,
    sample_grid: usize,
) -> Vec<u8> {
    let outlines = OutlineStore::build(font, [glyph.glyph_id]);
    let outline = outlines.glyphs[&glyph.glyph_id];
    let segments =
        &outlines.segments[outline.segment_start..outline.segment_start + outline.segment_count];
    let a = glyph.model[0];
    let b = glyph.model[1];
    let c = glyph.model[4];
    let d = glyph.model[5];
    let tx = glyph.model[12];
    let ty = glyph.model[13];
    let determinant = a * d - b * c;
    let bounds = outline.bounds;
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for point in [
        [bounds[0], bounds[1]],
        [bounds[0] + bounds[2], bounds[1]],
        [bounds[0] + bounds[2], bounds[1] + bounds[3]],
        [bounds[0], bounds[1] + bounds[3]],
    ] {
        let x = a * point[0] + c * point[1] + tx;
        let y = b * point[0] + d * point[1] + ty;
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let first_x = (min_x - 2.0).floor().max(0.0) as usize;
    let first_y = (min_y - 2.0).floor().max(0.0) as usize;
    let last_x = (max_x + 2.0).ceil().min(WIDTH as f32) as usize;
    let last_y = (max_y + 2.0).ceil().min(HEIGHT as f32) as usize;
    let mut pixels = vec![0_u8; WIDTH * HEIGHT * 4];
    for screen_y in first_y..last_y {
        for screen_x in first_x..last_x {
            let mut covered = 0_usize;
            for sample_y in 0..sample_grid {
                for sample_x in 0..sample_grid {
                    let x = screen_x as f32 + (sample_x as f32 + 0.5) / sample_grid as f32 - tx;
                    let y = screen_y as f32 + (sample_y as f32 + 0.5) / sample_grid as f32 - ty;
                    let point = [
                        (d * x - c * y) / determinant,
                        (-b * x + a * y) / determinant,
                    ];
                    covered += usize::from(cpu_inside_outline(point, segments));
                }
            }
            let alpha = (covered as f32 / (sample_grid * sample_grid) as f32 * 255.0).round() as u8;
            pixels[((HEIGHT - 1 - screen_y) * WIDTH + screen_x) * 4 + 3] = alpha;
        }
    }
    pixels
}

fn cpu_inside_outline(point: [f32; 2], segments: &[Segment]) -> bool {
    segments
        .iter()
        .copied()
        .map(|segment| cpu_segment_winding(point, segment))
        .sum::<i32>()
        != 0
}

fn cpu_segment_winding(point: [f32; 2], segment: Segment) -> i32 {
    let a = segment.p0();
    let b = segment.control();
    let c = segment.p2();
    let low_y = a[1].min(b[1]).min(c[1]);
    let high_y = a[1].max(b[1]).max(c[1]);
    if point[1] < low_y || point[1] > high_y {
        return 0;
    }
    if !segment.is_quadratic() {
        if (a[1] > point[1]) != (c[1] > point[1]) {
            let x = a[0] + (c[0] - a[0]) * (point[1] - a[1]) / (c[1] - a[1]);
            if x > point[0] {
                return if c[1] > a[1] { 1 } else { -1 };
            }
        }
        return 0;
    }
    let qa = a[1] - 2.0 * b[1] + c[1];
    let qb = 2.0 * (b[1] - a[1]);
    let qc = a[1] - point[1];
    let mut winding = 0;
    let mut visit_root = |t: f32| {
        let dy = 2.0 * qa * t + qb;
        if cpu_uses_root(t, dy) {
            let u = 1.0 - t;
            let x = u * u * a[0] + 2.0 * u * t * b[0] + t * t * c[0];
            if x > point[0] && dy.abs() > 1.0e-7 {
                winding += if dy > 0.0 { 1 } else { -1 };
            }
        }
    };
    if qa.abs() < 1.0e-8 {
        if qb.abs() > 1.0e-8 {
            visit_root(-qc / qb);
        }
    } else {
        let discriminant = qb * qb - 4.0 * qa * qc;
        if discriminant >= 0.0 {
            let root = discriminant.sqrt();
            visit_root((-qb - root) / (2.0 * qa));
            visit_root((-qb + root) / (2.0 * qa));
        }
    }
    winding
}

fn cpu_uses_root(t: f32, dy: f32) -> bool {
    const EPSILON: f32 = 1.0e-6;
    if t > EPSILON && t < 1.0 - EPSILON {
        true
    } else if t.abs() <= EPSILON {
        dy > 0.0
    } else if (t - 1.0).abs() <= EPSILON {
        dy < 0.0
    } else {
        false
    }
}

fn cpu_supersampled_glyph(font: &FontData, glyph: &GlyphInstance, supersample: u32) -> Vec<u8> {
    assert!(supersample >= 2);
    let cpu_font = CpuFont::from_bytes(font.bytes(), FontSettings::default()).unwrap();
    let factor = supersample as f32;
    let (metrics, bitmap) = cpu_font.rasterize_indexed(glyph.glyph_id, glyph.px * factor);
    let origin_x = glyph.x + metrics.xmin as f32 / factor;
    let origin_y = glyph.baseline_y - (metrics.ymin + metrics.height as i32) as f32 / factor;
    let mut accumulated = vec![0.0_f32; WIDTH * HEIGHT];
    for source_y in 0..metrics.height {
        let y0 = origin_y + source_y as f32 / factor;
        let y1 = origin_y + (source_y + 1) as f32 / factor;
        let first_y = y0.floor() as i32;
        let last_y = (y1.ceil() as i32 - 1).max(first_y);
        for source_x in 0..metrics.width {
            let alpha = f32::from(bitmap[source_y * metrics.width + source_x]) / 255.0;
            if alpha == 0.0 {
                continue;
            }
            let x0 = origin_x + source_x as f32 / factor;
            let x1 = origin_x + (source_x + 1) as f32 / factor;
            let first_x = x0.floor() as i32;
            let last_x = (x1.ceil() as i32 - 1).max(first_x);
            for screen_y in first_y..=last_y {
                if !(0..HEIGHT as i32).contains(&screen_y) {
                    continue;
                }
                let overlap_y = (y1.min(screen_y as f32 + 1.0) - y0.max(screen_y as f32)).max(0.0);
                for screen_x in first_x..=last_x {
                    if !(0..WIDTH as i32).contains(&screen_x) {
                        continue;
                    }
                    let overlap_x =
                        (x1.min(screen_x as f32 + 1.0) - x0.max(screen_x as f32)).max(0.0);
                    let output_y = HEIGHT - 1 - screen_y as usize;
                    accumulated[output_y * WIDTH + screen_x as usize] +=
                        alpha * overlap_x * overlap_y;
                }
            }
        }
    }
    let mut pixels = vec![0_u8; WIDTH * HEIGHT * 4];
    for (destination, alpha) in pixels.chunks_exact_mut(4).zip(accumulated) {
        destination[3] = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    pixels
}

fn assert_visible_output(name: &str, pixels: &[u8]) {
    let covered = covered_pixel_count(pixels);
    eprintln!(
        "{name}: {covered} covered, max alpha {}",
        pixels
            .chunks_exact(4)
            .map(|pixel| pixel[3])
            .max()
            .unwrap_or(0)
    );
    assert!(covered > 1_000, "{name} output is empty or badly truncated");
    assert!(
        pixels.chunks_exact(4).any(|pixel| pixel[3] > 240),
        "{name} output has no opaque interiors"
    );
    assert!(
        pixels
            .chunks_exact(4)
            .any(|pixel| pixel[3] > 8 && pixel[3] < 247),
        "{name} output has no antialiased edge pixels"
    );
}

fn covered_pixel_count(pixels: &[u8]) -> usize {
    pixels.chunks_exact(4).filter(|pixel| pixel[3] > 8).count()
}

fn assert_gpu_timer(gl: &glow::Context, render: impl Fn() -> text_render_core::FrameMetrics) {
    for _ in 0..8 {
        unsafe { gl.finish() };
        if let Some(elapsed) = render().gpu_elapsed {
            assert!(!elapsed.is_zero(), "GPU timer returned zero elapsed time");
            return;
        }
    }
    panic!("GPU timer query did not become available");
}

fn alpha_at_screen_point(pixels: &[u8], x: f32, y: f32) -> u8 {
    let x = (x.round() as usize).min(WIDTH - 1);
    let y = (y.round() as usize).min(HEIGHT - 1);
    pixels[((HEIGHT - 1 - y) * WIDTH + x) * 4 + 3]
}

fn alpha_mean_absolute_difference(left: &[u8], right: &[u8]) -> f32 {
    left.chunks_exact(4)
        .zip(right.chunks_exact(4))
        .map(|(left, right)| (f32::from(left[3]) - f32::from(right[3])).abs())
        .sum::<f32>()
        / (left.len() / 4) as f32
}

fn alpha_edge_mean_absolute_difference(left: &[u8], right: &[u8]) -> f32 {
    let mut difference = 0_u64;
    let mut count = 0_u64;
    for (left, right) in left.chunks_exact(4).zip(right.chunks_exact(4)) {
        let left = left[3];
        let right = right[3];
        if left != right || (0 < left && left < 255) || (0 < right && right < 255) {
            difference += u64::from(left.abs_diff(right));
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        difference as f32 / count as f32
    }
}

fn alpha_mean_absolute_difference_in_rect(left: &[u8], right: &[u8], rect: [f32; 4]) -> f32 {
    let min_x = rect[0].floor().max(0.0) as usize;
    let min_y = rect[1].floor().max(0.0) as usize;
    let max_x = rect[2].ceil().min(WIDTH as f32) as usize;
    let max_y = rect[3].ceil().min(HEIGHT as f32) as usize;
    let mut difference = 0.0;
    let mut count = 0;
    for y in min_y..max_y {
        for x in min_x..max_x {
            difference += (f32::from(alpha_at_screen_point(left, x as f32, y as f32))
                - f32::from(alpha_at_screen_point(right, x as f32, y as f32)))
            .abs();
            count += 1;
        }
    }
    difference / count as f32
}

fn alpha_maximum_difference_in_rect(left: &[u8], right: &[u8], rect: [f32; 4]) -> u8 {
    let min_x = rect[0].floor().max(0.0) as usize;
    let min_y = rect[1].floor().max(0.0) as usize;
    let max_x = rect[2].ceil().min(WIDTH as f32) as usize;
    let max_y = rect[3].ceil().min(HEIGHT as f32) as usize;
    let mut maximum = 0;
    for y in min_y..max_y {
        for x in min_x..max_x {
            maximum = maximum.max(
                alpha_at_screen_point(left, x as f32, y as f32)
                    .abs_diff(alpha_at_screen_point(right, x as f32, y as f32)),
            );
        }
    }
    maximum
}

fn alpha_maximum_difference(left: &[u8], right: &[u8]) -> u8 {
    left.chunks_exact(4)
        .zip(right.chunks_exact(4))
        .map(|(a, b)| a[3].abs_diff(b[3]))
        .max()
        .unwrap_or(0)
}

fn corpus_font(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../test-fonts")
        .join(name)
}

fn find_test_font() -> Option<PathBuf> {
    let corpus = corpus_font("DejaVuSans.ttf");
    if corpus.is_file() {
        return Some(corpus);
    }
    [
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
    ]
    .into_iter()
    .map(Path::new)
    .find(|path| path.is_file())
    .map(Path::to_owned)
}
