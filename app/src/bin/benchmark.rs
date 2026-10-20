use std::{
    ffi::CString,
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use adaptive_renderer::AdaptiveRenderer;
use affine_coverage_renderer::AffineCoverageRenderer;
use analytic_haar_renderer::AnalyticHaarRenderer;
use anyhow::{Context as _, Result, bail};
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
    FontData, FrameMetrics, LayoutEngine, LayoutOptions, TextRun, Workload, WorkloadKind,
};
use triangle_area_renderer::TriangleAreaRenderer;
use unit_normal_sdf_renderer::UnitNormalSdfRenderer;
use winit::event_loop::EventLoop;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;

const WIDTH: usize = 1440;
const HEIGHT: usize = 900;
const WARMUP_FRAMES: usize = 8;
const SAMPLES: usize = 40;

fn main() -> Result<()> {
    let (font_path, workload_kind, focused) = benchmark_args()?;
    let font = FontData::load(&font_path, 0)?;
    let workload = match workload_kind {
        BenchmarkWorkload::Normal => Workload::lorem(40, 16.0),
        BenchmarkWorkload::SizeLadder => Workload::size_ladder(),
        BenchmarkWorkload::Tiny => {
            let mut workload = Workload::lorem(40, 8.0);
            workload.name = "Tiny 8 px Lorem ipsum";
            workload
        }
        BenchmarkWorkload::Glyph(character) => Workload {
            name: "Representative 8 px glyph",
            kind: WorkloadKind::LoremIpsum,
            runs: vec![TextRun {
                text: character.to_string(),
                px: 8.0,
            }],
        },
        BenchmarkWorkload::Cjk => Workload {
            name: "Japanese 8 px text",
            kind: WorkloadKind::LoremIpsum,
            runs: vec![TextRun {
                text: "日本語の文字を小さく正確に表示する。東京大阪京都、春夏秋冬、山川森林。 "
                    .repeat(160),
                px: 8.0,
            }],
        },
    };
    if workload_kind == BenchmarkWorkload::Cjk {
        for character in workload.runs[0].text.chars().filter(|c| !c.is_whitespace()) {
            if font.face().glyph_index(character).is_none() {
                bail!("CJK workload requires a font containing {character:?}");
            }
        }
    }
    let layout = LayoutEngine.layout(
        &font,
        &workload,
        LayoutOptions {
            max_width: 1200.0,
            ..LayoutOptions::default()
        },
    );
    let (gl, _context, _surface) = create_context()?;
    unsafe {
        gl.viewport(0, 0, WIDTH as i32, HEIGHT as i32);
        gl.clear_color(0.0, 0.0, 0.0, 0.0);
        gl.disable(glow::MULTISAMPLE);
        gl.enable(glow::BLEND);
        gl.blend_equation(glow::FUNC_ADD);
        gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
    }
    let gl_description = unsafe {
        format!(
            "{} · {}",
            gl.get_parameter_string(glow::RENDERER),
            gl.get_parameter_string(glow::VERSION)
        )
    };

    if let Some(focused) = focused {
        return benchmark_focused(&gl, &font, &layout, &font_path, &gl_description, &focused);
    }

    let started = Instant::now();
    let bitmap = BitmapRenderer::new(gl.clone(), &font, &layout)?;
    let bitmap_build = started.elapsed();
    let started = Instant::now();
    let scale_cache = ScaleCacheRenderer::new(gl.clone(), &font, &layout)?;
    let scale_cache_build = started.elapsed();
    let started = Instant::now();
    let pyramid = CoveragePyramidRenderer::new(gl.clone(), &font, &layout)?;
    let pyramid_build = started.elapsed();
    let started = Instant::now();
    let ewa = EwaCoverageRenderer::new(gl.clone(), &font, &layout)?;
    let ewa_build = started.elapsed();
    let started = Instant::now();
    let affine = AffineCoverageRenderer::new(gl.clone(), &font, &layout)?;
    let affine_build = started.elapsed();
    let started = Instant::now();
    let analytic_haar = AnalyticHaarRenderer::new(gl.clone(), &font, &layout)?;
    let analytic_haar_build = started.elapsed();
    let started = Instant::now();
    let spline_area_tree = SplineAreaTreeRenderer::new(gl.clone(), &font, &layout)?;
    let spline_area_tree_build = started.elapsed();
    let started = Instant::now();
    let area_quadtree = IntegratedAreaTreeRenderer::new(gl.clone(), &font, &layout)?;
    let area_quadtree_build = started.elapsed();
    let started = Instant::now();
    let curve_residual = CurveResidualTreeRenderer::new(gl.clone(), &font, &layout)?;
    let curve_residual_build = started.elapsed();
    let started = Instant::now();
    let moment_area_tree = MomentAreaTreeRenderer::new(gl.clone(), &font, &layout)?;
    let moment_area_tree_build = started.elapsed();
    let started = Instant::now();
    let moment_grid = MomentGridRenderer::new(gl.clone(), &font, &layout)?;
    let moment_grid_build = started.elapsed();
    let started = Instant::now();
    let moment_edge_grid = MomentEdgeGridRenderer::new(gl.clone(), &font, &layout)?;
    let moment_edge_grid_build = started.elapsed();
    let started = Instant::now();
    let second_moment_grid = SecondMomentGridRenderer::new(gl.clone(), &font, &layout)?;
    let second_moment_grid_build = started.elapsed();
    let started = Instant::now();
    let full_moment_grid = FullMomentGridRenderer::new(gl.clone(), &font, &layout)?;
    let full_moment_grid_build = started.elapsed();
    let started = Instant::now();
    let packed_moment_grid = PackedMomentGridRenderer::new(gl.clone(), &font, &layout)?;
    let packed_moment_grid_build = started.elapsed();
    let started = Instant::now();
    let cubic_moment_grid = CubicMomentGridRenderer::new(gl.clone(), &font, &layout)?;
    let cubic_moment_grid_build = started.elapsed();
    let started = Instant::now();
    let spectral_glyph = SpectralGlyphRenderer::new(gl.clone(), &font, &layout)?;
    let spectral_glyph_build = started.elapsed();
    let started = Instant::now();
    let legendre_glyph = LegendreGlyphRenderer::new(gl.clone(), &font, &layout)?;
    let legendre_glyph_build = started.elapsed();
    let started = Instant::now();
    let low_rank_integral = LowRankIntegralRenderer::new(gl.clone(), &font, &layout)?;
    let low_rank_integral_build = started.elapsed();
    let started = Instant::now();
    let half_low_rank_integral = HalfLowRankIntegralRenderer::new(gl.clone(), &font, &layout)?;
    let half_low_rank_integral_build = started.elapsed();
    let started = Instant::now();
    let summed_area_table = SummedAreaTableRenderer::new(gl.clone(), &font, &layout)?;
    let sat_build = started.elapsed();
    let started = Instant::now();
    let mesh = MeshRenderer::new(gl.clone(), &font, &layout)?;
    let mesh_build = started.elapsed();
    let started = Instant::now();
    let triangle_area = TriangleAreaRenderer::new(gl.clone(), &font, &layout)?;
    let triangle_area_build = started.elapsed();
    let started = Instant::now();
    let implicit = ImplicitQuadraticRenderer::new(gl.clone(), &font, &layout)?;
    let implicit_build = started.elapsed();
    let started = Instant::now();
    let implicit_quadrature = QuadratureImplicitRenderer::new(gl.clone(), &font, &layout)?;
    let implicit_quadrature_build = started.elapsed();
    let started = Instant::now();
    let direct = DirectOutlineRenderer::new(gl.clone(), &font, &layout)?;
    let direct_build = started.elapsed();
    let started = Instant::now();
    let edge_flux = EdgeFluxRenderer::new(gl.clone(), &font, &layout)?;
    let edge_flux_build = started.elapsed();
    let started = Instant::now();
    let half_edge_flux = HalfEdgeFluxRenderer::new(gl.clone(), &font, &layout)?;
    let half_edge_flux_build = started.elapsed();
    let started = Instant::now();
    let packed_edge_flux = PackedEdgeFluxRenderer::new(gl.clone(), &font, &layout)?;
    let packed_edge_flux_build = started.elapsed();
    let started = Instant::now();
    let flux_bvh = FluxBvhRenderer::new(gl.clone(), &font, &layout)?;
    let flux_bvh_build = started.elapsed();
    let started = Instant::now();
    let compact_flux_bvh = CompactFluxBvhRenderer::new(gl.clone(), &font, &layout)?;
    let compact_flux_bvh_build = started.elapsed();
    let started = Instant::now();
    let polygon_flux = PolygonFluxRenderer::new(gl.clone(), &font, &layout)?;
    let polygon_flux_build = started.elapsed();
    let started = Instant::now();
    let reference = ReferenceRenderer::new(gl.clone(), &font, &layout)?;
    let reference_build = started.elapsed();
    let started = Instant::now();
    let outline_bvh = BvhOutlineRenderer::new(gl.clone(), &font, &layout)?;
    let outline_bvh_build = started.elapsed();
    let started = Instant::now();
    let scanline_strips = ScanlineStripRenderer::new(gl.clone(), &font, &layout)?;
    let scanline_strips_build = started.elapsed();
    let started = Instant::now();
    let exact_strips = ExactAreaStripRenderer::new(gl.clone(), &font, &layout)?;
    let exact_strips_build = started.elapsed();
    let started = Instant::now();
    let interval_strips = IntervalStripRenderer::new(gl.clone(), &font, &layout)?;
    let interval_strips_build = started.elapsed();
    let started = Instant::now();
    let strip_cells = StripCellRenderer::new(gl.clone(), &font, &layout)?;
    let strip_cells_build = started.elapsed();
    let started = Instant::now();
    let event_flux = EventFluxRenderer::new(gl.clone(), &font, &layout)?;
    let event_flux_build = started.elapsed();
    let started = Instant::now();
    let bilinear_area = BilinearAreaRenderer::new(gl.clone(), &font, &layout)?;
    let bilinear_area_build = started.elapsed();
    let started = Instant::now();
    let sdf = SdfRenderer::new(gl.clone(), &font, &layout)?;
    let sdf_build = started.elapsed();
    let started = Instant::now();
    let msdf = MsdfRenderer::new(gl.clone(), &font, &layout)?;
    let msdf_build = started.elapsed();
    let started = Instant::now();
    let displacement = DisplacementFieldRenderer::new(gl.clone(), &font, &layout)?;
    let displacement_build = started.elapsed();
    let started = Instant::now();
    let sdf_sat = SdfSatRenderer::new(gl.clone(), &font, &layout)?;
    let sdf_sat_build = started.elapsed();
    let started = Instant::now();
    let packed_sdf_sat = PackedSdfSatRenderer::new(gl.clone(), &font, &layout)?;
    let packed_sdf_sat_build = started.elapsed();
    let started = Instant::now();
    let cubic_sdf = CubicSdfRenderer::new(gl.clone(), &font, &layout)?;
    let cubic_sdf_build = started.elapsed();
    let started = Instant::now();
    let gradient_sdf = GradientSdfRenderer::new(gl.clone(), &font, &layout)?;
    let gradient_sdf_build = started.elapsed();
    let started = Instant::now();
    let covariant_sdf = CovariantSdfRenderer::new(gl.clone(), &font, &layout)?;
    let covariant_sdf_build = started.elapsed();
    let started = Instant::now();
    let unit_normal_sdf = UnitNormalSdfRenderer::new(gl.clone(), &font, &layout)?;
    let unit_normal_sdf_build = started.elapsed();
    let started = Instant::now();
    let curvature_sdf = CurvatureSdfRenderer::new(gl.clone(), &font, &layout)?;
    let curvature_sdf_build = started.elapsed();
    let started = Instant::now();
    let slug = SlugRenderer::new(gl.clone(), &font, &layout)?;
    let slug_build = started.elapsed();
    let started = Instant::now();
    let hybrid = HybridRenderer::new(gl.clone(), &font, &layout)?;
    let hybrid_build = started.elapsed();
    let started = Instant::now();
    let cell_axial = CellAxialRenderer::new(gl.clone(), &font, &layout)?;
    let cell_axial_build = started.elapsed();
    let started = Instant::now();
    let adaptive = AdaptiveRenderer::new(gl.clone(), &font, &layout)?;
    let adaptive_build = started.elapsed();
    let started = Instant::now();
    let lod = LodRenderer::new(gl.clone(), &font, &layout)?;
    let lod_build = started.elapsed();

    let results = [
        benchmark(&gl, "Bitmap atlas", || {
            bitmap.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Scale-keyed raster cache", || {
            scale_cache.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Coverage pyramid", || {
            pyramid.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "EWA coverage", || {
            ewa.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Affine coverage quadrature", || {
            affine.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Analytic Haar tree", || {
            analytic_haar.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Spline area tree", || {
            spline_area_tree.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Integrated area tree", || {
            area_quadtree.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Curve-residual area tree", || {
            curve_residual.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Moment area tree", || {
            moment_area_tree.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Moment grid", || {
            moment_grid.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Moment edge grid", || {
            moment_edge_grid.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Second-moment grid", || {
            second_moment_grid.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Full-moment grid", || {
            full_moment_grid.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Packed full-moment grid", || {
            packed_moment_grid.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Cubic-moment grid", || {
            cubic_moment_grid.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Spectral glyph", || {
            spectral_glyph.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Legendre glyph", || {
            legendre_glyph.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Low-rank integral", || {
            low_rank_integral.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Half low-rank integral", || {
            half_low_rank_integral.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Summed Area Table", || {
            summed_area_table.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "SDF atlas", || {
            sdf.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Multi-channel SDF", || {
            msdf.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Signed displacement field", || {
            displacement.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "SDF + SAT atlas", || {
            sdf_sat.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Packed SDF + SAT", || {
            packed_sdf_sat.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Cubic SDF", || {
            cubic_sdf.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Gradient SDF", || {
            gradient_sdf.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Covariant SDF", || {
            covariant_sdf.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Unit-normal SDF", || {
            unit_normal_sdf.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Curvature SDF", || {
            curvature_sdf.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Slug bands", || {
            slug.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Cell-seeded analytic", || {
            hybrid.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Cell-axial coverage", || {
            cell_axial.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Adaptive bands", || {
            adaptive.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Scale-aware LOD", || {
            lod.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Tessellated mesh", || {
            mesh.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Triangle area integration", || {
            triangle_area.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Implicit quadratics", || {
            implicit.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Implicit quadrature", || {
            implicit_quadrature.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Direct outline", || {
            direct.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Edge flux integration", || {
            edge_flux.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Event-integrated flux", || {
            event_flux.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Bilinear area integration", || {
            bilinear_area.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Half edge flux", || {
            half_edge_flux.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Packed edge flux", || {
            packed_edge_flux.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Flux BVH", || {
            flux_bvh.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Compact flux BVH", || {
            compact_flux_bvh.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Polygon-union flux", || {
            polygon_flux.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark_n(&gl, "8×8 outline reference", 1, 3, || {
            reference.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Outline BVH", || {
            outline_bvh.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Scanline strips", || {
            scanline_strips.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Exact strip area", || {
            exact_strips.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Interval-indexed strips", || {
            interval_strips.render([WIDTH as f32, HEIGHT as f32])
        }),
        benchmark(&gl, "Strip cells", || {
            strip_cells.render([WIDTH as f32, HEIGHT as f32])
        }),
    ];

    println!("Font: {} ({})", font.summary().family, font_path.display());
    println!("GPU: {gl_description}");
    let framebuffer_samples = unsafe { gl.get_parameter_i32(glow::SAMPLES) };
    println!("Framebuffer samples: {framebuffer_samples}");
    assert_eq!(framebuffer_samples, 0, "benchmark must not depend on MSAA");
    println!(
        "Workload: {}, {} glyph instances, {}×{} pbuffer, {SAMPLES} samples",
        workload.name,
        layout.glyphs.len(),
        WIDTH,
        HEIGHT
    );
    println!();
    let reference_alpha = results
        .iter()
        .find(|result| result.name == "8×8 outline reference")
        .expect("reference benchmark is present")
        .alpha
        .clone();
    println!(
        "| Renderer | Reference glyph alpha MAE | GPU p50 | GPU p95 | CPU submit p50 | VRAM | Draws | Triangles |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for result in results {
        let alpha_mae = glyph_alpha_mae(&result.alpha, &reference_alpha);
        println!(
            "| {} | {:.3} | {:.3} ms | {:.3} ms | {:.3} ms | {:.1} KiB | {} | {} |",
            result.name,
            alpha_mae,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            millis(result.cpu_p50),
            result.metrics.gpu_bytes as f64 / 1024.0,
            result.metrics.draw_calls,
            result.metrics.triangles,
        );
    }
    let stats = hybrid.acceleration_stats();
    println!();
    println!(
        "Cell acceleration: {} segments, {} cells, {} local indices, {:.1} average / {} max candidates",
        stats.segments, stats.cells, stats.indices, stats.average_candidates, stats.max_candidates
    );
    let stats = adaptive.acceleration_stats();
    println!(
        "Adaptive bands: {} segments, {} bands, {} indices, {:.1} average / {} max curves, {}–{} bands per axis",
        stats.segments,
        stats.bands,
        stats.indices,
        stats.average_band_curves,
        stats.maximum_band_curves,
        stats.minimum_axis_bands,
        stats.maximum_axis_bands,
    );
    let stats = lod.stats();
    println!(
        "Scale-aware LOD: {} tiny analytic / {} SDF / {} large analytic instances",
        stats.small_analytic_instances, stats.sdf_instances, stats.large_analytic_instances
    );
    println!(
        "Analytic Haar tree: {} sparse nodes",
        analytic_haar.node_count()
    );
    println!(
        "Spline area tree: {} sparse nodes",
        spline_area_tree.node_count()
    );
    println!();
    println!("| Renderer | One-time build |");
    println!("|---|---:|");
    for (name, elapsed) in [
        ("Bitmap atlas", bitmap_build),
        ("Scale-keyed raster cache", scale_cache_build),
        ("Coverage pyramid", pyramid_build),
        ("EWA coverage", ewa_build),
        ("Affine coverage quadrature", affine_build),
        ("Analytic Haar tree", analytic_haar_build),
        ("Spline area tree", spline_area_tree_build),
        ("Integrated area tree", area_quadtree_build),
        ("Curve-residual area tree", curve_residual_build),
        ("Moment area tree", moment_area_tree_build),
        ("Moment grid", moment_grid_build),
        ("Moment edge grid", moment_edge_grid_build),
        ("Second-moment grid", second_moment_grid_build),
        ("Full-moment grid", full_moment_grid_build),
        ("Packed full-moment grid", packed_moment_grid_build),
        ("Cubic-moment grid", cubic_moment_grid_build),
        ("Spectral glyph", spectral_glyph_build),
        ("Legendre glyph", legendre_glyph_build),
        ("Low-rank integral", low_rank_integral_build),
        ("Half low-rank integral", half_low_rank_integral_build),
        ("Summed Area Table", sat_build),
        ("Tessellated mesh", mesh_build),
        ("Triangle area integration", triangle_area_build),
        ("Implicit quadratics", implicit_build),
        ("Implicit quadrature", implicit_quadrature_build),
        ("Direct outline", direct_build),
        ("Edge flux integration", edge_flux_build),
        ("Event-integrated flux", event_flux_build),
        ("Bilinear area integration", bilinear_area_build),
        ("Half edge flux", half_edge_flux_build),
        ("Packed edge flux", packed_edge_flux_build),
        ("Flux BVH", flux_bvh_build),
        ("Compact flux BVH", compact_flux_bvh_build),
        ("Polygon-union flux", polygon_flux_build),
        ("8×8 outline reference", reference_build),
        ("Outline BVH", outline_bvh_build),
        ("Scanline strips", scanline_strips_build),
        ("Exact strip area", exact_strips_build),
        ("Interval-indexed strips", interval_strips_build),
        ("Strip cells", strip_cells_build),
        ("SDF atlas", sdf_build),
        ("Multi-channel SDF", msdf_build),
        ("Signed displacement field", displacement_build),
        ("SDF + SAT atlas", sdf_sat_build),
        ("Packed SDF + SAT", packed_sdf_sat_build),
        ("Cubic SDF", cubic_sdf_build),
        ("Gradient SDF", gradient_sdf_build),
        ("Covariant SDF", covariant_sdf_build),
        ("Unit-normal SDF", unit_normal_sdf_build),
        ("Curvature SDF", curvature_sdf_build),
        ("Slug bands", slug_build),
        ("Cell-seeded analytic", hybrid_build),
        ("Cell-axial coverage", cell_axial_build),
        ("Adaptive bands", adaptive_build),
        ("Scale-aware LOD", lod_build),
    ] {
        println!("| {name} | {:.3} ms |", millis(elapsed));
    }
    Ok(())
}

struct BenchmarkResult {
    name: &'static str,
    gpu_p50: Duration,
    gpu_p95: Duration,
    cpu_p50: Duration,
    metrics: FrameMetrics,
    alpha: Vec<u8>,
}

fn benchmark(
    gl: &glow::Context,
    name: &'static str,
    render: impl FnMut() -> FrameMetrics,
) -> BenchmarkResult {
    benchmark_n(gl, name, WARMUP_FRAMES, SAMPLES, render)
}

fn benchmark_n(
    gl: &glow::Context,
    name: &'static str,
    warmup_frames: usize,
    samples: usize,
    mut render: impl FnMut() -> FrameMetrics,
) -> BenchmarkResult {
    for _ in 0..warmup_frames {
        unsafe { gl.clear(glow::COLOR_BUFFER_BIT) };
        render();
        unsafe { gl.finish() };
    }
    let mut gpu = Vec::with_capacity(samples);
    let mut cpu = Vec::with_capacity(samples);
    let mut latest = FrameMetrics::default();
    while gpu.len() < samples {
        unsafe { gl.clear(glow::COLOR_BUFFER_BIT) };
        latest = render();
        unsafe { gl.finish() };
        if let Some(elapsed) = latest.gpu_elapsed {
            gpu.push(elapsed);
            cpu.push(latest.cpu_submit);
        }
    }
    gpu.sort_unstable();
    cpu.sort_unstable();
    let mut rgba = vec![0_u8; WIDTH * HEIGHT * 4];
    unsafe {
        gl.read_pixels(
            0,
            0,
            WIDTH as i32,
            HEIGHT as i32,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            PixelPackData::Slice(Some(&mut rgba)),
        );
    }
    BenchmarkResult {
        name,
        gpu_p50: percentile(&gpu, 0.50),
        gpu_p95: percentile(&gpu, 0.95),
        cpu_p50: percentile(&cpu, 0.50),
        metrics: latest,
        alpha: rgba.chunks_exact(4).map(|pixel| pixel[3]).collect(),
    }
}

fn percentile(samples: &[Duration], percentile: f32) -> Duration {
    let index = ((samples.len() - 1) as f32 * percentile).round() as usize;
    samples[index]
}

fn glyph_alpha_mae(actual: &[u8], reference: &[u8]) -> f32 {
    let (difference, pixels) = actual
        .iter()
        .zip(reference)
        .filter(|(actual, expected)| **actual != 0 || **expected != 0)
        .fold((0.0_f32, 0_usize), |(sum, count), (actual, expected)| {
            (
                sum + (f32::from(*actual) - f32::from(*expected)).abs(),
                count + 1,
            )
        });
    if pixels == 0 {
        0.0
    } else {
        difference / pixels as f32
    }
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn benchmark_focused(
    gl: &Arc<glow::Context>,
    font: &FontData,
    layout: &text_render_core::Layout,
    font_path: &Path,
    gl_description: &str,
    focused: &str,
) -> Result<()> {
    let run_exact = focused.split(',').any(|name| name == "exact-strips");
    let run_event = focused.split(',').any(|name| name == "event-flux");
    let run_bilinear = focused.split(',').any(|name| name == "bilinear-area");
    let run_slug = focused.split(',').any(|name| name == "slug");
    let run_edge_flux = focused.split(',').any(|name| name == "edge-flux");
    let run_half_edge_flux = focused.split(',').any(|name| name == "half-edge-flux");
    let run_packed_edge_flux = focused.split(',').any(|name| name == "packed-edge-flux");
    let run_flux_bvh = focused.split(',').any(|name| name == "flux-bvh");
    let run_compact_flux_bvh = focused.split(',').any(|name| name == "compact-flux-bvh");
    let run_polygon_flux = focused.split(',').any(|name| name == "polygon-flux");
    let run_triangle_area = focused.split(',').any(|name| name == "triangle-area");
    let run_ewa = focused.split(',').any(|name| name == "ewa-coverage");
    let run_affine = focused.split(',').any(|name| name == "affine-coverage");
    let run_pyramid = focused.split(',').any(|name| name == "coverage-pyramid");
    let run_area_tree = focused.split(',').any(|name| name == "area-quadtree");
    let run_spline = focused.split(',').any(|name| name == "spline-area-tree");
    let run_msdf = focused.split(',').any(|name| name == "msdf");
    let run_displacement = focused
        .split(',')
        .any(|name| name == "signed-displacement-field");
    let run_covariant = focused.split(',').any(|name| name == "covariant-sdf");
    let run_unit_normal = focused.split(',').any(|name| name == "unit-normal-sdf");
    let run_sdf = focused.split(',').any(|name| name == "sdf");
    let run_interval = focused.split(',').any(|name| name == "interval-strips");
    let run_full_moment = focused.split(',').any(|name| name == "full-moment-grid");
    let run_cubic_moment = focused.split(',').any(|name| name == "cubic-moment-grid");
    let run_spectral = focused.split(',').any(|name| name == "spectral-glyph");
    let run_legendre = focused.split(',').any(|name| name == "legendre-glyph");
    let run_low_rank = focused.split(',').any(|name| name == "low-rank-integral");
    let run_half_low_rank = focused
        .split(',')
        .any(|name| name == "half-low-rank-integral");
    let run_curve_residual = focused.split(',').any(|name| name == "curve-residual-tree");
    if !run_exact
        && !run_event
        && !run_bilinear
        && !run_slug
        && !run_edge_flux
        && !run_half_edge_flux
        && !run_packed_edge_flux
        && !run_flux_bvh
        && !run_compact_flux_bvh
        && !run_polygon_flux
        && !run_triangle_area
        && !run_ewa
        && !run_affine
        && !run_pyramid
        && !run_area_tree
        && !run_spline
        && !run_msdf
        && !run_displacement
        && !run_covariant
        && !run_unit_normal
        && !run_sdf
        && !run_interval
        && !run_full_moment
        && !run_cubic_moment
        && !run_spectral
        && !run_legendre
        && !run_low_rank
        && !run_half_low_rank
        && !run_curve_residual
    {
        bail!(
            "focused benchmark supports event-flux, bilinear-area, slug, coverage-pyramid, ewa-coverage, affine-coverage, triangle-area, edge-flux, half-edge-flux, packed-edge-flux, flux-bvh, compact-flux-bvh, polygon-flux, sdf, msdf, signed-displacement-field, covariant-sdf, unit-normal-sdf, spline-area-tree, area-quadtree, exact-strips, interval-strips, full-moment-grid, cubic-moment-grid, spectral-glyph, legendre-glyph, low-rank-integral, half-low-rank-integral, and curve-residual-tree; add reference for new-experiment catalog metrics"
        );
    }
    println!("Font: {} ({})", font.summary().family, font_path.display());
    println!("GPU: {gl_description}");
    println!(
        "Workload: {} glyphs, {WARMUP_FRAMES} warmup and {SAMPLES} measured frames",
        layout.glyphs.len()
    );
    let reference_alpha = if focused.split(',').any(|name| name == "reference") {
        let renderer = ReferenceRenderer::new(gl.clone(), font, layout)?;
        Some(
            benchmark_n(gl, "8×8 outline reference", 1, 1, || {
                renderer.render([WIDTH as f32, HEIGHT as f32])
            })
            .alpha,
        )
    } else {
        None
    };
    println!("| Renderer | GPU p50 | GPU p95 | VRAM | Build |");
    println!("|---|---:|---:|---:|---:|");
    macro_rules! focused_renderer {
        ($enabled:expr, $renderer:ty, $name:literal) => {
            if $enabled {
                let started = Instant::now();
                let renderer = <$renderer>::new(gl.clone(), font, layout)?;
                let build = started.elapsed();
                let result =
                    benchmark(gl, $name, || renderer.render([WIDTH as f32, HEIGHT as f32]));
                println!(
                    "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
                    result.name,
                    millis(result.gpu_p50),
                    millis(result.gpu_p95),
                    result.metrics.gpu_bytes as f64 / 1024.0,
                    millis(build)
                );
                if let Some(reference) = &reference_alpha {
                    println!(
                        "CATALOG|{}|{}|{:.3}|{:.3}|{:.3}|{:.1}",
                        font_path.file_name().unwrap().to_string_lossy(),
                        result.name,
                        glyph_alpha_mae(&result.alpha, reference),
                        millis(result.gpu_p50),
                        millis(result.gpu_p95),
                        result.metrics.gpu_bytes as f64 / 1024.0
                    );
                }
            }
        };
    }
    focused_renderer!(run_event, EventFluxRenderer, "Event-integrated flux");
    focused_renderer!(
        run_bilinear,
        BilinearAreaRenderer,
        "Bilinear area integration"
    );
    focused_renderer!(run_slug, SlugRenderer, "Slug bands");
    if run_edge_flux {
        let started = Instant::now();
        let renderer = EdgeFluxRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Edge flux integration", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_half_edge_flux {
        let started = Instant::now();
        let renderer = HalfEdgeFluxRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Half edge flux", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_packed_edge_flux {
        let started = Instant::now();
        let renderer = PackedEdgeFluxRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Packed edge flux", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_flux_bvh {
        let started = Instant::now();
        let renderer = FluxBvhRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Flux BVH", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_compact_flux_bvh {
        let started = Instant::now();
        let renderer = CompactFluxBvhRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Compact flux BVH", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_polygon_flux {
        let started = Instant::now();
        let renderer = PolygonFluxRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Polygon-union flux", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_triangle_area {
        let started = Instant::now();
        let renderer = TriangleAreaRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Triangle area integration", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_pyramid {
        let started = Instant::now();
        let renderer = CoveragePyramidRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Coverage pyramid", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_ewa {
        let started = Instant::now();
        let renderer = EwaCoverageRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "EWA coverage", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_affine {
        let started = Instant::now();
        let renderer = AffineCoverageRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Affine coverage quadrature", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_sdf {
        let started = Instant::now();
        let renderer = SdfRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "SDF atlas", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_msdf {
        let started = Instant::now();
        let renderer = MsdfRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Multi-channel SDF", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_displacement {
        let started = Instant::now();
        let renderer = DisplacementFieldRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Signed displacement field", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_covariant {
        let started = Instant::now();
        let renderer = CovariantSdfRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Covariant SDF", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_unit_normal {
        let started = Instant::now();
        let renderer = UnitNormalSdfRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Unit-normal SDF", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_spline {
        let started = Instant::now();
        let renderer = SplineAreaTreeRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Spline area tree", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_area_tree {
        let started = Instant::now();
        let renderer = IntegratedAreaTreeRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Integrated area tree", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_exact {
        let started = Instant::now();
        let renderer = ExactAreaStripRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Exact strip area", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_interval {
        let started = Instant::now();
        let renderer = IntervalStripRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Interval-indexed strips", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_full_moment {
        let started = Instant::now();
        let renderer = FullMomentGridRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Full-moment grid", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_cubic_moment {
        let started = Instant::now();
        let renderer = CubicMomentGridRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Cubic-moment grid", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_spectral {
        let started = Instant::now();
        let renderer = SpectralGlyphRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Spectral glyph", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_legendre {
        let started = Instant::now();
        let renderer = LegendreGlyphRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Legendre glyph", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_low_rank {
        let started = Instant::now();
        let renderer = LowRankIntegralRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Low-rank integral", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_half_low_rank {
        let started = Instant::now();
        let renderer = HalfLowRankIntegralRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Half low-rank integral", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    if run_curve_residual {
        let started = Instant::now();
        let renderer = CurveResidualTreeRenderer::new(gl.clone(), font, layout)?;
        let build = started.elapsed();
        let result = benchmark(gl, "Curve-residual area tree", || {
            renderer.render([WIDTH as f32, HEIGHT as f32])
        });
        println!(
            "| {} | {:.3} ms | {:.3} ms | {:.1} KiB | {:.3} ms |",
            result.name,
            millis(result.gpu_p50),
            millis(result.gpu_p95),
            result.metrics.gpu_bytes as f64 / 1024.0,
            millis(build)
        );
    }
    Ok(())
}

fn create_context() -> Result<(
    Arc<glow::Context>,
    glutin::context::PossiblyCurrentContext,
    glutin::surface::Surface<PbufferSurface>,
)> {
    let mut event_loop_builder = EventLoop::builder();
    #[cfg(target_os = "linux")]
    event_loop_builder.with_any_thread(true);
    let event_loop = event_loop_builder.build()?;
    let template = ConfigTemplateBuilder::new().with_alpha_size(8);
    let (_window, config) = DisplayBuilder::new()
        .build(&event_loop, template, |configs| {
            configs
                .min_by_key(|config| config.num_samples())
                .expect("at least one GL configuration")
        })
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    let display = config.display();
    let attributes = ContextAttributesBuilder::new()
        .with_context_api(ContextApi::OpenGl(Some(Version::new(3, 3))))
        .build(None);
    let context = unsafe { display.create_context(&config, &attributes) }?;
    let surface_attributes = SurfaceAttributesBuilder::<PbufferSurface>::new().build(
        NonZeroU32::new(WIDTH as u32).unwrap(),
        NonZeroU32::new(HEIGHT as u32).unwrap(),
    );
    let surface = unsafe { display.create_pbuffer_surface(&config, &surface_attributes) }?;
    let context = context.make_current(&surface)?;
    let gl = Arc::new(unsafe {
        glow::Context::from_loader_function(|name| {
            display.get_proc_address(&CString::new(name).unwrap())
        })
    });
    Ok((gl, context, surface))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchmarkWorkload {
    Normal,
    SizeLadder,
    Tiny,
    Glyph(char),
    Cjk,
}

fn benchmark_args() -> Result<(PathBuf, BenchmarkWorkload, Option<String>)> {
    let mut font_path = None;
    let mut workload = BenchmarkWorkload::Normal;
    let mut focused = None;
    let mut arguments = std::env::args_os().skip(1);
    while let Some(argument) = arguments.next() {
        if argument == "--size-ladder" {
            if workload != BenchmarkWorkload::Normal {
                bail!("choose only one benchmark workload");
            }
            workload = BenchmarkWorkload::SizeLadder;
        } else if argument == "--tiny" {
            if workload != BenchmarkWorkload::Normal {
                bail!("choose only one benchmark workload");
            }
            workload = BenchmarkWorkload::Tiny;
        } else if argument == "--cjk" {
            if workload != BenchmarkWorkload::Normal {
                bail!("choose only one benchmark workload");
            }
            workload = BenchmarkWorkload::Cjk;
        } else if argument == "--glyph" {
            if workload != BenchmarkWorkload::Normal {
                bail!("choose only one benchmark workload");
            }
            let value = arguments
                .next()
                .context("--glyph requires one UTF-8 character")?
                .into_string()
                .map_err(|_| anyhow::anyhow!("--glyph value must be valid UTF-8"))?;
            let mut characters = value.chars();
            let character = characters
                .next()
                .context("--glyph requires one UTF-8 character")?;
            if characters.next().is_some() {
                bail!("--glyph requires exactly one character");
            }
            workload = BenchmarkWorkload::Glyph(character);
        } else if argument == "--only" {
            focused = Some(
                arguments
                    .next()
                    .context("--only requires a comma-separated renderer list")?
                    .into_string()
                    .map_err(|_| anyhow::anyhow!("--only value must be valid UTF-8"))?,
            );
        } else if font_path.is_none() {
            font_path = Some(PathBuf::from(argument));
        } else {
            bail!(
                "usage: benchmark [FONT.ttf] [--size-ladder|--tiny|--glyph CHARACTER|--cjk] [--only event-flux,bilinear-area,edge-flux]"
            );
        }
    }
    let path = font_path.or_else(|| {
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
    });
    Ok((
        path.context("no test TTF found; pass a font path as the first argument")?,
        workload,
        focused,
    ))
}

#[cfg(test)]
mod tests {
    use super::glyph_alpha_mae;

    #[test]
    fn quality_metric_ignores_shared_empty_background() {
        assert_eq!(glyph_alpha_mae(&[0, 0, 100, 200], &[0, 0, 120, 180]), 20.0);
        assert_eq!(glyph_alpha_mae(&[0, 0], &[0, 0]), 0.0);
    }
}
