use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{Arc, Mutex},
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
use eframe::{egui, glow, glow::HasContext as _};
use event_flux_renderer::EventFluxRenderer;
use ewa_coverage_renderer::EwaCoverageRenderer;
use exact_strip_renderer::ExactAreaStripRenderer;
use flux_bvh_renderer::FluxBvhRenderer;
use full_moment_grid_renderer::FullMomentGridRenderer;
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
    Camera, FontData, FrameMetrics, GlyphScene, Layout, LayoutEngine, LayoutOptions, RenderFrame,
    Renderer, SceneGlyph, TextRun, Workload, WorkloadKind,
};
use triangle_area_renderer::TriangleAreaRenderer;
use unit_normal_sdf_renderer::UnitNormalSdfRenderer;

const DEFAULT_FONT_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
];
const MOBY_DICK_EXCERPT: &str = include_str!("../assets/moby-dick-loomings.txt");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContentCase {
    Ascii,
    MobyDick,
    MultiSize,
}

impl ContentCase {
    const ALL: [Self; 3] = [Self::Ascii, Self::MobyDick, Self::MultiSize];

    fn name(self) -> &'static str {
        match self {
            Self::Ascii => "Printable ASCII table",
            Self::MobyDick => "Moby-Dick pages",
            Self::MultiSize => "Multi-size comparison",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewCase {
    Front,
    Perspective,
}

impl ViewCase {
    const ALL: [Self; 2] = [Self::Front, Self::Perspective];

    fn name(self) -> &'static str {
        match self {
            Self::Front => "Front-facing",
            Self::Perspective => "3D perspective plane",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SceneModifiers {
    per_glyph_rotation: bool,
    coloured: bool,
    animated: bool,
    overlap: bool,
    occluder: bool,
}

struct TechniqueEntry {
    id: &'static str,
    name: &'static str,
    description: &'static str,
    summary: &'static str,
    visible: bool,
    factory: RendererFactory,
    renderer: Option<Arc<Mutex<Box<dyn Renderer>>>>,
    build_error: Option<String>,
    metrics: Arc<Mutex<MetricWindow>>,
    font_prepare: Duration,
    scene_update: Duration,
    scene_revision: u64,
    layout_revision: u64,
}

#[derive(Clone)]
struct TimingSample {
    recorded_at: Instant,
    cpu_submit: Duration,
    gpu_elapsed: Option<Duration>,
}

#[derive(Default)]
struct MetricWindow {
    latest: FrameMetrics,
    samples: VecDeque<TimingSample>,
}

impl MetricWindow {
    const DURATION: Duration = Duration::from_secs(1);

    fn record(&mut self, metrics: FrameMetrics) {
        let now = Instant::now();
        self.latest = metrics.clone();
        self.samples.push_back(TimingSample {
            recorded_at: now,
            cpu_submit: metrics.cpu_submit,
            gpu_elapsed: metrics.gpu_elapsed,
        });
        self.expire(now);
    }

    fn snapshot(&mut self) -> (FrameMetrics, Duration, Option<Duration>, usize) {
        self.expire(Instant::now());
        let sample_count = self.samples.len();
        let cpu_average = average_duration(self.samples.iter().map(|sample| sample.cpu_submit));
        let gpu_average =
            average_duration(self.samples.iter().filter_map(|sample| sample.gpu_elapsed));
        (
            self.latest.clone(),
            cpu_average.unwrap_or_default(),
            gpu_average,
            sample_count,
        )
    }

    fn expire(&mut self, now: Instant) {
        while self.samples.front().is_some_and(|sample| {
            now.saturating_duration_since(sample.recorded_at) > Self::DURATION
        }) {
            self.samples.pop_front();
        }
    }
}

fn average_duration(values: impl Iterator<Item = Duration>) -> Option<Duration> {
    let mut total = 0.0;
    let mut count = 0_u32;
    for value in values {
        total += value.as_secs_f64();
        count += 1;
    }
    (count > 0).then(|| Duration::from_secs_f64(total / f64::from(count)))
}

type RendererFactory = fn(Arc<glow::Context>, &FontData, &Layout) -> Result<Box<dyn Renderer>>;

#[derive(Clone, Copy, Debug)]
struct ViewNavigation {
    pan_ndc: [f32; 2],
    zoom: f32,
}

impl Default for ViewNavigation {
    fn default() -> Self {
        Self {
            pan_ndc: [0.0, 0.0],
            zoom: 1.0,
        }
    }
}

impl TechniqueEntry {
    fn new(
        id: &'static str,
        info: text_render_core::RendererInfo,
        factory: RendererFactory,
    ) -> Self {
        Self {
            id,
            name: info.name,
            description: info.description,
            summary: approach_summary(id),
            visible: matches!(id, "sdf" | "scanline-strips"),
            factory,
            renderer: None,
            build_error: None,
            metrics: Arc::new(Mutex::new(MetricWindow::default())),
            font_prepare: Duration::ZERO,
            scene_update: Duration::ZERO,
            scene_revision: 0,
            layout_revision: 0,
        }
    }

    fn invalidate(&mut self) {
        self.renderer = None;
        self.build_error = None;
        self.font_prepare = Duration::ZERO;
        self.scene_update = Duration::ZERO;
        self.scene_revision = 0;
        self.layout_revision = 0;
        *self.metrics.lock().expect("metrics lock poisoned") = MetricWindow::default();
    }
}

struct SceneGeometry {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
}

impl SceneGeometry {
    fn new(gl: Arc<glow::Context>) -> Result<Self> {
        unsafe {
            let program = create_scene_program(&gl)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            Ok(Self { gl, program, vao })
        }
    }

    fn draw_occluder(&self, camera: Camera) {
        unsafe {
            self.gl.use_program(Some(self.program));
            self.gl.bind_vertex_array(Some(self.vao));
            for (name, matrix) in [
                ("u_view", &camera.view),
                ("u_projection", &camera.projection),
            ] {
                if let Some(location) = self.gl.get_uniform_location(self.program, name) {
                    self.gl
                        .uniform_matrix_4_f32_slice(Some(&location), false, matrix);
                }
            }
            self.gl.draw_arrays(glow::TRIANGLES, 0, 6);
        }
    }
}

impl Drop for SceneGeometry {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
        }
    }
}

struct LabApp {
    gl: Arc<glow::Context>,
    gl_summary: String,
    font_path: PathBuf,
    font: FontData,
    preparation_layout: Layout,
    layout: Layout,
    scene: GlyphScene,
    content: ContentCase,
    view: ViewCase,
    modifiers: SceneModifiers,
    text_scale: f32,
    light_background: bool,
    navigation: ViewNavigation,
    started: Instant,
    techniques: Vec<TechniqueEntry>,
    scene_geometry: Arc<SceneGeometry>,
    font_status: Option<String>,
    scene_revision: u64,
    layout_revision: u64,
}

fn main() -> Result<()> {
    let font_path = font_path_from_args()?;
    let font = FontData::load(&font_path, 0)?;
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Glow,
        multisampling: 0,
        viewport: egui::ViewportBuilder::default()
            .with_title("GPU Text Rendering Lab")
            .with_inner_size([1440.0, 900.0]),
        ..Default::default()
    };
    eframe::run_native(
        "GPU Text Rendering Lab",
        options,
        Box::new(move |creation| Ok(Box::new(LabApp::new(creation, font_path, font)?))),
    )
    .map_err(|error| anyhow::anyhow!(error.to_string()))
}

impl LabApp {
    fn new(
        creation: &eframe::CreationContext<'_>,
        font_path: PathBuf,
        font: FontData,
    ) -> Result<Self> {
        let gl = creation.gl.clone().expect("glow renderer requested");
        let gl_summary = unsafe {
            format!(
                "{} · {} · single sample",
                gl.get_parameter_string(glow::RENDERER),
                gl.get_parameter_string(glow::VERSION)
            )
        };
        let content = ContentCase::Ascii;
        let view = ViewCase::Front;
        let modifiers = SceneModifiers::default();
        let layout = build_layout(&font, content);
        let scene = build_scene(&font, &layout, content, view, modifiers, 1.0, 0.0, false);
        let preparation_layout = build_preparation_layout(&font);
        let techniques = technique_registry();
        let scene_geometry = Arc::new(SceneGeometry::new(gl.clone())?);
        let mut app = Self {
            gl,
            gl_summary,
            font_path,
            font,
            preparation_layout,
            layout,
            scene,
            content,
            view,
            modifiers,
            text_scale: 1.0,
            light_background: false,
            navigation: ViewNavigation::default(),
            started: Instant::now(),
            techniques,
            scene_geometry,
            font_status: None,
            scene_revision: 1,
            layout_revision: 1,
        };
        app.ensure_visible_techniques();
        Ok(app)
    }

    fn update_scene(&mut self) {
        self.scene = build_scene(
            &self.font,
            &self.layout,
            self.content,
            self.view,
            self.modifiers,
            self.text_scale,
            self.started.elapsed().as_secs_f32(),
            self.light_background,
        );
        self.scene_revision = self.scene_revision.wrapping_add(1).max(1);
        self.ensure_visible_techniques();
    }

    fn rebuild_layout(&mut self) {
        self.layout = build_layout(&self.font, self.content);
        self.layout_revision = self.layout_revision.wrapping_add(1).max(1);
        self.update_scene();
    }

    fn load_font(&mut self, path: PathBuf) -> Result<()> {
        let font = FontData::load(&path, 0)?;
        let layout = build_layout(&font, self.content);
        let scene = build_scene(
            &font,
            &layout,
            self.content,
            self.view,
            self.modifiers,
            self.text_scale,
            self.started.elapsed().as_secs_f32(),
            self.light_background,
        );
        let preparation_layout = build_preparation_layout(&font);
        self.font_path = path;
        self.font = font;
        self.preparation_layout = preparation_layout;
        self.layout = layout;
        self.scene = scene;
        self.scene_revision = self.scene_revision.wrapping_add(1).max(1);
        self.layout_revision = self.layout_revision.wrapping_add(1).max(1);
        for technique in &mut self.techniques {
            technique.invalidate();
        }
        self.ensure_visible_techniques();
        Ok(())
    }

    fn ensure_visible_techniques(&mut self) {
        for technique in &mut self.techniques {
            if !technique.visible {
                continue;
            }
            if technique.renderer.is_none() && technique.build_error.is_none() {
                let started = Instant::now();
                match (technique.factory)(self.gl.clone(), &self.font, &self.preparation_layout) {
                    Ok(renderer) => {
                        technique.font_prepare = started.elapsed();
                        technique.renderer = Some(Arc::new(Mutex::new(renderer)));
                    }
                    Err(error) => {
                        technique.build_error = Some(format!("{error:#}"));
                        continue;
                    }
                }
            }
            if technique.layout_revision != self.layout_revision {
                if let Some(renderer) = &technique.renderer {
                    let started = Instant::now();
                    let result = renderer
                        .lock()
                        .expect("technique lock poisoned")
                        .prepare(&self.font, &self.layout);
                    technique.font_prepare += started.elapsed();
                    match result {
                        Ok(()) => technique.layout_revision = self.layout_revision,
                        Err(error) => {
                            technique.build_error = Some(format!("{error:#}"));
                            technique.renderer = None;
                            continue;
                        }
                    }
                }
            }
            if technique.scene_revision != self.scene_revision {
                if let Some(renderer) = &technique.renderer {
                    let started = Instant::now();
                    renderer
                        .lock()
                        .expect("technique lock poisoned")
                        .update_scene(&self.scene);
                    technique.scene_update = started.elapsed();
                    technique.scene_revision = self.scene_revision;
                }
            }
        }
    }
}

impl eframe::App for LabApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        ui.ctx().request_repaint_after(Duration::from_millis(16));
        let dropped = ui.ctx().input(|input| {
            input
                .raw
                .dropped_files
                .iter()
                .filter_map(|file| file.path.clone())
                .next()
        });
        if let Some(path) = dropped {
            self.font_status = Some(match self.load_font(path.clone()) {
                Ok(()) => format!("Loaded {}", path.display()),
                Err(error) => format!("Could not load {}: {error:#}", path.display()),
            });
        }

        if self.modifiers.animated {
            self.update_scene();
            ui.ctx().request_repaint();
        }

        egui::Panel::left("bench_controls")
            .resizable(true)
            .default_size(240.0)
            .size_range(200.0..=320.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.heading("3D text bench");
                        ui.small(&self.gl_summary);
                        ui.separator();
                        ui.heading("Content");
                        for content in ContentCase::ALL {
                            if ui
                                .selectable_label(self.content == content, content.name())
                                .clicked()
                            {
                                self.content = content;
                                self.rebuild_layout();
                            }
                        }
                        ui.separator();
                        ui.heading("View");
                        for view in ViewCase::ALL {
                            if ui
                                .selectable_label(self.view == view, view.name())
                                .clicked()
                            {
                                self.view = view;
                                self.update_scene();
                            }
                        }
                        ui.separator();
                        ui.heading("Modifiers");
                        let old_modifiers = self.modifiers;
                        ui.checkbox(&mut self.modifiers.per_glyph_rotation, "Per-glyph rotation");
                        ui.checkbox(&mut self.modifiers.coloured, "Coloured glyphs");
                        ui.checkbox(&mut self.modifiers.animated, "Animated transforms");
                        ui.checkbox(&mut self.modifiers.overlap, "Overlapping glyphs");
                        ui.checkbox(&mut self.modifiers.occluder, "Scene occluder");
                        if self.modifiers != old_modifiers {
                            self.update_scene();
                        }
                        let old_scale = self.text_scale;
                        ui.add(
                            egui::Slider::new(&mut self.text_scale, 0.35..=2.5)
                                .logarithmic(true)
                                .text("text scale"),
                        )
                        .on_hover_text(
                            "Uniform scene-space scale; does not reshape or reflow text",
                        );
                        if self.text_scale != old_scale {
                            self.update_scene();
                        }
                        if ui.button("Reset viewport").clicked() {
                            self.navigation = ViewNavigation::default();
                        }
                        let background_label = if self.light_background {
                            "Use dark background"
                        } else {
                            "Use white background"
                        };
                        if ui.button(background_label).clicked() {
                            self.light_background = !self.light_background;
                            self.update_scene();
                        }
                        ui.small("Drag a viewport to pan · wheel to zoom");
                        ui.separator();
                        ui.heading("Techniques");
                        for technique in &mut self.techniques {
                            let changed = ui
                                .checkbox(&mut technique.visible, technique.id)
                                .on_hover_text(format!(
                                    "{} — {}",
                                    technique.name, technique.description
                                ))
                                .changed();
                            if changed && technique.visible {
                                technique.build_error = None;
                            }
                        }
                        ui.separator();
                        ui.heading("Input");
                        ui.label(&self.font.summary().family);
                        ui.small(self.font_path.display().to_string());
                        ui.label(format!("{} glyph instances", self.scene.glyphs.len()));
                        ui.small("Drop a TTF to rebuild all technique resources");
                        if let Some(status) = &self.font_status {
                            ui.small(status);
                        }
                    });
            });

        self.ensure_visible_techniques();

        egui::CentralPanel::default().show(ui, |ui| {
            let visible: Vec<_> = self
                .techniques
                .iter_mut()
                .filter(|technique| technique.visible)
                .collect();
            if visible.is_empty() {
                ui.centered_and_justified(|ui| ui.label("Select a rendering technique"));
                return;
            }
            let visible_count = visible.len();
            let occluder = self.modifiers.occluder;
            let geometry = self.scene_geometry.clone();
            let navigation = &mut self.navigation;
            let light_background = self.light_background;
            egui::ScrollArea::horizontal()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let column_width = 390.0;
                    let gap = ui.spacing().item_spacing.x;
                    ui.set_min_width(visible_count as f32 * (column_width + gap));
                    let column_height = ui.available_height();
                    ui.horizontal_top(|ui| {
                        for technique in visible {
                            ui.allocate_ui_with_layout(
                                egui::vec2(column_width, column_height),
                                egui::Layout::top_down(egui::Align::Min),
                                |ui| {
                                    ui.set_min_width(column_width);
                                    ui.set_max_width(column_width);
                                    render_panel(
                                        ui,
                                        technique,
                                        occluder,
                                        geometry.clone(),
                                        navigation,
                                        light_background,
                                    );
                                },
                            );
                        }
                    });
                });
        });
    }
}

fn render_panel(
    ui: &mut egui::Ui,
    technique: &mut TechniqueEntry,
    occluder: bool,
    geometry: Arc<SceneGeometry>,
    navigation: &mut ViewNavigation,
    light_background: bool,
) {
    ui.heading(technique.id)
        .on_hover_text(format!("{} — {}", technique.name, technique.description));
    ui.small(technique.name);
    let render_size = egui::vec2(
        ui.available_width().max(1.0),
        (ui.available_height() - 205.0).max(120.0),
    );
    let (rect, response) = ui.allocate_exact_size(render_size, egui::Sense::drag());
    if response.dragged() {
        let delta = response.drag_delta();
        navigation.pan_ndc[0] += 2.0 * delta.x / rect.width().max(1.0);
        navigation.pan_ndc[1] -= 2.0 * delta.y / rect.height().max(1.0);
        ui.ctx().request_repaint();
    }
    if response.hovered() {
        let scroll = ui.input(|input| input.smooth_scroll_delta.y);
        if scroll != 0.0 {
            let old_zoom = navigation.zoom;
            navigation.zoom = (navigation.zoom * (scroll * 0.0025).exp()).clamp(0.1, 20.0);
            if let Some(pointer) = response.hover_pos() {
                let cursor_ndc = [
                    2.0 * (pointer.x - rect.left()) / rect.width().max(1.0) - 1.0,
                    1.0 - 2.0 * (pointer.y - rect.top()) / rect.height().max(1.0),
                ];
                let ratio = navigation.zoom / old_zoom;
                for (pan, cursor) in navigation.pan_ndc.iter_mut().zip(cursor_ndc) {
                    *pan = cursor + (*pan - cursor) * ratio;
                }
            }
            ui.input_mut(|input| input.smooth_scroll_delta = egui::Vec2::ZERO);
            ui.ctx().request_repaint();
        }
    }
    response.on_hover_cursor(egui::CursorIcon::Grab);
    let background = if light_background {
        egui::Color32::WHITE
    } else {
        egui::Color32::from_gray(20)
    };
    ui.painter().rect_filled(rect, 2.0, background);
    if let Some(renderer) = technique.renderer.clone() {
        let metrics = technique.metrics.clone();
        let navigation = *navigation;
        ui.painter().add(egui::PaintCallback {
            rect,
            callback: Arc::new(egui_glow::CallbackFn::new(move |info, _| {
                let left = (info.viewport.left() * info.pixels_per_point).round() as i32;
                let right = (info.viewport.right() * info.pixels_per_point).round() as i32;
                let top = (info.viewport.top() * info.pixels_per_point).round() as i32;
                let bottom = (info.viewport.bottom() * info.pixels_per_point).round() as i32;
                let width = (right - left).max(1);
                let height = (bottom - top).max(1);
                let viewport = [width as u32, height as u32];
                let camera = perspective_camera(viewport, navigation);
                unsafe {
                    // egui clamps partially off-screen callback viewports to the window,
                    // which changes NDC-to-pixel scaling. Restore the full panel viewport;
                    // its existing scissor still clips painting to the visible region.
                    geometry.gl.viewport(
                        left,
                        info.screen_size_px[1] as i32 - bottom,
                        width,
                        height,
                    );
                    geometry.gl.disable(glow::MULTISAMPLE);
                    geometry.gl.enable(glow::DEPTH_TEST);
                    geometry.gl.depth_func(glow::LEQUAL);
                    geometry.gl.depth_mask(true);
                    geometry.gl.clear_depth_f32(1.0);
                    geometry.gl.clear(glow::DEPTH_BUFFER_BIT);
                    geometry.gl.enable(glow::BLEND);
                    geometry.gl.blend_equation(glow::FUNC_ADD);
                    geometry.gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
                }
                if occluder {
                    geometry.draw_occluder(camera);
                }
                unsafe {
                    // Text is a transparent scene pass: test against opaque depth without
                    // letting transparent quad margins write depth.
                    geometry.gl.depth_mask(false);
                }
                let measured =
                    renderer
                        .lock()
                        .expect("technique lock poisoned")
                        .render(RenderFrame {
                            camera,
                            viewport_px: viewport,
                        });
                unsafe {
                    geometry.gl.depth_mask(true);
                    geometry.gl.disable(glow::DEPTH_TEST);
                }
                metrics
                    .lock()
                    .expect("metrics lock poisoned")
                    .record(measured);
            })),
        });
    } else {
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            technique
                .build_error
                .as_deref()
                .unwrap_or("Preparing technique…"),
            egui::TextStyle::Body.resolve(ui.style()),
            egui::Color32::LIGHT_RED,
        );
    }

    ui.separator();
    ui.small(technique.summary);
    let (measured, average_cpu_submit, average_gpu, timing_samples) = technique
        .metrics
        .lock()
        .expect("metrics lock poisoned")
        .snapshot();
    ui.small(format!(
        "font prep {:>7.2} ms · scene upload {:>7.2} µs",
        technique.font_prepare.as_secs_f64() * 1000.0,
        technique.scene_update.as_secs_f64() * 1_000_000.0
    ));
    ui.small(format!(
        "{timing_samples}f/1s avg · submit {:>7.2} µs · GPU {}",
        average_cpu_submit.as_secs_f64() * 1_000_000.0,
        average_gpu.map_or_else(
            || "warming up".to_owned(),
            |elapsed| format!("{:.3} ms", elapsed.as_secs_f64() * 1000.0)
        )
    ));
    ui.small(format!(
        "{} glyphs · {} draws · {} triangles · {:.1} KiB",
        measured.glyphs,
        measured.draw_calls,
        measured.triangles,
        measured.gpu_bytes as f64 / 1024.0
    ));
}

fn approach_summary(id: &str) -> &'static str {
    match id {
        "bitmap" => {
            "Rasterizes each glyph once into a grayscale coverage atlas. Glyph quads sample that fixed-resolution image, making it fast but increasingly blurry when enlarged."
        }
        "scale-cache" => {
            "Rasterizes glyphs at several requested display scales and caches the results. It avoids stretching one bitmap across every size, trading sharper output for cache memory and regeneration work."
        }
        "coverage-pyramid" => {
            "Stores ordinary glyph coverage together with a complete mip pyramid. Trilinear sampling selects prefiltered coverage for small text, while magnification remains limited by the source bitmap."
        }
        "ewa-coverage" => {
            "Filters a 192 px coverage mip pyramid over the derivative-derived source-space pixel ellipse. A minor-axis mip choice plus bounded Gaussian major-axis samples preserves average energy under rotation, anisotropic scale, and perspective."
        }
        "affine-coverage" => {
            "Integrates a 192 px coverage mip pyramid over the actual derivative-derived pixel parallelogram. Sixteen fixed midpoint samples follow rotation, shear, anisotropic scale, and locally affine perspective while a mip level represents each sub-footprint."
        }
        "analytic-haar" => {
            "Stores analytically integrated glyph energy in a sparse Haar quadtree that refines only boundary cells. At two adjacent derivative-selected depths, four queries reconstruct neighbouring dyadic cell averages before the levels are blended."
        }
        "spline-area-tree" => {
            "Reconstructs exact dyadic glyph-cell averages with compact linear B-splines, then integrates every overlapping tent over the derivative-sized pixel box. It provides localized, continuous energy filtering from one sparse hierarchy without an SDF or technique cutover."
        }
        "area-quadtree" => {
            "Traverses a sparse analytic energy quadtree against each derivative-sized pixel rectangle. Contained cells contribute stored area immediately while only partial boundary cells descend, trading substantial shader work for accurate minification and low storage."
        }
        "curve-residual-tree" => {
            "Stores exact area in a sparse hierarchy, but retains original line and quadratic curves at its finest boundary cells. Large footprints consume whole nodes cheaply; magnified boundary pixels analytically integrate the source outline instead of revealing a fixed grid."
        }
        "moment-area-tree" => {
            "Adds exact first moments to every analytic area-tree cell, encoding where its covered energy lies as well as how much it contains. Cutoff cells reconstruct and integrate a linear density matching both area and centroid, testing a more informative volumetric residual without evaluating curves per fragment."
        }
        "moment-grid" => {
            "Stores exact area and centroid in a 64 by 64 per-glyph grid whose mip levels aggregate those moments exactly. A derivative-selected level reconstructs linear density in at most 25 intersected cells, providing bounded outline-independent work without SDF thresholds or tree traversal."
        }
        "moment-edge-grid" => {
            "Interprets each analytic moment-grid cell as an oriented binary half-plane rather than smooth density. A closed-form projected-square CDF recovers an area-matched edge from coverage and centroid, then integrates it over the pixel footprint with fixed bounded work."
        }
        "second-moment-grid" => {
            "Adds exact radial spread to each area-and-centroid grid cell and propagates it analytically through the mip hierarchy. A closed-form quadratic density matches zeroth, first, and radial second moments, capturing center-versus-perimeter structure that a linear field cannot."
        }
        "full-moment-grid" => {
            "Stores the complete analytic second-moment tensor alongside each grid cell's area and centroid. A general anisotropic quadratic density matches all six moments and remains closed-form integrable over the pixel footprint, testing whether oriented spread resolves details lost by the radial model."
        }
        "interval-strips" => {
            "Integrates the original curve-bounded scanline strips exactly, but uses a conservative multilevel y-interval index to reject strips outside each pixel footprint. The index preserves axis-aligned, affine, and perspective paths while making fragment work depend on local rather than whole-glyph complexity."
        }
        "packed-moment-grid" => {
            "Packs the full moment grid's six 8-bit values into the three 16-bit components of one integer texture. The shader recovers the identical anisotropic quadratic reconstruction with one fetch per cell, testing texture-lookup savings against integer unpacking."
        }
        "cubic-moment-grid" => {
            "Stores all ten exact Cartesian area moments through degree three and propagates them analytically through the grid hierarchy. A complete cubic Legendre density is integrated in closed form over each pixel intersection, testing higher-order volumetric accuracy without curve evaluation in the fragment shader."
        }
        "spectral-glyph" => {
            "Represents glyph area with a compact two-dimensional Fourier series rather than a spatial atlas. The shader applies the exact sinc response of the derivative-derived pixel axes to every mode, directly reconstructing average pixel energy under scale, rotation, and locally affine perspective."
        }
        "legendre-glyph" => {
            "Integrates original line and quadratic outlines directly into a compact basis of real shifted Legendre polynomials. The shader integrates every polynomial over the derivative-sized pixel rectangle in closed form, avoiding trigonometry and outline traversal at the cost of global boundary ringing."
        }
        "low-rank-integral" => {
            "Factorizes exact glyph coverage into eight separable components and prefix-integrates each one-dimensional factor. Eight packed texture reads recover the average over a rectangular pixel footprint, providing a compact SAT-like query whose work is independent of outline complexity."
        }
        "half-low-rank-integral" => {
            "Stores the same rank-eight separable prefix factors in half-float rather than full-float textures. It halves factor memory while testing whether subtracting nearby quantized prefix values preserves enough precision for tiny and magnified footprints."
        }
        "summed-area-table" => {
            "Stores a two-dimensional prefix sum of glyph coverage. Four texture reads integrate an axis-aligned source rectangle, giving accurate reduction across arbitrary minification ratios."
        }
        "sdf" => {
            "Stores signed distance to the original outline in a single-channel atlas. A derivative-scaled threshold reconstructs the edge cheaply, although fine features can be lost during strong minification."
        }
        "msdf" => {
            "Colours smooth outline spans across three distance channels so the two edges meeting at a sharp corner remain independently reconstructible. One filtered RGB8 lookup and a channel median retain SDF-like speed while reducing scalar distance-field corner rounding."
        }
        "signed-displacement-field" => {
            "Stores the full closest-outline displacement vector and signed distance in a packed RGB10 atlas. The vector supplies a local boundary normal, which the shader transforms covariantly through the screen-to-atlas Jacobian for rotation, anisotropic scaling, and locally affine perspective."
        }
        "sdf-sat" => {
            "Packs an SDF and a coverage Summed Area Table into one spatial atlas. The shader uses SDF reconstruction for enlargement and switches to integrated coverage for reduction."
        }
        "packed-sdf-sat" => {
            "Combines half-float SDF data with a split high/low SAT encoding in one RGB texture. It reduces storage relative to the spatial SDF+SAT representation at the cost of extra decoding work."
        }
        "cubic-sdf" => {
            "Prefilters the scalar distance atlas into cubic B-spline coefficients. Four filtered reads reconstruct a smoother distance surface during magnification without adding another atlas channel."
        }
        "gradient-sdf" => {
            "Adds the closest-edge gradient direction beside each scalar distance sample. The shader reconstructs a local tangent plane, improving enlarged curves and corners over bilinear distance interpolation."
        }
        "covariant-sdf" => {
            "Bilinearly samples continuous-outline scalar distance while fetching its analytic normal from the nearest texel. Transforming that normal by the transposed screen-to-atlas Jacobian yields rotationally invariant, anisotropic antialiasing without interpolating full closest-point vectors."
        }
        "unit-normal-sdf" => {
            "Packs a signed-distance unit normal and scalar distance into one RGB8 texel. One filtered lookup supplies both values for covariant Jacobian antialiasing, trading discrete nearest-normal stability for lower texture-fetch cost."
        }
        "curvature-sdf" => {
            "Estimates second-order distance variation from neighbouring gradient directions. It explores curvature-aware reconstruction, but its extra samples can amplify direction discontinuities."
        }
        "slug" => {
            "Partitions original outline curves into horizontal and vertical bands. Fragments inspect nearby curves and analytically estimate pixel coverage using the Slug-style two-axis formulation."
        }
        "hybrid" => {
            "Builds a compact cell grid containing winding state and nearby curve lists. Interior cells resolve immediately, while boundary cells evaluate only the locally relevant original curves."
        }
        "cell-axial" => {
            "Uses the hybrid cell grid to seed horizontal and vertical analytic coverage integrals. This preserves original curves but performs more boundary work than the simpler cell-seeded method."
        }
        "adaptive" => {
            "Uses Slug-style analytic curve bands with band counts selected for each glyph. More detailed outlines receive finer partitions to limit the number of candidate curves per fragment."
        }
        "lod" => {
            "Chooses between adaptive analytic coverage and an SDF according to projected glyph size. Analytic paths handle tiny and extreme scales, while the SDF covers the common middle range."
        }
        "mesh" => {
            "Tessellates each outline into cached fill triangles and analytic fringe geometry. It is atlas-free and transform-friendly, but complex glyphs require many vertices and draw submissions."
        }
        "triangle-area" => {
            "Tessellates each glyph into non-overlapping fill triangles, then analytically clips those triangles against the derivative-derived pixel parallelogram. It directly evaluates average covered area under affine transforms without sampling a raster field or traversing Bézier outlines."
        }
        "direct-outline" => {
            "Stores the original line and quadratic segments and searches them directly in each glyph-quad fragment. It is accurate and simple to prepare, but dense text makes the brute-force fragment loop expensive."
        }
        "edge-flux" => {
            "Maps original directed line and quadratic segments into the derivative-defined unit pixel. Green's theorem turns covered area into a sum of closed-form clamped boundary-flux integrals, avoiding interior tessellation, raster sampling, and inside/outside probes."
        }
        "event-flux" => {
            "Integrates original quadratic outlines by intersecting parameter intervals instead of sorting pixel-edge crossings. It retains the full oriented pixel footprint and exact boundary integral, with no hierarchy or raster approximation; perspective uses a local affine footprint."
        }
        "bilinear-area" => {
            "Integrates a bilinear coverage field over each oriented pixel parallelogram using exact clipped-polygon moments. Its work is bounded independently of outline complexity, but the finite coverage pyramid still limits sharpness and magnification."
        }
        "half-edge-flux" => {
            "Runs the same closed-form Green-theorem area integral as edge flux, but stores the original line and quadratic control points in an RGBA16F texture. It tests the bandwidth and memory benefit of half precision against its coordinate-quantization error."
        }
        "packed-edge-flux" => {
            "Quantizes all six control-point coordinates to ten bits relative to each glyph's bounds and packs an edge into one RG32UI texel. The shader reconstructs the line or quadratic and performs the same analytic flux integral with one quarter of the original segment storage."
        }
        "flux-bvh" => {
            "Organizes original outline edges into a stackless bounding-volume hierarchy with exact boundary moments. Fragments reject subtrees outside the derivative-defined pixel, consume right-side nodes through summed endpoint flux, and integrate wholly interior nodes from their moments without descending."
        }
        "compact-flux-bvh" => {
            "Uses the same analytic hierarchy and full-precision coverage data as Flux BVH, but moves deliberately inflated traversal bounds into RGBA16F. Conservative bound quantization can only cause extra traversal, trading some speed for lower hierarchy memory."
        }
        "polygon-flux" => {
            "Resolves the TTF nonzero fill into a directed polygon-union boundary, discarding all interior tessellation edges. The edge-flux shader integrates that topology-correct boundary over the derivative-defined pixel without retaining interior triangles."
        }
        "exact-strips" => {
            "Resolves the glyph fill into non-overlapping curved trapezoids bounded by original lines or quadratics, then integrates their clipped area in closed form for arbitrary affine pixel footprints. This is exact scanline integration with crossing order and pairing moved into preprocessing; perspective currently uses a sampled fallback."
        }
        "reference" => {
            "Evaluates the original line and quadratic outlines at an 8×8 subpixel grid, producing 64 exact non-zero-winding tests per output pixel. It is deliberately too expensive for production and serves as the visual and numerical ground truth for the other techniques."
        }
        "outline-bvh" => {
            "Organizes direct-outline segments into a stackless bounding-volume hierarchy. The hierarchy rejects distant curves, although divergent traversal and extra fetches can outweigh that reduction."
        }
        "implicit-quadratic" => {
            "Fills chord-based outline geometry and applies sparse implicit Bézier correction triangles at curved boundaries. Analytic line fringes provide antialiasing without an atlas or MSAA."
        }
        "implicit-quadrature" => {
            "Evaluates the implicit quadratic boundary correction at a 4×4 subpixel pattern. It spends extra arithmetic only around curves, testing whether denser integration improves the base implicit mesh."
        }
        "strip-cells" => {
            "Indexes analytic scanline strips through an 8×8 cell program for each glyph. A fragment visits only strips referenced by its cell, avoiding separate strip geometry and overlap compositing."
        }
        "scanline-strips" => {
            "Decomposes each outline into horizontal interiors bounded by original curves. One transformed glyph quad evaluates those strips with a screen-space sample pattern, supporting rotation and perspective without a raster atlas."
        }
        _ => "No technique summary is available.",
    }
}

fn technique_registry() -> Vec<TechniqueEntry> {
    let mut result = Vec::new();
    macro_rules! add {
        ($id:literal, $renderer:ty) => {{
            result.push(TechniqueEntry::new(
                $id,
                <$renderer>::info(),
                |gl, font, layout| {
                    Ok(Box::new(<$renderer>::new(gl, font, layout)?) as Box<dyn Renderer>)
                },
            ));
        }};
    }
    add!("bitmap", BitmapRenderer);
    add!("scale-cache", ScaleCacheRenderer);
    add!("coverage-pyramid", CoveragePyramidRenderer);
    add!("ewa-coverage", EwaCoverageRenderer);
    add!("affine-coverage", AffineCoverageRenderer);
    add!("bilinear-area", BilinearAreaRenderer);
    add!("analytic-haar", AnalyticHaarRenderer);
    add!("spline-area-tree", SplineAreaTreeRenderer);
    add!("area-quadtree", IntegratedAreaTreeRenderer);
    add!("curve-residual-tree", CurveResidualTreeRenderer);
    add!("moment-area-tree", MomentAreaTreeRenderer);
    add!("moment-grid", MomentGridRenderer);
    add!("moment-edge-grid", MomentEdgeGridRenderer);
    add!("second-moment-grid", SecondMomentGridRenderer);
    add!("full-moment-grid", FullMomentGridRenderer);
    add!("interval-strips", IntervalStripRenderer);
    add!("packed-moment-grid", PackedMomentGridRenderer);
    add!("cubic-moment-grid", CubicMomentGridRenderer);
    add!("spectral-glyph", SpectralGlyphRenderer);
    add!("legendre-glyph", LegendreGlyphRenderer);
    add!("low-rank-integral", LowRankIntegralRenderer);
    add!("half-low-rank-integral", HalfLowRankIntegralRenderer);
    add!("summed-area-table", SummedAreaTableRenderer);
    add!("sdf", SdfRenderer);
    add!("msdf", MsdfRenderer);
    add!("signed-displacement-field", DisplacementFieldRenderer);
    add!("sdf-sat", SdfSatRenderer);
    add!("packed-sdf-sat", PackedSdfSatRenderer);
    add!("cubic-sdf", CubicSdfRenderer);
    add!("gradient-sdf", GradientSdfRenderer);
    add!("covariant-sdf", CovariantSdfRenderer);
    add!("unit-normal-sdf", UnitNormalSdfRenderer);
    add!("curvature-sdf", CurvatureSdfRenderer);
    add!("slug", SlugRenderer);
    add!("hybrid", HybridRenderer);
    add!("cell-axial", CellAxialRenderer);
    add!("adaptive", AdaptiveRenderer);
    add!("lod", LodRenderer);
    add!("mesh", MeshRenderer);
    add!("triangle-area", TriangleAreaRenderer);
    add!("direct-outline", DirectOutlineRenderer);
    add!("edge-flux", EdgeFluxRenderer);
    add!("event-flux", EventFluxRenderer);
    add!("half-edge-flux", HalfEdgeFluxRenderer);
    add!("packed-edge-flux", PackedEdgeFluxRenderer);
    add!("flux-bvh", FluxBvhRenderer);
    add!("compact-flux-bvh", CompactFluxBvhRenderer);
    add!("polygon-flux", PolygonFluxRenderer);
    add!("exact-strips", ExactAreaStripRenderer);
    add!("reference", ReferenceRenderer);
    add!("outline-bvh", BvhOutlineRenderer);
    add!("implicit-quadratic", ImplicitQuadraticRenderer);
    add!("implicit-quadrature", QuadratureImplicitRenderer);
    add!("strip-cells", StripCellRenderer);
    add!("scanline-strips", ScanlineStripRenderer);
    result
}

fn build_layout(font: &FontData, content: ContentCase) -> Layout {
    let workload = match content {
        ContentCase::Ascii => Workload {
            name: "Printable ASCII table",
            kind: WorkloadKind::LoremIpsum,
            runs: vec![TextRun {
                text: ascii_table_text(),
                px: 30.0,
            }],
        },
        ContentCase::MobyDick => Workload {
            name: "Moby-Dick pages",
            kind: WorkloadKind::LoremIpsum,
            runs: vec![TextRun {
                text: MOBY_DICK_EXCERPT.to_owned(),
                px: 20.0,
            }],
        },
        ContentCase::MultiSize => Workload {
            name: "Multi-size comparison",
            kind: WorkloadKind::SizeLadder,
            runs: [8.0, 10.0, 14.0, 20.0, 28.0, 40.0, 56.0, 80.0]
                .into_iter()
                .map(|px| TextRun {
                    text: format!("{px:>2.0} px — Sphinx 0123456789"),
                    px,
                })
                .collect(),
        },
    };
    LayoutEngine.layout(
        font,
        &workload,
        LayoutOptions {
            max_width: 720.0,
            ..LayoutOptions::default()
        },
    )
}

fn ascii_table_text() -> String {
    let mut table = String::from("PRINTABLE ASCII TABLE\n     0 1 2 3 4 5 6 7 8 9 A B C D E F\n");
    for row in 0x2_u8..=0x7 {
        table.push_str(&format!("0x{row:X}0 "));
        for column in 0x0_u8..=0xF {
            let code = row * 16 + column;
            if code == 0x20 {
                table.push_str("  ");
            } else if code <= 0x7E {
                table.push(char::from(code));
                table.push(' ');
            }
        }
        if row != 0x7 {
            table.push('\n');
        }
    }
    table
}

fn build_preparation_layout(font: &FontData) -> Layout {
    let mut workload = Workload::lorem(1, 46.0);
    workload.runs[0].text = format!("{}\n—·’“” Åßﬁ العربية 日本語", ascii_table_text());
    LayoutEngine.layout(
        font,
        &workload,
        LayoutOptions {
            max_width: 720.0,
            ..LayoutOptions::default()
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn build_scene(
    font: &FontData,
    layout: &Layout,
    content: ContentCase,
    view: ViewCase,
    modifiers: SceneModifiers,
    text_scale: f32,
    time: f32,
    light_background: bool,
) -> GlyphScene {
    let units = f32::from(font.summary().units_per_em);
    let extent = if content == ContentCase::MobyDick {
        layout.width.max(1.0)
    } else {
        layout.width.max(layout.height).max(1.0)
    };
    let world_per_pixel = 2.7 / extent;
    let center = [
        layout.width * 0.5,
        if content == ContentCase::MobyDick {
            layout.width * 0.55
        } else {
            layout.height * 0.5
        },
    ];
    let palette = [
        [0.35, 0.88, 1.0, 1.0],
        [1.0, 0.48, 0.38, 0.92],
        [0.74, 0.58, 1.0, 0.95],
        [1.0, 0.78, 0.34, 1.0],
    ];
    let global = match view {
        ViewCase::Perspective => multiply(
            rotation_y(38.0_f32.to_radians()),
            rotation_x(-24.0_f32.to_radians()),
        ),
        ViewCase::Front => identity(),
    };
    GlyphScene {
        glyphs: layout
            .glyphs
            .iter()
            .enumerate()
            .map(|(index, glyph)| {
                let overlap = if modifiers.overlap {
                    -((index % 7) as f32) * glyph.px * 0.08
                } else {
                    0.0
                };
                let x = (glyph.x + overlap - center[0]) * world_per_pixel * text_scale;
                let y = (center[1] - glyph.baseline_y) * world_per_pixel * text_scale;
                let mut z = 0.0;
                let mut local_rotation = identity();
                if modifiers.per_glyph_rotation {
                    local_rotation = rotation_z(((index % 5) as f32 - 2.0) * 0.055);
                }
                if modifiers.animated {
                    let phase = time * 1.7 + index as f32 * 0.23;
                    z = phase.sin() * 0.24;
                    local_rotation = multiply(
                        rotation_y(phase.sin() * 0.42),
                        rotation_z(phase.cos() * 0.12),
                    );
                }
                let glyph_scale = glyph.px / units * world_per_pixel * text_scale;
                let model = multiply(
                    global,
                    multiply(
                        translation(x, y, z),
                        multiply(local_rotation, uniform_scale(glyph_scale)),
                    ),
                );
                let mut color = if modifiers.coloured {
                    palette[index % palette.len()]
                } else if light_background {
                    [0.04, 0.04, 0.04, 1.0]
                } else {
                    [0.94, 0.94, 0.94, 1.0]
                };
                if modifiers.animated && modifiers.coloured {
                    color[3] = 0.72 + 0.28 * (time + index as f32 * 0.31).sin().abs();
                }
                SceneGlyph {
                    glyph_id: glyph.glyph_id,
                    model,
                    color,
                    order: index as u32,
                }
            })
            .collect(),
    }
}

fn perspective_camera(viewport: [u32; 2], navigation: ViewNavigation) -> Camera {
    let aspect = viewport[0].max(1) as f32 / viewport[1].max(1) as f32;
    let f = navigation.zoom / (45.0_f32.to_radians() * 0.5).tan();
    let near = 0.1;
    let far = 100.0;
    let mut view = identity();
    view[14] = -4.0;
    Camera {
        view,
        projection: [
            f / aspect,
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
            navigation.pan_ndc[0],
            navigation.pan_ndc[1],
            2.0 * far * near / (near - far),
            0.0,
        ],
    }
}

fn identity() -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn multiply(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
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

fn translation(x: f32, y: f32, z: f32) -> [f32; 16] {
    let mut result = identity();
    result[12] = x;
    result[13] = y;
    result[14] = z;
    result
}

fn uniform_scale(value: f32) -> [f32; 16] {
    let mut result = identity();
    result[0] = value;
    result[5] = value;
    result[10] = value;
    result
}

fn rotation_x(radians: f32) -> [f32; 16] {
    let (sin, cos) = radians.sin_cos();
    [
        1.0, 0.0, 0.0, 0.0, 0.0, cos, sin, 0.0, 0.0, -sin, cos, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn rotation_y(radians: f32) -> [f32; 16] {
    let (sin, cos) = radians.sin_cos();
    [
        cos, 0.0, -sin, 0.0, 0.0, 1.0, 0.0, 0.0, sin, 0.0, cos, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn rotation_z(radians: f32) -> [f32; 16] {
    let (sin, cos) = radians.sin_cos();
    [
        cos, sin, 0.0, 0.0, -sin, cos, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn font_path_from_args() -> Result<PathBuf> {
    let mut args = std::env::args_os().skip(1);
    if let Some(arg) = args.next() {
        if arg == "--font" {
            return args
                .next()
                .map(PathBuf::from)
                .context("--font requires a path");
        }
        bail!(
            "unknown argument {:?}; usage: text-render-lab [--font PATH]",
            arg
        );
    }
    DEFAULT_FONT_CANDIDATES
        .iter()
        .map(PathBuf::from)
        .find(|path| path.is_file())
        .context("no default TTF found; pass --font PATH")
}

unsafe fn create_scene_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        gl_shader::create_program(
            gl,
            "bench scene",
            &[
                gl_shader::ShaderSource::new(
                    glow::VERTEX_SHADER,
                    "vertex",
                    "app/shaders/scene.vert",
                    include_str!("../shaders/scene.vert"),
                ),
                gl_shader::ShaderSource::new(
                    glow::FRAGMENT_SHADER,
                    "fragment",
                    "app/shaders/scene.frag",
                    include_str!("../shaders/scene.frag"),
                ),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn technique_registry_is_lazy() {
        let registry = technique_registry();
        assert_eq!(registry.len(), 55);
        assert_eq!(registry.iter().filter(|entry| entry.visible).count(), 2);
        assert!(registry.iter().all(|entry| entry.renderer.is_none()));
    }

    #[test]
    fn technique_registry_matches_approach_directories() {
        let mut registered: Vec<_> = technique_registry()
            .into_iter()
            .map(|entry| entry.id.to_owned())
            .collect();
        registered.sort();
        let approaches = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../approaches");
        let mut directories: Vec<_> = std::fs::read_dir(approaches)
            .unwrap()
            .map(|entry| entry.unwrap())
            .filter(|entry| entry.file_type().unwrap().is_dir())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        directories.sort();
        assert_eq!(registered, directories);
    }

    #[test]
    fn html_catalog_and_benchmark_matrix_match_registry() {
        let registry_count = technique_registry().len();
        let html = include_str!("../../docs/approaches.html");
        assert!(html.contains(&format!(
            "<strong>{registry_count}</strong><span>rendering approaches</span>"
        )));
        let catalog = html
            .split_once("const techniques = [")
            .unwrap()
            .1
            .split_once("].map(")
            .unwrap()
            .0;
        assert_eq!(
            catalog.lines().filter(|line| line.contains("[\"")).count(),
            registry_count
        );
        let raw = html
            .split_once("const raw = `")
            .unwrap()
            .1
            .split_once("`;")
            .unwrap()
            .0;
        assert_eq!(
            raw.lines()
                .filter(|line| line.matches('|').count() == 5)
                .count(),
            registry_count * 6
        );
    }

    #[test]
    fn every_technique_has_a_multi_sentence_summary() {
        for technique in technique_registry() {
            assert!(
                technique.summary.matches('.').count() >= 2,
                "{}",
                technique.id
            );
        }
    }

    #[test]
    fn duration_average_uses_all_samples() {
        let average =
            average_duration([Duration::from_micros(100), Duration::from_micros(300)].into_iter());
        assert_eq!(average, Some(Duration::from_micros(200)));
    }

    #[test]
    fn invalidation_preserves_visibility_but_drops_cached_state() {
        let mut entry = technique_registry().remove(0);
        entry.visible = true;
        entry.font_prepare = Duration::from_millis(5);
        entry.scene_revision = 9;
        entry.invalidate();
        assert!(entry.visible);
        assert!(entry.renderer.is_none());
        assert_eq!(entry.font_prepare, Duration::ZERO);
        assert_eq!(entry.scene_revision, 0);
    }

    #[test]
    fn long_text_fixture_is_several_pages() {
        assert!(MOBY_DICK_EXCERPT.split_whitespace().count() > 1_000);
        assert!(MOBY_DICK_EXCERPT.starts_with("MOBY-DICK"));
    }

    #[test]
    fn ascii_content_contains_every_printable_character() {
        let table = ascii_table_text();
        for code in 0x21_u8..=0x7E {
            assert!(
                table.contains(char::from(code)),
                "missing ASCII 0x{code:02X}"
            );
        }
    }

    #[test]
    fn ascii_content_fits_as_an_eight_line_table() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../test-fonts/DejaVuSans.ttf");
        let font = FontData::load(path, 0).unwrap();
        let layout = build_layout(&font, ContentCase::Ascii);
        let mut baselines: Vec<_> = layout
            .glyphs
            .iter()
            .map(|glyph| glyph.baseline_y.to_bits())
            .collect();
        baselines.sort_unstable();
        baselines.dedup();
        assert_eq!(baselines.len(), 8);
        assert!(layout.glyphs.len() > 120);
        assert_eq!(layout.missing_glyphs, 0);
    }

    #[test]
    fn view_and_modifiers_reuse_the_same_content_layout() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../test-fonts/DejaVuSans.ttf");
        let font = FontData::load(path, 0).unwrap();
        let layout = build_layout(&font, ContentCase::Ascii);
        let front = build_scene(
            &font,
            &layout,
            ContentCase::Ascii,
            ViewCase::Front,
            SceneModifiers::default(),
            1.0,
            0.0,
            false,
        );
        let perspective = build_scene(
            &font,
            &layout,
            ContentCase::Ascii,
            ViewCase::Perspective,
            SceneModifiers {
                coloured: true,
                per_glyph_rotation: true,
                ..SceneModifiers::default()
            },
            1.0,
            0.0,
            false,
        );
        assert_eq!(front.glyphs.len(), perspective.glyphs.len());
        assert_ne!(front.glyphs[0].model, perspective.glyphs[0].model);
        assert_ne!(front.glyphs[0].color, perspective.glyphs[0].color);
    }
}
