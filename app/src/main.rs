use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};

use adaptive_renderer::AdaptiveRenderer;
use anyhow::{Context as _, Result, bail};
use bitmap_renderer::BitmapRenderer;
use coverage_pyramid_renderer::CoveragePyramidRenderer;
use cubic_sdf_renderer::CubicSdfRenderer;
use eframe::{egui, glow, glow::HasContext as _};
use gradient_sdf_renderer::GradientSdfRenderer;
use hybrid_renderer::HybridRenderer;
use implicit_quadratic_renderer::ImplicitQuadraticRenderer;
use lod_renderer::LodRenderer;
use mesh_renderer::MeshRenderer;
use projective_strip_renderer::ProjectiveStripRenderer;
use scanline_strip_renderer::ScanlineStripRenderer;
use sdf_renderer::SdfRenderer;
use sdf_sat_renderer::SdfSatRenderer;
use slug_renderer::SlugRenderer;
use summed_area_table_renderer::SummedAreaTableRenderer;
use text_render_core::{
    FontData, FrameMetrics, Layout, LayoutEngine, LayoutOptions, Workload, WorkloadKind,
};

const DEFAULT_FONT_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
];

fn main() -> Result<()> {
    let font_path = font_path_from_args()?;
    let font = FontData::load(&font_path, 0)?;
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Glow,
        multisampling: 8,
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

fn font_path_from_args() -> Result<PathBuf> {
    let mut args = std::env::args_os().skip(1);
    if let Some(arg) = args.next() {
        if arg == "--font" {
            let path = args
                .next()
                .map(PathBuf::from)
                .context("--font requires a path")?;
            if let Some(extra) = args.next() {
                bail!("unexpected argument {:?}", extra);
            }
            return Ok(path);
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

struct LabApp {
    gl: Arc<glow::Context>,
    gl_summary: String,
    font_path: PathBuf,
    font: FontData,
    workload_index: usize,
    workloads: [Workload; 4],
    layout: Layout,
    layout_micros: u128,
    scale: f32,
    visible_renderers: [bool; 15],
    font_status: Option<String>,
    bitmap: Arc<Mutex<BitmapRenderer>>,
    bitmap_metrics: Arc<Mutex<FrameMetrics>>,
    pyramid: Arc<Mutex<CoveragePyramidRenderer>>,
    pyramid_metrics: Arc<Mutex<FrameMetrics>>,
    mesh: Arc<Mutex<MeshRenderer>>,
    mesh_metrics: Arc<Mutex<FrameMetrics>>,
    implicit: Arc<Mutex<ImplicitQuadraticRenderer>>,
    implicit_metrics: Arc<Mutex<FrameMetrics>>,
    scanline_strips: Arc<Mutex<ScanlineStripRenderer>>,
    scanline_strips_metrics: Arc<Mutex<FrameMetrics>>,
    projective_strips: Arc<Mutex<ProjectiveStripRenderer>>,
    projective_strips_metrics: Arc<Mutex<FrameMetrics>>,
    summed_area_table: Arc<Mutex<SummedAreaTableRenderer>>,
    sat_metrics: Arc<Mutex<FrameMetrics>>,
    sdf: Arc<Mutex<SdfRenderer>>,
    sdf_metrics: Arc<Mutex<FrameMetrics>>,
    sdf_sat: Arc<Mutex<SdfSatRenderer>>,
    sdf_sat_metrics: Arc<Mutex<FrameMetrics>>,
    cubic_sdf: Arc<Mutex<CubicSdfRenderer>>,
    cubic_sdf_metrics: Arc<Mutex<FrameMetrics>>,
    gradient_sdf: Arc<Mutex<GradientSdfRenderer>>,
    gradient_sdf_metrics: Arc<Mutex<FrameMetrics>>,
    slug: Arc<Mutex<SlugRenderer>>,
    slug_metrics: Arc<Mutex<FrameMetrics>>,
    hybrid: Arc<Mutex<HybridRenderer>>,
    hybrid_metrics: Arc<Mutex<FrameMetrics>>,
    adaptive: Arc<Mutex<AdaptiveRenderer>>,
    adaptive_metrics: Arc<Mutex<FrameMetrics>>,
    lod: Arc<Mutex<LodRenderer>>,
    lod_metrics: Arc<Mutex<FrameMetrics>>,
}

impl LabApp {
    fn new(
        creation: &eframe::CreationContext<'_>,
        font_path: PathBuf,
        font: FontData,
    ) -> Result<Self> {
        let gl = creation
            .gl
            .clone()
            .expect("eframe was explicitly configured for glow");
        let gl_summary = unsafe {
            format!(
                "{} · {} · GLSL {}",
                gl.get_parameter_string(glow::RENDERER),
                gl.get_parameter_string(glow::VERSION),
                gl.get_parameter_string(glow::SHADING_LANGUAGE_VERSION)
            )
        };
        let workloads = [
            Workload::size_ladder(),
            Workload::lorem(40, 16.0),
            Workload::rotation_test(),
            Workload::perspective_test(),
        ];
        let (layout, layout_micros) = build_layout(&font, &workloads[0]);
        let bitmap = Arc::new(Mutex::new(BitmapRenderer::new(gl.clone(), &font, &layout)?));
        let pyramid = Arc::new(Mutex::new(CoveragePyramidRenderer::new(
            gl.clone(),
            &font,
            &layout,
        )?));
        let mesh = Arc::new(Mutex::new(MeshRenderer::new(gl.clone(), &font, &layout)?));
        let implicit = Arc::new(Mutex::new(ImplicitQuadraticRenderer::new(
            gl.clone(),
            &font,
            &layout,
        )?));
        let scanline_strips = Arc::new(Mutex::new(ScanlineStripRenderer::new(
            gl.clone(),
            &font,
            &layout,
        )?));
        let projective_strips = Arc::new(Mutex::new(ProjectiveStripRenderer::new(
            gl.clone(),
            &font,
            &layout,
        )?));
        let summed_area_table = Arc::new(Mutex::new(SummedAreaTableRenderer::new(
            gl.clone(),
            &font,
            &layout,
        )?));
        let sdf = Arc::new(Mutex::new(SdfRenderer::new(gl.clone(), &font, &layout)?));
        let sdf_sat = Arc::new(Mutex::new(SdfSatRenderer::new(gl.clone(), &font, &layout)?));
        let cubic_sdf = Arc::new(Mutex::new(CubicSdfRenderer::new(
            gl.clone(),
            &font,
            &layout,
        )?));
        let gradient_sdf = Arc::new(Mutex::new(GradientSdfRenderer::new(
            gl.clone(),
            &font,
            &layout,
        )?));
        let slug = Arc::new(Mutex::new(SlugRenderer::new(gl.clone(), &font, &layout)?));
        let hybrid = Arc::new(Mutex::new(HybridRenderer::new(gl.clone(), &font, &layout)?));
        let adaptive = Arc::new(Mutex::new(AdaptiveRenderer::new(
            gl.clone(),
            &font,
            &layout,
        )?));
        let lod = Arc::new(Mutex::new(LodRenderer::new(gl.clone(), &font, &layout)?));
        Ok(Self {
            gl,
            gl_summary,
            font_path,
            font,
            workload_index: 0,
            workloads,
            layout,
            layout_micros,
            scale: 1.0,
            // The analytic renderers are valuable comparisons, but pathological
            // outlines can make them too expensive to enable by default.
            visible_renderers: [
                true, true, false, false, false, true, false, false, false, false, false, false,
                false, true, false,
            ],
            font_status: None,
            bitmap,
            bitmap_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            pyramid,
            pyramid_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            mesh,
            mesh_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            implicit,
            implicit_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            scanline_strips,
            scanline_strips_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            projective_strips,
            projective_strips_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            summed_area_table,
            sat_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            sdf,
            sdf_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            sdf_sat,
            sdf_sat_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            cubic_sdf,
            cubic_sdf_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            gradient_sdf,
            gradient_sdf_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            slug,
            slug_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            hybrid,
            hybrid_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            adaptive,
            adaptive_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
            lod,
            lod_metrics: Arc::new(Mutex::new(FrameMetrics::default())),
        })
    }

    fn select_workload(&mut self, index: usize) {
        if self.workload_index != index {
            self.workload_index = index;
            if index >= 2 {
                self.visible_renderers.fill(false);
                self.visible_renderers[14] = true;
            }
            self.rebuild_layout();
        }
    }

    fn rebuild_layout(&mut self) {
        let workload = self.workloads[self.workload_index].scaled(self.scale);
        (self.layout, self.layout_micros) = build_layout(&self.font, &workload);
        self.bitmap
            .lock()
            .expect("bitmap renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.pyramid
            .lock()
            .expect("coverage pyramid renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.mesh
            .lock()
            .expect("mesh renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.implicit
            .lock()
            .expect("implicit-quadratic renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.scanline_strips
            .lock()
            .expect("scanline-strip renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.projective_strips
            .lock()
            .expect("projective-strip renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.summed_area_table
            .lock()
            .expect("Summed Area Table renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.sdf
            .lock()
            .expect("SDF renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.sdf_sat
            .lock()
            .expect("combined SDF/SAT renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.cubic_sdf
            .lock()
            .expect("cubic SDF renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.gradient_sdf
            .lock()
            .expect("gradient SDF renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.slug
            .lock()
            .expect("Slug renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.hybrid
            .lock()
            .expect("hybrid renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.adaptive
            .lock()
            .expect("adaptive renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
        self.lod
            .lock()
            .expect("LOD renderer lock poisoned")
            .prepare(&self.font, &self.layout)
            .expect("validated font should remain renderable");
    }

    fn load_font(&mut self, path: PathBuf) -> Result<()> {
        let font = FontData::load(&path, 0)?;
        let workload = self.workloads[self.workload_index].scaled(self.scale);
        let (layout, layout_micros) = build_layout(&font, &workload);
        let bitmap = BitmapRenderer::new(self.gl.clone(), &font, &layout)?;
        let pyramid = CoveragePyramidRenderer::new(self.gl.clone(), &font, &layout)?;
        let mesh = MeshRenderer::new(self.gl.clone(), &font, &layout)?;
        let implicit = ImplicitQuadraticRenderer::new(self.gl.clone(), &font, &layout)?;
        let scanline_strips = ScanlineStripRenderer::new(self.gl.clone(), &font, &layout)?;
        let projective_strips = ProjectiveStripRenderer::new(self.gl.clone(), &font, &layout)?;
        let summed_area_table = SummedAreaTableRenderer::new(self.gl.clone(), &font, &layout)?;
        let sdf = SdfRenderer::new(self.gl.clone(), &font, &layout)?;
        let sdf_sat = SdfSatRenderer::new(self.gl.clone(), &font, &layout)?;
        let cubic_sdf = CubicSdfRenderer::new(self.gl.clone(), &font, &layout)?;
        let gradient_sdf = GradientSdfRenderer::new(self.gl.clone(), &font, &layout)?;
        let slug = SlugRenderer::new(self.gl.clone(), &font, &layout)?;
        let hybrid = HybridRenderer::new(self.gl.clone(), &font, &layout)?;
        let adaptive = AdaptiveRenderer::new(self.gl.clone(), &font, &layout)?;
        let lod = LodRenderer::new(self.gl.clone(), &font, &layout)?;
        self.font_path = path;
        self.font = font;
        self.layout = layout;
        self.layout_micros = layout_micros;
        self.bitmap = Arc::new(Mutex::new(bitmap));
        self.pyramid = Arc::new(Mutex::new(pyramid));
        self.mesh = Arc::new(Mutex::new(mesh));
        self.implicit = Arc::new(Mutex::new(implicit));
        self.scanline_strips = Arc::new(Mutex::new(scanline_strips));
        self.projective_strips = Arc::new(Mutex::new(projective_strips));
        self.summed_area_table = Arc::new(Mutex::new(summed_area_table));
        self.sdf = Arc::new(Mutex::new(sdf));
        self.sdf_sat = Arc::new(Mutex::new(sdf_sat));
        self.cubic_sdf = Arc::new(Mutex::new(cubic_sdf));
        self.gradient_sdf = Arc::new(Mutex::new(gradient_sdf));
        self.slug = Arc::new(Mutex::new(slug));
        self.hybrid = Arc::new(Mutex::new(hybrid));
        self.adaptive = Arc::new(Mutex::new(adaptive));
        self.lod = Arc::new(Mutex::new(lod));
        self.bitmap_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.pyramid_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.mesh_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.implicit_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.scanline_strips_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.projective_strips_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.sat_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.sdf_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.sdf_sat_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.cubic_sdf_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.gradient_sdf_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.slug_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.hybrid_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.adaptive_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        self.lod_metrics = Arc::new(Mutex::new(FrameMetrics::default()));
        Ok(())
    }
}

fn build_layout(font: &FontData, workload: &Workload) -> (Layout, u128) {
    let started = Instant::now();
    let options = match workload.kind {
        WorkloadKind::Rotation2D | WorkloadKind::Perspective3D => LayoutOptions {
            max_width: 560.0,
            ..LayoutOptions::default()
        },
        _ => LayoutOptions::default(),
    };
    let layout = LayoutEngine.layout(font, workload, options);
    (layout, started.elapsed().as_micros())
}

impl eframe::App for LabApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let dropped_paths: Vec<PathBuf> = ui.ctx().input(|input| {
            input
                .raw
                .dropped_files
                .iter()
                .filter_map(|file| file.path.clone())
                .collect()
        });
        for path in dropped_paths {
            self.font_status = Some(match self.load_font(path.clone()) {
                Ok(()) => format!("Loaded {}", path.display()),
                Err(error) => format!("Could not load {}: {error:#}", path.display()),
            });
        }
        ui.heading("GPU Text Rendering Lab");
        ui.label(&self.gl_summary);
        ui.separator();
        egui::Panel::left("controls_sidebar")
            .resizable(true)
            .default_size(230.0)
            .size_range(190.0..=300.0)
            .show(ui, |ui| {
                ui.heading("Workload");
                for index in 0..self.workloads.len() {
                    let selected = self.workload_index == index;
                    let name = self.workloads[index].name;
                    if ui.selectable_label(selected, name).clicked() {
                        self.select_workload(index);
                    }
                }
                let previous_scale = self.scale;
                ui.add(
                    egui::Slider::new(&mut self.scale, 0.25..=4.0)
                        .logarithmic(true)
                        .text("scale"),
                );
                if self.scale != previous_scale {
                    self.rebuild_layout();
                }
                ui.label(format!("Size range × {:.2}", self.scale));
                ui.separator();
                ui.heading("Font");
                ui.label(&self.font.summary().family);
                ui.small(self.font_path.display().to_string());
                ui.label(format!("{} glyphs", self.font.summary().glyph_count));
                ui.label(format!("{} KiB source", self.font.source_bytes() / 1024));
                ui.small("Drop a TTF file onto the window to replace it");
                if let Some(status) = &self.font_status {
                    ui.small(status);
                }
                ui.separator();
                ui.heading("Visible renderers");
                ui.checkbox(&mut self.visible_renderers[0], "Bitmap");
                ui.checkbox(&mut self.visible_renderers[1], "SDF");
                ui.checkbox(&mut self.visible_renderers[12], "SDF + SAT");
                ui.checkbox(&mut self.visible_renderers[10], "Cubic SDF");
                ui.checkbox(&mut self.visible_renderers[2], "Slug bands");
                ui.checkbox(&mut self.visible_renderers[3], "Cell-seeded");
                ui.checkbox(&mut self.visible_renderers[4], "Adaptive bands");
                ui.checkbox(&mut self.visible_renderers[5], "Scale-aware LOD");
                ui.checkbox(&mut self.visible_renderers[6], "Gradient SDF");
                ui.checkbox(&mut self.visible_renderers[7], "Coverage pyramid");
                ui.checkbox(&mut self.visible_renderers[8], "Tessellated mesh");
                ui.checkbox(&mut self.visible_renderers[11], "Implicit quadratics");
                ui.checkbox(&mut self.visible_renderers[13], "Scanline strips");
                ui.checkbox(&mut self.visible_renderers[14], "3D projective strips");
                ui.checkbox(&mut self.visible_renderers[9], "Summed Area Table");
                ui.separator();
                ui.heading("Current input");
                ui.label(format!("{} glyph instances", self.layout.glyphs.len()));
                ui.label(format!("{} missing mappings", self.layout.missing_glyphs));
                ui.label(format!("{} µs CPU layout", self.layout_micros));
            });
        egui::CentralPanel::default().show(ui, |ui| {
            let visible_count = self
                .visible_renderers
                .iter()
                .filter(|visible| **visible)
                .count();
            if visible_count == 0 {
                ui.centered_and_justified(|ui| ui.label("Select a renderer to compare"));
            } else {
                ui.columns(visible_count, |renderers| {
                    let mut column = 0;
                    if self.visible_renderers[0] {
                        renderer_panel(
                            &mut renderers[column],
                            "Bitmap atlas",
                            BitmapRenderer::info().description,
                            self.bitmap.clone(),
                            self.bitmap_metrics.clone(),
                            None,
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[7] {
                        renderer_panel(
                            &mut renderers[column],
                            "Coverage pyramid",
                            CoveragePyramidRenderer::info().description,
                            self.pyramid.clone(),
                            self.pyramid_metrics.clone(),
                            None,
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[8] {
                        renderer_panel(
                            &mut renderers[column],
                            "Tessellated mesh",
                            MeshRenderer::info().description,
                            self.mesh.clone(),
                            self.mesh_metrics.clone(),
                            None,
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[11] {
                        renderer_panel(
                            &mut renderers[column],
                            "Implicit quadratics",
                            ImplicitQuadraticRenderer::info().description,
                            self.implicit.clone(),
                            self.implicit_metrics.clone(),
                            None,
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[13] {
                        renderer_panel(
                            &mut renderers[column],
                            "Scanline strips",
                            ScanlineStripRenderer::info().description,
                            self.scanline_strips.clone(),
                            self.scanline_strips_metrics.clone(),
                            None,
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[14] {
                        renderer_panel(
                            &mut renderers[column],
                            "3D projective strips",
                            ProjectiveStripRenderer::info().description,
                            self.projective_strips.clone(),
                            self.projective_strips_metrics.clone(),
                            Some("one instanced quad per glyph · model/view/projection".to_owned()),
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[9] {
                        renderer_panel(
                            &mut renderers[column],
                            "Summed Area Table",
                            SummedAreaTableRenderer::info().description,
                            self.summed_area_table.clone(),
                            self.sat_metrics.clone(),
                            None,
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[1] {
                        renderer_panel(
                            &mut renderers[column],
                            "SDF atlas",
                            SdfRenderer::info().description,
                            self.sdf.clone(),
                            self.sdf_metrics.clone(),
                            None,
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[12] {
                        renderer_panel(
                            &mut renderers[column],
                            "SDF + SAT atlas",
                            SdfSatRenderer::info().description,
                            self.sdf_sat.clone(),
                            self.sdf_sat_metrics.clone(),
                            None,
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[10] {
                        renderer_panel(
                            &mut renderers[column],
                            "Cubic SDF",
                            CubicSdfRenderer::info().description,
                            self.cubic_sdf.clone(),
                            self.cubic_sdf_metrics.clone(),
                            None,
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[2] {
                        renderer_panel(
                            &mut renderers[column],
                            "Slug bands",
                            SlugRenderer::info().description,
                            self.slug.clone(),
                            self.slug_metrics.clone(),
                            None,
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[3] {
                        let stats = self
                            .hybrid
                            .lock()
                            .expect("hybrid renderer lock poisoned")
                            .acceleration_stats();
                        renderer_panel(
                            &mut renderers[column],
                            "Cell-seeded analytic",
                            HybridRenderer::info().description,
                            self.hybrid.clone(),
                            self.hybrid_metrics.clone(),
                            Some(format!(
                                "{:.1} avg / {} max local curves",
                                stats.average_candidates, stats.max_candidates
                            )),
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[4] {
                        let stats = self
                            .adaptive
                            .lock()
                            .expect("adaptive renderer lock poisoned")
                            .acceleration_stats();
                        renderer_panel(
                            &mut renderers[column],
                            "Adaptive bands",
                            AdaptiveRenderer::info().description,
                            self.adaptive.clone(),
                            self.adaptive_metrics.clone(),
                            Some(format!(
                                "{:.1} avg / {} max curves · {}–{} bands",
                                stats.average_band_curves,
                                stats.maximum_band_curves,
                                stats.minimum_axis_bands,
                                stats.maximum_axis_bands
                            )),
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[5] {
                        let stats = self.lod.lock().expect("LOD renderer lock poisoned").stats();
                        renderer_panel(
                            &mut renderers[column],
                            "Scale-aware LOD",
                            LodRenderer::info().description,
                            self.lod.clone(),
                            self.lod_metrics.clone(),
                            Some(format!(
                                "{} tiny analytic · {} SDF · {} large analytic",
                                stats.small_analytic_instances,
                                stats.sdf_instances,
                                stats.large_analytic_instances
                            )),
                            |renderer, viewport| renderer.render(viewport),
                        );
                        column += 1;
                    }
                    if self.visible_renderers[6] {
                        renderer_panel(
                            &mut renderers[column],
                            "Gradient SDF",
                            GradientSdfRenderer::info().description,
                            self.gradient_sdf.clone(),
                            self.gradient_sdf_metrics.clone(),
                            None,
                            |renderer, viewport| renderer.render(viewport),
                        );
                    }
                });
            }
        });
    }
}

fn gpu_time_label(metrics: &FrameMetrics) -> String {
    metrics.gpu_elapsed.map_or_else(
        || "GPU timing: warming up".to_owned(),
        |elapsed| format!("{:.3} ms GPU", elapsed.as_secs_f64() * 1000.0),
    )
}

fn renderer_panel<R, F>(
    ui: &mut egui::Ui,
    title: &str,
    description: &str,
    renderer: Arc<Mutex<R>>,
    metrics: Arc<Mutex<FrameMetrics>>,
    detail: Option<String>,
    render: F,
) where
    R: Send + 'static,
    F: Fn(&R, [f32; 2]) -> FrameMetrics + Send + Sync + 'static,
{
    ui.heading(title).on_hover_text(description);
    ui.add_space(8.0);
    let footer_height = if detail.is_some() { 116.0 } else { 82.0 };
    let size = egui::vec2(
        ui.available_width().max(1.0),
        (ui.available_height() - footer_height).max(1.0),
    );
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    ui.painter()
        .rect_filled(rect, 2.0, egui::Color32::from_gray(24));
    let callback_metrics = metrics.clone();
    ui.painter().add(egui::PaintCallback {
        rect,
        callback: Arc::new(egui_glow::CallbackFn::new(move |info, _painter| {
            let measured = render(
                &renderer.lock().expect("renderer lock poisoned"),
                [info.viewport.width(), info.viewport.height()],
            );
            *callback_metrics
                .lock()
                .expect("renderer metrics lock poisoned") = measured;
        })),
    });
    ui.separator();
    let measured = metrics
        .lock()
        .expect("renderer metrics lock poisoned")
        .clone();
    ui.small(gpu_time_label(&measured));
    ui.small(format!(
        "{:.3} ms CPU · {} KiB VRAM",
        measured.cpu_submit.as_secs_f64() * 1000.0,
        measured.gpu_bytes / 1024
    ));
    ui.small(format!(
        "{} quads · {} draw{} · {} tris",
        measured.glyphs,
        measured.draw_calls,
        if measured.draw_calls == 1 { "" } else { "s" },
        measured.triangles
    ));
    if let Some(detail) = detail {
        ui.small(detail);
    }
}
