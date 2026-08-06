//! Sparse analytic Haar/scaling hierarchy for glyph interior energy.

use std::{
    collections::{HashMap, HashSet},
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

const MAX_DEPTH: u32 = 8;
const NODE_TEXTURE_WIDTH: usize = 2048;
const INDEX_BITS: u32 = 21;
const INDEX_MASK: u32 = (1 << INDEX_BITS) - 1;
const COVERAGE_SHIFT: u32 = INDEX_BITS;
const COVERAGE_MASK: u32 = (1 << 10) - 1;
const LEAF_BIT: u32 = 1 << 31;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct Node {
    children: [u32; 4],
}

#[derive(Clone, Copy, Debug)]
struct GlyphTree {
    rect: [f32; 4],
    root: u32,
    root_coverage: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    rect: [f32; 4],
    tree: [f32; 4],
    model: [f32; 16],
    color: [f32; 4],
}

pub struct AnalyticHaarRenderer {
    gl: Arc<glow::Context>,
    program: glow::Program,
    vao: glow::VertexArray,
    instance_buffer: glow::Buffer,
    node_texture: glow::Texture,
    nodes: Vec<Node>,
    glyphs: HashMap<u16, GlyphTree>,
    built_glyphs: HashSet<u16>,
    instances: Vec<Instance>,
    units_per_em: f32,
    node_texture_bytes: usize,
    ledger: ResourceLedger,
    prepare_micros: u128,
    timer: Mutex<GpuTimer>,
}

impl AnalyticHaarRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Self::new_with_integrated_query(gl, font, layout, false)
    }

    fn new_with_integrated_query(
        gl: Arc<glow::Context>,
        font: &FontData,
        layout: &Layout,
        integrated_query: bool,
    ) -> Result<Self> {
        let (program, vao, instance_buffer, node_texture) = unsafe {
            let program = create_program(&gl, integrated_query)?;
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let instance_buffer = gl.create_buffer().map_err(anyhow::Error::msg)?;
            let node_texture = gl.create_texture().map_err(anyhow::Error::msg)?;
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
            gl.bind_texture(glow::TEXTURE_2D, Some(node_texture));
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
            (program, vao, instance_buffer, node_texture)
        };
        let mut renderer = Self {
            timer: Mutex::new(GpuTimer::new(gl.clone())),
            gl,
            program,
            vao,
            instance_buffer,
            node_texture,
            nodes: Vec::new(),
            glyphs: HashMap::new(),
            built_glyphs: HashSet::new(),
            instances: Vec::new(),
            units_per_em: f32::from(font.summary().units_per_em),
            node_texture_bytes: 0,
            ledger: ResourceLedger::default(),
            prepare_micros: 0,
        };
        renderer.prepare(font, layout)?;
        Ok(renderer)
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Analytic Haar tree",
            description: "Sparse analytic area hierarchy; boundary-only refinement",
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
            let padding = f64::from(font.summary().units_per_em) * 0.02;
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
                let root_coverage = coverage_in_rect(&area, rect);
                let root = build_node(&area, rect, 0, &mut self.nodes)?;
                self.glyphs.insert(
                    glyph_id,
                    GlyphTree {
                        rect: [
                            rect[0] as f32,
                            rect[1] as f32,
                            (rect[2] - rect[0]) as f32,
                            (rect[3] - rect[1]) as f32,
                        ],
                        root,
                        root_coverage,
                    },
                );
            }
            self.upload_nodes();
        }
        self.units_per_em = f32::from(font.summary().units_per_em);
        self.update_scene(&layout_scene(font, layout));
        self.prepare_micros = started.elapsed().as_micros();
        Ok(())
    }

    fn upload_nodes(&mut self) {
        let texel_count = self.nodes.len().max(1);
        let width = texel_count.min(NODE_TEXTURE_WIDTH);
        let height = texel_count.div_ceil(width);
        let mut data = vec![Node::default(); width * height];
        data[..self.nodes.len()].copy_from_slice(&self.nodes);
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.node_texture));
            self.gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA32UI as i32,
                width as i32,
                height as i32,
                0,
                glow::RGBA_INTEGER,
                glow::UNSIGNED_INT,
                PixelUnpackData::Slice(Some(bytemuck::cast_slice(&data))),
            );
        }
        self.node_texture_bytes = data.len() * size_of::<Node>();
    }

    pub fn update_scene(&mut self, scene: &GlyphScene) {
        let started = Instant::now();
        self.instances.clear();
        self.instances.reserve(scene.glyphs.len());
        for glyph in &scene.glyphs {
            let Some(tree) = self.glyphs.get(&glyph.glyph_id) else {
                continue;
            };
            self.instances.push(Instance {
                rect: tree.rect,
                tree: [tree.root as f32, tree.root_coverage, MAX_DEPTH as f32, 0.0],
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
            "analytic Haar nodes",
            self.node_texture_bytes,
        );
        self.ledger.set(
            ResourceKind::VertexBuffer,
            "analytic Haar instances",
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
                .bind_texture(glow::TEXTURE_2D, Some(self.node_texture));
            if let Some(location) = self.gl.get_uniform_location(self.program, "u_nodes") {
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

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

impl Renderer for AnalyticHaarRenderer {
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

impl Drop for AnalyticHaarRenderer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.instance_buffer);
            self.gl.delete_texture(self.node_texture);
        }
    }
}

/// Exact rectangle-energy traversal over the same sparse analytic tree.
pub struct IntegratedAreaTreeRenderer(AnalyticHaarRenderer);

impl IntegratedAreaTreeRenderer {
    pub fn new(gl: Arc<glow::Context>, font: &FontData, layout: &Layout) -> Result<Self> {
        Ok(Self(AnalyticHaarRenderer::new_with_integrated_query(
            gl, font, layout, true,
        )?))
    }

    pub fn info() -> RendererInfo {
        RendererInfo {
            name: "Integrated area tree",
            description: "Sparse analytic energy tree; direct pixel-footprint traversal",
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

    pub fn node_count(&self) -> usize {
        self.0.node_count()
    }
}

impl Renderer for IntegratedAreaTreeRenderer {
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

fn coverage_in_rect(area: &GlyphArea, rect: [f64; 4]) -> f32 {
    let rect_area = (rect[2] - rect[0]) * (rect[3] - rect[1]);
    if rect_area <= 0.0 {
        return 0.0;
    }
    (area.covered_area(rect) / rect_area).clamp(0.0, 1.0) as f32
}

fn child_rect(rect: [f64; 4], quadrant: usize) -> [f64; 4] {
    let middle_x = 0.5 * (rect[0] + rect[2]);
    let middle_y = 0.5 * (rect[1] + rect[3]);
    let right = quadrant & 1 != 0;
    let top = quadrant & 2 != 0;
    [
        if right { middle_x } else { rect[0] },
        if top { middle_y } else { rect[1] },
        if right { rect[2] } else { middle_x },
        if top { rect[3] } else { middle_y },
    ]
}

fn encode_child(coverage: f32, child: Option<u32>) -> u32 {
    let quantized = (coverage.clamp(0.0, 1.0) * COVERAGE_MASK as f32).round() as u32;
    let mut code = quantized << COVERAGE_SHIFT;
    if let Some(index) = child {
        code |= index & INDEX_MASK;
    } else {
        code |= LEAF_BIT;
    }
    code
}

#[cfg(test)]
fn decode_coverage(code: u32) -> f32 {
    ((code >> COVERAGE_SHIFT) & COVERAGE_MASK) as f32 / COVERAGE_MASK as f32
}

fn build_node(area: &GlyphArea, rect: [f64; 4], depth: u32, nodes: &mut Vec<Node>) -> Result<u32> {
    if nodes.len() > INDEX_MASK as usize {
        bail!("analytic Haar tree exceeded its {}-node index", INDEX_MASK);
    }
    let index = nodes.len() as u32;
    nodes.push(Node::default());
    let mut children = [0; 4];
    for (quadrant, code) in children.iter_mut().enumerate() {
        let child_bounds = child_rect(rect, quadrant);
        let coverage = coverage_in_rect(area, child_bounds);
        let partial = coverage > 1.0e-7 && coverage < 1.0 - 1.0e-7;
        let child = if partial && depth + 1 < MAX_DEPTH {
            Some(build_node(area, child_bounds, depth + 1, nodes)?)
        } else {
            None
        };
        *code = encode_child(coverage, child);
    }
    nodes[index as usize] = Node { children };
    Ok(index)
}

unsafe fn create_program(gl: &glow::Context, integrated_query: bool) -> Result<glow::Program> {
    const VERTEX: &str = r#"#version 330 core
layout(location=0) in vec4 i_rect;
layout(location=1) in vec4 i_tree;
layout(location=2) in vec4 i_model0;
layout(location=3) in vec4 i_model1;
layout(location=4) in vec4 i_model2;
layout(location=5) in vec4 i_model3;
layout(location=6) in vec4 i_color;
uniform mat4 u_view;
uniform mat4 u_projection;
out vec2 v_uv;
out vec4 v_color;
flat out uint v_root;
flat out float v_root_coverage;
const vec2 CORNERS[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
void main(){
    vec2 corner=CORNERS[gl_VertexID];
    vec2 p=i_rect.xy+corner*i_rect.zw;
    mat4 model=mat4(i_model0,i_model1,i_model2,i_model3);
    gl_Position=u_projection*u_view*model*vec4(p,0.0,1.0);
    v_uv=corner;v_color=i_color;v_root=uint(i_tree.x+0.5);v_root_coverage=i_tree.y;
}"#;
    const FRAGMENT_SOURCE: &str = r#"#version 330 core
uniform usampler2D u_nodes;
in vec2 v_uv;
in vec4 v_color;
flat in uint v_root;
flat in float v_root_coverage;
out vec4 color;
const uint INDEX_MASK=(1u<<21u)-1u;
const uint COVERAGE_MASK=(1u<<10u)-1u;
const uint LEAF_BIT=1u<<31u;
uvec4 loadNode(uint index){uint width=uint(textureSize(u_nodes,0).x);return texelFetch(u_nodes,ivec2(index%width,index/width),0);}
uint selectChild(uvec4 node,uint quadrant){return quadrant==0u?node.x:(quadrant==1u?node.y:(quadrant==2u?node.z:node.w));}
float coverageOf(uint code){return float((code>>21u)&COVERAGE_MASK)/float(COVERAGE_MASK);}
float treeCell(vec2 uv,int targetDepth){
    if(any(lessThan(uv,vec2(0.0)))||any(greaterThanEqual(uv,vec2(1.0))))return 0.0;
    if(targetDepth<=0)return v_root_coverage;
    uint nodeIndex=v_root;vec2 p=uv;
    for(int depth=0;depth<8;depth++){
        uvec2 quadrantBits=uvec2(p.x>=0.5?1u:0u,p.y>=0.5?1u:0u);
        uint code=selectChild(loadNode(nodeIndex),quadrantBits.x+2u*quadrantBits.y);
        float coverage=coverageOf(code);
        if(depth+1>=targetDepth||(code&LEAF_BIT)!=0u)return coverage;
        nodeIndex=code&INDEX_MASK;p=fract(p*2.0);
    }
    return 0.0;
}
float filteredLevel(vec2 uv,int level){
    float scale=exp2(float(level));vec2 coordinate=uv*scale-vec2(0.5),base=floor(coordinate),f=fract(coordinate);
    float a=treeCell((base+vec2(0.5,0.5))/scale,level);
    float b=treeCell((base+vec2(1.5,0.5))/scale,level);
    float c=treeCell((base+vec2(0.5,1.5))/scale,level);
    float d=treeCell((base+vec2(1.5,1.5))/scale,level);
    return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
}
float intersectionArea(vec4 a,vec4 b){
    vec2 extent=max(min(a.zw,b.zw)-max(a.xy,b.xy),vec2(0.0));return extent.x*extent.y;
}
float integratedTree(vec2 center,vec2 footprint){
    vec4 query=vec4(center-0.5*footprint,center+0.5*footprint);
    float queryArea=max(footprint.x*footprint.y,1e-12),sum=0.0;
    uint nodeStack[32];vec4 boundsStack[32];int stackSize=1;
    nodeStack[0]=v_root;boundsStack[0]=vec4(0.0,0.0,1.0,1.0);
    for(int visit=0;visit<96;visit++){
        if(stackSize<=0)break;
        stackSize--;uint nodeIndex=nodeStack[stackSize];vec4 bounds=boundsStack[stackSize];
        vec2 middle=0.5*(bounds.xy+bounds.zw);uvec4 node=loadNode(nodeIndex);
        for(int quadrant=0;quadrant<4;quadrant++){
            bool right=(quadrant&1)!=0,top=(quadrant&2)!=0;
            vec4 childBounds=vec4(right?middle.x:bounds.x,top?middle.y:bounds.y,right?bounds.z:middle.x,top?bounds.w:middle.y);
            float overlap=intersectionArea(query,childBounds);if(overlap<=0.0)continue;
            uint code=selectChild(node,uint(quadrant));float coverage=coverageOf(code);
            vec2 childExtent=childBounds.zw-childBounds.xy;float childArea=childExtent.x*childExtent.y;
            bool contained=overlap>=childArea-1e-10,leaf=(code&LEAF_BIT)!=0u;
            bool subpixel=all(lessThanEqual(childExtent,footprint*0.5));
            if(contained||leaf||subpixel||stackSize>=31||visit>=95)sum+=coverage*overlap;
            else{nodeStack[stackSize]=code&INDEX_MASK;boundsStack[stackSize]=childBounds;stackSize++;}
        }
    }
    return clamp(sum/queryArea,0.0,1.0);
}
void main(){
    vec2 footprint=abs(dFdx(v_uv))+abs(dFdy(v_uv));
#ifdef INTEGRATED_QUERY
    float alpha=integratedTree(v_uv,footprint)*v_color.a;
#else
    float level=clamp(-log2(max(max(footprint.x,footprint.y),1e-8))+1.0,0.0,8.0);
    int coarse=int(floor(level)),fine=min(coarse+1,8);
    float alpha=mix(filteredLevel(v_uv,coarse),filteredLevel(v_uv,fine),fract(level))*v_color.a;
#endif
    color=vec4(v_color.rgb*alpha,alpha);
}"#;
    unsafe {
        let fragment = if integrated_query {
            FRAGMENT_SOURCE.replacen(
                "#version 330 core",
                "#version 330 core\n#define INTEGRATED_QUERY",
                1,
            )
        } else {
            FRAGMENT_SOURCE.to_owned()
        };
        let program = gl.create_program().map_err(anyhow::Error::msg)?;
        for (kind, source) in [
            (glow::VERTEX_SHADER, VERTEX),
            (glow::FRAGMENT_SHADER, fragment.as_str()),
        ] {
            let shader = gl.create_shader(kind).map_err(anyhow::Error::msg)?;
            gl.shader_source(shader, source);
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                let log = gl.get_shader_info_log(shader);
                gl.delete_shader(shader);
                gl.delete_program(program);
                bail!("analytic Haar shader compilation failed: {log}");
            }
            gl.attach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("analytic Haar shader link failed: {log}");
        }
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use analytic_outline::Segment;

    use super::*;

    #[test]
    fn packed_children_preserve_coverage_and_index() {
        let code = encode_child(0.375, Some(12345));
        assert_eq!(code & INDEX_MASK, 12345);
        assert_eq!(code & LEAF_BIT, 0);
        assert!((decode_coverage(code) - 0.375).abs() <= 1.0 / COVERAGE_MASK as f32);
        assert_ne!(encode_child(1.0, None) & LEAF_BIT, 0);
    }

    #[test]
    fn tree_refines_only_a_rectangle_boundary() {
        let area = GlyphArea::from_segments(&[
            Segment::line([0.0, 0.0], [1.0, 0.0]),
            Segment::line([1.0, 0.0], [1.0, 1.0]),
            Segment::line([1.0, 1.0], [0.0, 1.0]),
            Segment::line([0.0, 1.0], [0.0, 0.0]),
        ]);
        let mut nodes = Vec::new();
        build_node(&area, [-0.25, -0.25, 1.25, 1.25], 0, &mut nodes).unwrap();
        assert!(
            nodes.len() < 4096,
            "tree unexpectedly dense: {}",
            nodes.len()
        );
        let root_average = nodes[0]
            .children
            .iter()
            .map(|code| decode_coverage(*code))
            .sum::<f32>()
            / 4.0;
        assert!((root_average - 4.0 / 9.0).abs() < 0.002);
    }
}
