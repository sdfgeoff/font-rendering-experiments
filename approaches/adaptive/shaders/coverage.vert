#version 330 core
layout(location=0) in vec4 i_metadata;
layout(location=1) in vec4 i_model_row0;layout(location=2) in vec4 i_model_row1;
layout(location=3) in vec4 i_model_row2;layout(location=4) in vec4 i_color;
uniform sampler2D u_glyphs;
uniform mat4 u_view;uniform mat4 u_projection;
flat out ivec2 v_band_start;
flat out ivec2 v_band_count;
flat out int v_segment_start;
flat out vec4 v_bounds;
out vec2 v_point;
out vec4 v_color;
const vec2 C[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
vec4 fetchGlyph(int i){ivec2 s=textureSize(u_glyphs,0);return texelFetch(u_glyphs,ivec2(i%s.x,i/s.x),0);}
void main(){vec2 c=C[gl_VertexID];int metadata=int(i_metadata.x+0.5);vec4 bounds=fetchGlyph(metadata*3);vec4 bands=fetchGlyph(metadata*3+1);vec4 segmentInfo=fetchGlyph(metadata*3+2);
vec2 localMin=bounds.xy-vec2(32);vec2 localSize=bounds.zw+vec2(64);
vec2 local=vec2(localMin.x+c.x*localSize.x,localMin.y+(1.0-c.y)*localSize.y);mat4 model=transpose(mat4(i_model_row0,i_model_row1,i_model_row2,vec4(0,0,0,1)));
gl_Position=u_projection*u_view*model*vec4(local,0,1);
v_point=local;v_color=i_color;v_band_start=ivec2(bands.xy+0.5);v_band_count=ivec2(bands.zw+0.5);v_segment_start=int(segmentInfo.x+0.5);v_bounds=bounds;}
