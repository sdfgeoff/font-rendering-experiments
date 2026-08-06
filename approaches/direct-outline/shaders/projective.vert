#version 330 core
layout(location=0) in vec4 i_bounds;
layout(location=1) in vec4 i_strip_range;
layout(location=2) in vec4 i_model0;
layout(location=3) in vec4 i_model1;
layout(location=4) in vec4 i_model2;
layout(location=5) in vec4 i_model3;
layout(location=6) in vec4 i_color;
uniform mat4 u_view;
uniform mat4 u_projection;
out vec2 v_font_pos;
out vec4 v_color;
flat out int v_strip_start;
flat out int v_strip_count;
void main(){
    const vec2 corners[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
    vec2 corner=corners[gl_VertexID];
    v_font_pos=mix(i_bounds.xy,i_bounds.zw,corner);
    v_strip_start=int(i_strip_range.x+0.5);
    v_strip_count=int(i_strip_range.y+0.5);
    mat4 model=mat4(i_model0,i_model1,i_model2,i_model3);
    gl_Position=u_projection*u_view*model*vec4(v_font_pos,0.0,1.0);
    v_color=i_color;
}
