#version 330 core
layout(location=0) in vec4 i_bounds;
layout(location=1) in vec4 i_strip_range;
layout(location=2) in vec4 i_model_row0;
layout(location=3) in vec4 i_model_row1;
layout(location=4) in vec4 i_model_row2;
layout(location=5) in vec4 i_color;
uniform mat4 u_view;
uniform mat4 u_projection;
uniform vec2 u_viewport;
out vec2 v_font_pos;
out vec4 v_color;
flat out int v_strip_start;
flat out int v_strip_count;
flat out int v_interval_base;
flat out vec2 v_y_bounds;
flat out float v_affine;
void main(){
    const vec2 corners[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
    vec2 corner=corners[gl_VertexID];
    vec2 base=mix(i_bounds.xy,i_bounds.zw,corner);
    v_strip_start=int(i_strip_range.x+0.5);
    v_strip_count=int(i_strip_range.y+0.5);
    v_interval_base=int(i_strip_range.z+0.5);
    v_y_bounds=i_bounds.yw;
    mat4 model=transpose(mat4(i_model_row0,i_model_row1,i_model_row2,vec4(0,0,0,1)));
    mat4 mvp=u_projection*u_view*model;
    v_affine=float(length(vec2(mvp[0].w,mvp[1].w))<1e-7);
    vec4 clip=mvp*vec4(base,0.0,1.0);
    vec4 clipX=mvp*vec4(base+vec2(1.0,0.0),0.0,1.0);
    vec4 clipY=mvp*vec4(base+vec2(0.0,1.0),0.0,1.0);
    vec2 pixelsX=(clipX.xy/clipX.w-clip.xy/clip.w)*u_viewport*0.5;
    vec2 pixelsY=(clipY.xy/clipY.w-clip.xy/clip.w)*u_viewport*0.5;
    vec2 padding=vec2(0.75/max(length(pixelsX),1e-6),0.75/max(length(pixelsY),1e-6));
    v_font_pos=base+(corner*2.0-1.0)*padding;
    gl_Position=mvp*vec4(v_font_pos,0.0,1.0);
    v_color=i_color;
}
