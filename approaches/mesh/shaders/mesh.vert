#version 330 core
layout(location=0) in vec2 i_position;
layout(location=2) in vec2 i_normal;
layout(location=3) in float i_coverage;
layout(location=4) in vec4 i_model_row0;
layout(location=5) in vec4 i_model_row1;
layout(location=6) in vec4 i_model_row2;
layout(location=7) in vec4 i_color;
uniform vec2 u_viewport;
uniform mat4 u_view;
uniform mat4 u_projection;
out float v_coverage;
out vec4 v_color;
void main() {
    mat4 model=transpose(mat4(i_model_row0,i_model_row1,i_model_row2,vec4(0,0,0,1)));
    vec4 clip=u_projection*u_view*model*vec4(i_position,0,1);
    vec4 normalClip=u_projection*u_view*model*vec4(i_position+i_normal,0,1);
    vec2 screenDirection=(normalClip.xy/normalClip.w-clip.xy/clip.w)*u_viewport;
    if(length(screenDirection)>1e-5) clip.xy+=normalize(screenDirection)*vec2(1.5/u_viewport.x,1.5/u_viewport.y)*clip.w;
    gl_Position=clip;
    v_coverage=i_coverage;
    v_color=i_color;
}
