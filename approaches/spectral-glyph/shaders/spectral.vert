#version 330 core
layout(location=0) in vec4 i_bounds;
layout(location=1) in vec4 i_metadata;
layout(location=2) in vec4 i_model_row0;
layout(location=3) in vec4 i_model_row1;
layout(location=4) in vec4 i_model_row2;
layout(location=5) in vec4 i_color;
uniform mat4 u_view;
uniform mat4 u_projection;
out vec2 v_uv;
out vec4 v_color;
flat out int v_row;
const vec2 CORNERS[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
void main(){
    vec2 corner=CORNERS[gl_VertexID];
    vec2 point=i_bounds.xy+corner*i_bounds.zw;
    mat4 model=transpose(mat4(i_model_row0,i_model_row1,i_model_row2,vec4(0,0,0,1)));
    gl_Position=u_projection*u_view*model*vec4(point,0.0,1.0);
    v_uv=corner;v_color=i_color;v_row=int(i_metadata.x+0.5);
}
