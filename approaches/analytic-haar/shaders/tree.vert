#version 330 core
layout(location=0) in vec4 i_rect;
layout(location=1) in vec4 i_tree;
layout(location=2) in vec4 i_model_row0;
layout(location=3) in vec4 i_model_row1;
layout(location=4) in vec4 i_model_row2;
layout(location=5) in vec4 i_color;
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
    mat4 model=transpose(mat4(i_model_row0,i_model_row1,i_model_row2,vec4(0,0,0,1)));
    gl_Position=u_projection*u_view*model*vec4(p,0.0,1.0);
    v_uv=corner;v_color=i_color;v_root=uint(i_tree.x+0.5);v_root_coverage=i_tree.y;
}
