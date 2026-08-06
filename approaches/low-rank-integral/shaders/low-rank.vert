#version 330 core
layout(location=0) in vec4 i_bounds;layout(location=1) in vec4 i_metadata;
layout(location=2) in vec4 i_model0;layout(location=3) in vec4 i_model1;
layout(location=4) in vec4 i_model2;layout(location=5) in vec4 i_model3;
layout(location=6) in vec4 i_color;uniform mat4 u_view;uniform mat4 u_projection;
out vec2 v_uv;out vec4 v_color;flat out int v_layer;
const vec2 C[6]=vec2[6](vec2(0,0),vec2(1,0),vec2(1,1),vec2(0,0),vec2(1,1),vec2(0,1));
void main(){vec2 c=C[gl_VertexID];vec2 p=i_bounds.xy+c*i_bounds.zw;
mat4 m=mat4(i_model0,i_model1,i_model2,i_model3);gl_Position=u_projection*u_view*m*vec4(p,0,1);
v_uv=c;v_color=i_color;v_layer=int(i_metadata.x+0.5);}
