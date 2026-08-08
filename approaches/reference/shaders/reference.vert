#version 330 core
layout(location=0) in vec4 i_bounds;layout(location=1) in vec4 i_range;
layout(location=2) in vec4 i_model_row0;layout(location=3) in vec4 i_model_row1;
layout(location=4) in vec4 i_model_row2;layout(location=5) in vec4 i_color;
uniform mat4 u_view;uniform mat4 u_projection;
out vec2 v_font_pos;flat out int v_offset;flat out int v_count;out vec4 v_color;
void main(){
    int id=gl_VertexID;vec2 c;
    if(id==0||id==3)c=vec2(0);else if(id==1)c=vec2(1,0);else if(id==2||id==4)c=vec2(1);else c=vec2(0,1);
    vec2 lo=i_bounds.xy-vec2(32),hi=i_bounds.zw+vec2(32);v_font_pos=mix(lo,hi,c);
    mat4 model=transpose(mat4(i_model_row0,i_model_row1,i_model_row2,vec4(0,0,0,1)));
    gl_Position=u_projection*u_view*model*vec4(v_font_pos,0,1);
    v_offset=int(i_range.x+0.5);v_count=int(i_range.y+0.5);v_color=i_color;
}
