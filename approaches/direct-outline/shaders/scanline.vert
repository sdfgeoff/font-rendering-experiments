#version 330 core
layout(location=0) in vec4 i_transform;uniform vec2 u_viewport;uniform sampler2D u_strips;uniform int u_strip_start;
out vec2 v_font_pos;out float v_scale;flat out vec4 v_l0;flat out vec4 v_l1;flat out vec4 v_r0;flat out vec4 v_r1;flat out vec4 v_bounds;
vec4 loadTexel(int n){int width=textureSize(u_strips,0).x;return texelFetch(u_strips,ivec2(n%width,n/width),0);}
void main(){int local=gl_VertexID;int strip=u_strip_start+local/6;int id=local%6;int base=strip*5;v_l0=loadTexel(base);v_l1=loadTexel(base+1);v_r0=loadTexel(base+2);v_r1=loadTexel(base+3);v_bounds=loadTexel(base+4);
vec2 c;if(id==0||id==3)c=vec2(0);else if(id==1)c=vec2(1,0);else if(id==2||id==4)c=vec2(1);else c=vec2(0,1);vec2 expansion=vec2(0.75/max(i_transform.z,1e-8));vec2 lo=vec2(v_bounds.z,v_bounds.x)-expansion,hi=vec2(v_bounds.w,v_bounds.y)+expansion;
v_font_pos=mix(lo,hi,c);vec2 p=vec2(i_transform.x+v_font_pos.x*i_transform.z,i_transform.y-v_font_pos.y*i_transform.z);gl_Position=vec4(p.x/u_viewport.x*2.0-1.0,1.0-p.y/u_viewport.y*2.0,0,1);v_scale=i_transform.z;}
