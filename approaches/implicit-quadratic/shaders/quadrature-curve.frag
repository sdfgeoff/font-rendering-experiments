#version 330 core
in vec2 v_implicit;in vec4 v_color;out vec4 color;
void main(){vec2 dx=dFdx(v_implicit),dy=dFdy(v_implicit);float a=0.0;for(int iy=0;iy<4;iy++){for(int ix=0;ix<4;ix++){vec2 offset=(vec2(ix,iy)+vec2(0.5))/4.0-vec2(0.5);vec2 uv=v_implicit+dx*offset.x+dy*offset.y;a+=float(uv.x*uv.x-uv.y<=0.0);}}a=a/16.0*v_color.a;color=vec4(v_color.rgb*a,a);}
