#version 330 core
in vec2 v_implicit;in vec4 v_color;out vec4 color;void main(){float f=v_implicit.x*v_implicit.x-v_implicit.y;float a=clamp(0.5-f/max(fwidth(f),1e-6),0.0,1.0)*v_color.a;color=vec4(v_color.rgb*a,a);}
