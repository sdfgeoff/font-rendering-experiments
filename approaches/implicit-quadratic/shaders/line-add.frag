#version 330 core
in float v_side;in vec4 v_color;out vec4 color;void main(){float a=clamp(0.5+v_side/max(fwidth(v_side),1e-6),0.0,1.0)*v_color.a;color=vec4(v_color.rgb*a,a);}
