#version 330 core
in float v_coverage;
in vec4 v_color;
out vec4 color;
void main() { float alpha=v_coverage*v_color.a;color=vec4(v_color.rgb*alpha,alpha); }
