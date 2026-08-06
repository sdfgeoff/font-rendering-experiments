#version 330 core

in vec2 v_uv;
in vec4 v_color;
out vec4 color;
uniform sampler2D u_atlas;

void main() {
    float alpha = texture(u_atlas, v_uv, -1.0).r * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
