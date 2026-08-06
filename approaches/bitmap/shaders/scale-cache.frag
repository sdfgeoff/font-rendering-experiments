#version 330 core

in vec2 v_uv;
in vec4 v_color;
uniform sampler2D u_atlas;
out vec4 color;

void main() {
    float alpha = texture(u_atlas, v_uv).r * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
