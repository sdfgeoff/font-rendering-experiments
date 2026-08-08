#version 330 core

in vec2 v_uv;
flat in vec4 v_uv_rect;
in vec4 v_color;
out vec4 color;
uniform sampler2D u_atlas;

float median3(vec3 value) {
    return max(min(value.r, value.g), min(max(value.r, value.g), value.b));
}

void main() {
    vec2 size = vec2(textureSize(u_atlas, 0));
    vec2 uv = clamp(v_uv, v_uv_rect.xy + 0.5 / size, v_uv_rect.zw - 0.5 / size);
    float signed_distance = median3(texture(u_atlas, uv).rgb) - 0.5;
    float width = max(fwidth(signed_distance), 1.0 / 65535.0);
    float coverage = clamp(signed_distance / width + 0.5, 0.0, 1.0);
    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
