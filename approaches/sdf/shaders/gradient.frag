#version 330 core

in vec2 v_uv;
flat in vec4 v_uv_rect;
in vec4 v_color;
out vec4 color;
uniform sampler2D u_distance;
uniform sampler2D u_angle;

float plane(ivec2 cell, vec2 point) {
    ivec2 size = textureSize(u_distance, 0);
    cell = clamp(cell, ivec2(0), size - 1);
    float distance_value = texelFetch(u_distance, cell, 0).r;
    float angle = (texelFetch(u_angle, cell, 0).r - 0.5) * 6.28318530718;
    vec2 gradient = vec2(cos(angle), sin(angle)) / 24.0;
    return distance_value + dot(gradient, point - vec2(cell));
}

void main() {
    ivec2 integer_size = textureSize(u_distance, 0);
    vec2 size = vec2(integer_size);
    vec2 uv = clamp(v_uv, v_uv_rect.xy + 0.5 / size, v_uv_rect.zw - 0.5 / size);
    vec2 point = uv * size - vec2(0.5);
    ivec2 cell = ivec2(floor(point + vec2(0.5)));
    float distance_value = plane(cell, point);
    float width = max(fwidth(distance_value), 1.0 / 65535.0);
    float coverage = clamp((distance_value - 0.5) / width + 0.5, 0.0, 1.0);
    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
