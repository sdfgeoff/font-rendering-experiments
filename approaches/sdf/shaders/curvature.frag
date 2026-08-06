#version 330 core

in vec2 v_uv;
flat in vec4 v_uv_rect;
in vec4 v_color;
out vec4 color;
uniform sampler2D u_distance;
uniform sampler2D u_angle;

vec2 directionAt(ivec2 cell, ivec2 size) {
    cell = clamp(cell, ivec2(0), size - 1);
    float angle = (texelFetch(u_angle, cell, 0).r - 0.5) * 6.28318530718;
    return vec2(cos(angle), sin(angle));
}

float curvedPlane(ivec2 cell, vec2 point) {
    ivec2 size = textureSize(u_distance, 0);
    cell = clamp(cell, ivec2(0), size - 1);
    vec2 delta = point - vec2(cell);
    float distance_value = texelFetch(u_distance, cell, 0).r;
    vec2 gradient = directionAt(cell, size);
    vec2 dgdx = (directionAt(cell + ivec2(1,0), size) - directionAt(cell - ivec2(1,0), size)) * 0.5;
    vec2 dgdy = (directionAt(cell + ivec2(0,1), size) - directionAt(cell - ivec2(0,1), size)) * 0.5;
    vec2 gradient_change = dgdx * delta.x + dgdy * delta.y;
    return distance_value + (dot(gradient, delta) + 0.5 * dot(delta, gradient_change)) / 24.0;
}

void main() {
    ivec2 integer_size = textureSize(u_distance, 0);
    vec2 size = vec2(integer_size);
    vec2 uv = clamp(v_uv, v_uv_rect.xy + 0.5 / size, v_uv_rect.zw - 0.5 / size);
    vec2 point = uv * size - vec2(0.5);
    ivec2 cell = ivec2(floor(point + vec2(0.5)));
    float distance_value = curvedPlane(cell, point);
    float width = max(fwidth(distance_value), 1.0 / 65535.0);
    float coverage = clamp((distance_value - 0.5) / width + 0.5, 0.0, 1.0);
    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
