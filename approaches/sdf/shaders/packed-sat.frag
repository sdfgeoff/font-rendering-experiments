#version 330 core

in vec2 v_uv;
flat in vec4 v_uv_rect;
in vec4 v_color;
out vec4 color;
uniform sampler2D u_atlas;

float summedAt(vec2 point, vec2 combined_size, vec2 base_size) {
    point = clamp(point, vec2(0), base_size);
    vec2 encoded = texture(u_atlas, (point + vec2(0.5)) / combined_size).gb;
    return (encoded.x + encoded.y) * (base_size.x * base_size.y);
}

float satCoverage(vec2 point, vec2 footprint, vec2 combined_size, vec2 base_size, vec4 cell) {
    vec2 a = max(point - footprint * 0.5, cell.xy);
    vec2 b = min(point + footprint * 0.5, cell.zw);
    if (any(lessThanEqual(b, a))) return 0.0;
    float sum = summedAt(b, combined_size, base_size)
              - summedAt(vec2(a.x, b.y), combined_size, base_size)
              - summedAt(vec2(b.x, a.y), combined_size, base_size)
              + summedAt(a, combined_size, base_size);
    return clamp(sum / (footprint.x * footprint.y), 0.0, 1.0);
}

float sdfCoverage(vec2 point, vec2 combined_size) {
    float distance_value = texture(u_atlas, point / combined_size).r;
    float width = max(fwidth(distance_value), 1.0 / 65535.0);
    return clamp((distance_value - 0.5) / width + 0.5, 0.0, 1.0);
}

void main() {
    vec2 combined_size = vec2(textureSize(u_atlas, 0));
    vec2 base_size = combined_size - vec2(1);
    vec2 point = v_uv * base_size;
    vec4 cell = v_uv_rect * vec4(base_size, base_size);
    vec2 safe_point = clamp(point, cell.xy + vec2(0.5), cell.zw - vec2(0.5));
    vec2 raw_footprint = abs(dFdx(point)) + abs(dFdy(point));
    float minification = max(raw_footprint.x, raw_footprint.y);
    float coverage;
    if (minification >= 1.5) {
        coverage = satCoverage(point, max(raw_footprint, vec2(1)), combined_size, base_size, cell);
    } else if (minification <= 0.8) {
        coverage = sdfCoverage(safe_point, combined_size);
    } else {
        float sdf = sdfCoverage(safe_point, combined_size);
        float sat = satCoverage(point, max(raw_footprint, vec2(1)), combined_size, base_size, cell);
        coverage = mix(sdf, sat, smoothstep(0.8, 1.5, minification));
    }
    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
