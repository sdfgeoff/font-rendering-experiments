#version 330 core

in vec2 v_uv;
in vec4 v_color;
out vec4 color;
uniform sampler2D u_atlas;

float summedAt(vec2 point) {
    vec2 summedSize = vec2(textureSize(u_atlas, 0));
    vec2 baseSize = summedSize - vec2(1.0);
    point = clamp(point, vec2(0.0), baseSize);
    return texture(u_atlas, (point + vec2(0.5)) / summedSize).r;
}

void main() {
    vec2 baseSize = vec2(textureSize(u_atlas, 0) - ivec2(1));
    vec2 point = v_uv * baseSize;
    vec2 footprint = max(abs(dFdx(point)) + abs(dFdy(point)), vec2(1.0));
    vec2 a = point - footprint * 0.5;
    vec2 b = point + footprint * 0.5;
    float sum = summedAt(b) - summedAt(vec2(a.x, b.y))
              - summedAt(vec2(b.x, a.y)) + summedAt(a);
    float coverage = clamp(sum / (footprint.x * footprint.y), 0.0, 1.0);
    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
