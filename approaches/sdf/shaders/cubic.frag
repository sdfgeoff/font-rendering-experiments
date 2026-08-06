#version 330 core

in vec2 v_uv;
flat in vec4 v_uv_rect;
in vec4 v_color;
out vec4 color;
uniform sampler2D u_atlas;

vec4 weights(float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return vec4(
        (1.0 - 3.0*t + 3.0*t2 - t3) / 6.0,
        (4.0 - 6.0*t2 + 3.0*t3) / 6.0,
        (1.0 + 3.0*t + 3.0*t2 - 3.0*t3) / 6.0,
        t3 / 6.0
    );
}

float filtered(vec2 point, vec2 size) {
    point = clamp(point, vec2(0.0), size - vec2(1.0));
    return texture(u_atlas, (point + vec2(0.5)) / size).r;
}

void main() {
    vec2 size = vec2(textureSize(u_atlas, 0));
    vec2 uv = clamp(v_uv, v_uv_rect.xy + 0.5 / size, v_uv_rect.zw - 0.5 / size);
    vec2 point = uv * size - vec2(0.5);
    float probe = texture(u_atlas, uv).r;
    if (probe <= 0.2) { color = vec4(0); return; }
    if (probe >= 0.8) { color = vec4(v_color.rgb * v_color.a, v_color.a); return; }
    vec2 integer = floor(point);
    vec2 fraction = fract(point);
    vec4 wx = weights(fraction.x);
    vec4 wy = weights(fraction.y);
    float gx0 = wx.x + wx.y;
    float gx1 = wx.z + wx.w;
    float gy0 = wy.x + wy.y;
    float gy1 = wy.z + wy.w;
    float x0 = integer.x - 1.0 + wx.y / gx0;
    float x1 = integer.x + 1.0 + wx.w / gx1;
    float y0 = integer.y - 1.0 + wy.y / gy0;
    float y1 = integer.y + 1.0 + wy.w / gy1;
    float distance_value = gx0*gy0*filtered(vec2(x0,y0), size)
                         + gx1*gy0*filtered(vec2(x1,y0), size)
                         + gx0*gy1*filtered(vec2(x0,y1), size)
                         + gx1*gy1*filtered(vec2(x1,y1), size);
    distance_value = clamp(distance_value, 0.0, 1.0);
    float width = max(fwidth(distance_value), 1.0 / 65535.0);
    float coverage = clamp((distance_value - 0.5) / width + 0.5, 0.0, 1.0);
    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
