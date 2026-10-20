#version 330 core
uniform sampler2D u_segments;
in vec2 v_font_pos;
in vec4 v_color;
flat in int v_segment_start;
flat in int v_segment_count;
out vec4 color;

vec4 load_texel(int index) {
    int width = textureSize(u_segments, 0).x;
    return texelFetch(u_segments, ivec2(index % width, index / width), 0);
}

float cross2(vec2 a, vec2 b) { return a.x * b.y - a.y * b.x; }

// Every quadratic half-space has at most two parameter intervals. Empty
// intervals are (1, 0), so intersections need no tags, arrays, or sorting.
const vec2 EMPTY = vec2(1.0, 0.0);
const vec4 NO_INTERVALS = vec4(1.0, 0.0, 1.0, 0.0);

vec2 roots(float a, float b, float c, float discriminant) {
    // The second root from Vieta avoids the small-root cancellation of
    // (-b +/- sqrt(discriminant)) / (2*a).
    float radical = sqrt(max(discriminant, 0.0));
    float q = -0.5 * (b + (b >= 0.0 ? radical : -radical));
    if (q == 0.0) return vec2(-b / (2.0 * a));
    vec2 pair = vec2(q / a, c / q);
    return vec2(min(pair.x, pair.y), max(pair.x, pair.y));
}

// Preimage of [lower, upper] under a*t*t + b*t + c on [0,1].
vec4 slab_intervals(float a, float b, float c, float lower, float upper) {
    if (abs(a) < 1.0e-6) {
        if (abs(b) < 1.0e-8)
            return c >= lower && c <= upper ? vec4(0.0, 1.0, EMPTY) : NO_INTERVALS;
        vec2 pair = vec2((lower - c) / b, (upper - c) / b);
        return vec4(max(min(pair.x, pair.y), 0.0), min(max(pair.x, pair.y), 1.0), EMPTY);
    }
    // Normalize to an upward parabola: its upper constraint is one interval,
    // and its lower constraint can remove only one interval from that.
    if (a < 0.0) {
        a = -a; b = -b; c = -c;
        float old_lower = lower;
        lower = -upper; upper = -old_lower;
    }
    float upper_discriminant = b * b - 4.0 * a * (c - upper);
    if (upper_discriminant <= 0.0) return NO_INTERVALS;
    vec2 span = roots(a, b, c - upper, upper_discriminant);
    span = vec2(max(span.x, 0.0), min(span.y, 1.0));
    if (span.x >= span.y) return NO_INTERVALS;
    float lower_discriminant = b * b - 4.0 * a * (c - lower);
    if (lower_discriminant <= 0.0) return vec4(span, EMPTY);
    vec2 hole = roots(a, b, c - lower, lower_discriminant);
    return vec4(span.x, min(span.y, hole.x), max(span.x, hole.y), span.y);
}

vec4 above_intervals(float a, float b, float c, float threshold) {
    c -= threshold;
    if (abs(a) < 1.0e-6) {
        if (abs(b) < 1.0e-8) return c >= 0.0 ? vec4(0.0, 1.0, EMPTY) : NO_INTERVALS;
        float t = -c / b;
        return b > 0.0 ? vec4(max(t, 0.0), 1.0, EMPTY)
                       : vec4(0.0, min(t, 1.0), EMPTY);
    }
    float discriminant = b * b - 4.0 * a * c;
    if (discriminant <= 0.0) return a > 0.0 ? vec4(0.0, 1.0, EMPTY) : NO_INTERVALS;
    vec2 pair = roots(a, b, c, discriminant);
    return a > 0.0 ? vec4(0.0, min(pair.x, 1.0), max(pair.y, 0.0), 1.0)
                   : vec4(max(pair.x, 0.0), min(pair.y, 1.0), EMPTY);
}

vec2 intersect_intervals(vec2 a, vec2 b) {
    return vec2(max(a.x, b.x), min(a.y, b.y));
}

float interval_flux(vec2 p0, vec2 p1, vec2 p2, vec2 interval, bool right_of_pixel) {
    float width = interval.y - interval.x;
    if (width <= 0.0) return 0.0;
    float midpoint = 0.5 * (interval.x + interval.y);
    vec2 tangent = 2.0 * mix(p1 - p0, p2 - p1, midpoint);
    if (right_of_pixel) return width * tangent.y;
    vec2 point = mix(mix(p0, p1, midpoint), mix(p1, p2, midpoint), midpoint);
    vec2 a = p0 - 2.0 * p1 + p2;
    // Exact integral of cubic (x(t)+.5)*y'(t), evaluated locally to avoid
    // subtracting large quartic antiderivatives at nearly coincident roots.
    return width * ((point.x + 0.5) * tangent.y
        + width * width / 12.0 * (a.x * tangent.y + 2.0 * a.y * tangent.x));
}

float interval_pairs(vec2 p0, vec2 p1, vec2 p2, vec4 xs, vec4 ys, bool right) {
    return interval_flux(p0, p1, p2, intersect_intervals(xs.xy, ys.xy), right)
         + interval_flux(p0, p1, p2, intersect_intervals(xs.xy, ys.zw), right)
         + interval_flux(p0, p1, p2, intersect_intervals(xs.zw, ys.xy), right)
         + interval_flux(p0, p1, p2, intersect_intervals(xs.zw, ys.zw), right);
}

float segment_flux(vec2 p0, vec2 p1, vec2 p2) {
    vec2 low = min(p0, min(p1, p2));
    vec2 high = max(p0, max(p1, p2));
    if (high.y <= -0.5 || low.y >= 0.5 || high.x <= -0.5) return 0.0;
    vec2 a = p0 - 2.0 * p1 + p2;
    vec2 b = 2.0 * (p1 - p0);
    vec4 ys = low.y >= -0.5 && high.y <= 0.5
        ? vec4(0.0, 1.0, EMPTY) : slab_intervals(a.y, b.y, p0.y, -0.5, 0.5);
    if (low.x >= 0.5)
        return interval_flux(p0, p1, p2, ys.xy, true) + interval_flux(p0, p1, p2, ys.zw, true);
    if (low.x >= -0.5 && high.x <= 0.5)
        return interval_flux(p0, p1, p2, ys.xy, false) + interval_flux(p0, p1, p2, ys.zw, false);
    vec4 xs = slab_intervals(a.x, b.x, p0.x, -0.5, 0.5);
    float flux = interval_pairs(p0, p1, p2, xs, ys, false);
    if (high.x > 0.5)
        flux += interval_pairs(p0, p1, p2, above_intervals(a.x, b.x, p0.x, 0.5), ys, true);
    return flux;
}

float line_flux(vec2 p0, vec2 p2) {
    vec2 delta = p2 - p0;
    float low_y = min(p0.y, p2.y);
    float high_y = max(p0.y, p2.y);
    if (high_y <= -0.5 || low_y >= 0.5 || delta.y == 0.0) return 0.0;
    vec2 interval = vec2(0.0, 1.0);
    if (low_y < -0.5 || high_y > 0.5) {
        vec2 crossings = (vec2(-0.5, 0.5) - p0.y) / delta.y;
        interval = vec2(max(min(crossings.x, crossings.y), 0.0),
                        min(max(crossings.x, crossings.y), 1.0));
        if (interval.x >= interval.y) return 0.0;
    }
    float width = interval.y - interval.x;
    float dy = width * delta.y;
    float midpoint_x = mix(p0.x, p2.x, 0.5 * (interval.x + interval.y));
    float half_span_x = 0.5 * width * abs(delta.x);
    float low_x = midpoint_x - half_span_x + 0.5;
    float high_x = midpoint_x + half_span_x + 0.5;
    if (high_x <= 0.0) return 0.0;
    if (low_x >= 1.0) return dy;
    if (low_x >= 0.0 && high_x <= 1.0) return dy * (midpoint_x + 0.5);
    // The clipped linear ramp consists of a zero region, a trapezoid, and a
    // unit region. Integrate those lengths directly, without polynomial roots.
    float ramp_low = clamp(low_x, 0.0, 1.0);
    float ramp_high = clamp(high_x, 0.0, 1.0);
    float ramp_area = 0.5 * (ramp_high - ramp_low) * (ramp_high + ramp_low);
    float unit_area = max(high_x - max(low_x, 1.0), 0.0);
    return dy * (ramp_area + unit_area) / (high_x - low_x);
}

void main() {
    vec2 dx = dFdx(v_font_pos);
    vec2 dy = dFdy(v_font_pos);
    float inverse_determinant = 1.0 / cross2(dx, dy);
    float flux = 0.0;
    for (int i = 0; i < v_segment_count; ++i) {
        int base = (v_segment_start + i) * 2;
        vec4 first = load_texel(base);
        vec4 second = load_texel(base + 1);
        vec2 q0 = first.xy - v_font_pos;
        vec2 q1 = first.zw - v_font_pos;
        vec2 q2 = second.xy - v_font_pos;
        vec2 p0 = vec2(cross2(q0, dy), cross2(dx, q0)) * inverse_determinant;
        vec2 p1 = vec2(cross2(q1, dy), cross2(dx, q1)) * inverse_determinant;
        vec2 p2 = vec2(cross2(q2, dy), cross2(dx, q2)) * inverse_determinant;
        flux += second.z < 0.5 ? line_flux(p0, p2) : segment_flux(p0, p1, p2);
    }
    float alpha = clamp(abs(flux), 0.0, 1.0) * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
