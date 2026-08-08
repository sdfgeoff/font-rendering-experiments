#version 330 core
#ifdef PACKED_SEGMENTS
uniform usampler2D u_segments;
#else
uniform sampler2D u_segments;
#endif
in vec2 v_font_pos;
in vec4 v_color;
flat in int v_segment_start;
flat in int v_segment_count;
#ifdef PACKED_SEGMENTS
flat in vec4 v_glyph_bounds;
#endif
out vec4 color;

#ifdef PACKED_SEGMENTS
uvec2 load_packed_texel(int index) {
    int width = textureSize(u_segments, 0).x;
    return texelFetch(u_segments, ivec2(index % width, index / width), 0).xy;
}

float decode_coordinate(uint word, uint shift, float low, float high) {
    return mix(low, high, float((word >> shift) & 1023u) / 1023.0);
}
#else
vec4 load_texel(int index) {
    int width = textureSize(u_segments, 0).x;
    return texelFetch(u_segments, ivec2(index % width, index / width), 0);
}
#endif

float cross2(vec2 a, vec2 b) {
    return a.x * b.y - a.y * b.x;
}

vec2 curve_point(vec2 p0, vec2 p1, vec2 p2, float t) {
    return mix(mix(p0, p1, t), mix(p1, p2, t), t);
}

void add_cut(float t, inout float cuts[10], inout int count) {
    if (t <= 1.0e-6 || t >= 1.0 - 1.0e-6 || count >= 10) return;
    for (int i = 0; i < 10; ++i) {
        if (i >= count) break;
        if (abs(cuts[i] - t) < 1.0e-5) return;
    }
    cuts[count++] = t;
}

void add_roots(float p0, float p1, float p2, float edge,
               inout float cuts[10], inout int count) {
    float a = p0 - 2.0 * p1 + p2;
    float b = 2.0 * (p1 - p0);
    float c = p0 - edge;
    if (abs(a) < 1.0e-5) {
        if (abs(b) > 1.0e-7) add_cut(-c / b, cuts, count);
        return;
    }
    float discriminant = b * b - 4.0 * a * c;
    if (discriminant < 0.0) return;
    float root = sqrt(discriminant);
    add_cut((-b - root) / (2.0 * a), cuts, count);
    add_cut((-b + root) / (2.0 * a), cuts, count);
}

float flux_primitive(vec2 p0, vec2 p1, vec2 p2, float t) {
    vec2 a = p0 - 2.0 * p1 + p2;
    vec2 b = 2.0 * (p1 - p0);
    vec2 c = p0;
    float t2 = t * t;
    float t3 = t2 * t;
    float t4 = t2 * t2;
    return 0.5 * a.x * a.y * t4
         + (a.x * b.y + 2.0 * b.x * a.y) * t3 / 3.0
         + (0.5 * b.x * b.y + (c.x + 0.5) * a.y) * t2
         + (c.x + 0.5) * b.y * t;
}

#ifdef POLYGON_LINES
void add_line_cut(float t, inout float cuts[6], inout int count) {
    if (t <= 1.0e-6 || t >= 1.0 - 1.0e-6 || count >= 6) return;
    for (int i = 0; i < 6; ++i) {
        if (i >= count) break;
        if (abs(cuts[i] - t) < 1.0e-5) return;
    }
    cuts[count++] = t;
}

float line_flux(vec2 p0, vec2 p1) {
    vec2 delta = p1 - p0;
    float cuts[6];
    int count = 2;
    cuts[0] = 0.0;
    cuts[1] = 1.0;
    if (abs(delta.x) > 1.0e-7) {
        add_line_cut((-0.5 - p0.x) / delta.x, cuts, count);
        add_line_cut(( 0.5 - p0.x) / delta.x, cuts, count);
    }
    if (abs(delta.y) > 1.0e-7) {
        add_line_cut((-0.5 - p0.y) / delta.y, cuts, count);
        add_line_cut(( 0.5 - p0.y) / delta.y, cuts, count);
    }
    for (int i = 1; i < 6; ++i) {
        if (i >= count) break;
        float value = cuts[i];
        int j = i - 1;
        for (; j >= 0; --j) {
            if (cuts[j] <= value) break;
            cuts[j + 1] = cuts[j];
        }
        cuts[j + 1] = value;
    }

    float flux = 0.0;
    for (int i = 0; i < 5; ++i) {
        if (i + 1 >= count) break;
        float t0 = cuts[i];
        float t1 = cuts[i + 1];
        vec2 midpoint = p0 + delta * (0.5 * (t0 + t1));
        if (midpoint.y <= -0.5 || midpoint.y >= 0.5 || midpoint.x <= -0.5) continue;
        if (midpoint.x >= 0.5) {
            flux += delta.y * (t1 - t0);
        } else {
            float primitive0 = (p0.x + 0.5) * delta.y * t0
                             + 0.5 * delta.x * delta.y * t0 * t0;
            float primitive1 = (p0.x + 0.5) * delta.y * t1
                             + 0.5 * delta.x * delta.y * t1 * t1;
            flux += primitive1 - primitive0;
        }
    }
    return flux;
}
#endif

float segment_flux(vec2 p0, vec2 p1, vec2 p2) {
    float cuts[10];
    int count = 2;
    cuts[0] = 0.0;
    cuts[1] = 1.0;
    add_roots(p0.x, p1.x, p2.x, -0.5, cuts, count);
    add_roots(p0.x, p1.x, p2.x, 0.5, cuts, count);
    add_roots(p0.y, p1.y, p2.y, -0.5, cuts, count);
    add_roots(p0.y, p1.y, p2.y, 0.5, cuts, count);
    for (int i = 1; i < 10; ++i) {
        if (i >= count) break;
        float value = cuts[i];
        int j = i - 1;
        for (; j >= 0; --j) {
            if (cuts[j] <= value) break;
            cuts[j + 1] = cuts[j];
        }
        cuts[j + 1] = value;
    }

    float flux = 0.0;
    for (int i = 0; i < 9; ++i) {
        if (i + 1 >= count) break;
        float t0 = cuts[i];
        float t1 = cuts[i + 1];
        vec2 midpoint = curve_point(p0, p1, p2, 0.5 * (t0 + t1));
        if (midpoint.y <= -0.5 || midpoint.y >= 0.5 || midpoint.x <= -0.5) continue;
        if (midpoint.x >= 0.5) {
            flux += curve_point(p0, p1, p2, t1).y
                  - curve_point(p0, p1, p2, t0).y;
        } else {
            flux += flux_primitive(p0, p1, p2, t1)
                  - flux_primitive(p0, p1, p2, t0);
        }
    }
    return flux;
}

void main() {
    vec2 dx = dFdx(v_font_pos);
    vec2 dy = dFdy(v_font_pos);
    float determinant = cross2(dx, dy);
    float inverse_determinant = 1.0 / determinant;
    float flux = 0.0;
    for (int i = 0; i < v_segment_count; ++i) {
#ifdef PACKED_SEGMENTS
        uvec2 words = load_packed_texel(v_segment_start + i);
        vec2 q0 = vec2(
            decode_coordinate(words.x, 0u, v_glyph_bounds.x, v_glyph_bounds.z),
            decode_coordinate(words.x, 10u, v_glyph_bounds.y, v_glyph_bounds.w)
        ) - v_font_pos;
        vec2 q1 = vec2(
            decode_coordinate(words.x, 20u, v_glyph_bounds.x, v_glyph_bounds.z),
            decode_coordinate(words.y, 0u, v_glyph_bounds.y, v_glyph_bounds.w)
        ) - v_font_pos;
        vec2 q2 = vec2(
            decode_coordinate(words.y, 10u, v_glyph_bounds.x, v_glyph_bounds.z),
            decode_coordinate(words.y, 20u, v_glyph_bounds.y, v_glyph_bounds.w)
        ) - v_font_pos;
        bool quadratic = ((words.y >> 30u) & 1u) != 0u;
        vec2 p0 = vec2(cross2(q0, dy), cross2(dx, q0)) * inverse_determinant;
        vec2 p1 = vec2(cross2(q1, dy), cross2(dx, q1)) * inverse_determinant;
        vec2 p2 = vec2(cross2(q2, dy), cross2(dx, q2)) * inverse_determinant;
        if (!quadratic) p1 = 0.5 * (p0 + p2);
        {
            float min_y = min(p0.y, min(p1.y, p2.y));
            float max_y = max(p0.y, max(p1.y, p2.y));
            if (max_y > -0.5 && min_y < 0.5) flux += segment_flux(p0, p1, p2);
        }
#else
        int base = (v_segment_start + i) * 2;
        vec4 first = load_texel(base);
        vec4 second = load_texel(base + 1);
        vec2 q0 = first.xy - v_font_pos;
        vec2 q1 = first.zw - v_font_pos;
        vec2 q2 = second.xy - v_font_pos;
        vec2 p0 = vec2(cross2(q0, dy), cross2(dx, q0)) * inverse_determinant;
        vec2 p1 = vec2(cross2(q1, dy), cross2(dx, q1)) * inverse_determinant;
        vec2 p2 = vec2(cross2(q2, dy), cross2(dx, q2)) * inverse_determinant;
#ifdef POLYGON_LINES
        {
            float min_y = min(p0.y, p2.y);
            float max_y = max(p0.y, p2.y);
            if (max_y > -0.5 && min_y < 0.5) flux += line_flux(p0, p2);
        }
#else
        if (second.z < 0.5) p1 = 0.5 * (p0 + p2);
        {
            float min_y = min(p0.y, min(p1.y, p2.y));
            float max_y = max(p0.y, max(p1.y, p2.y));
            if (max_y > -0.5 && min_y < 0.5) flux += segment_flux(p0, p1, p2);
        }
#endif
#endif
    }
    float alpha = clamp(abs(flux), 0.0, 1.0) * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
