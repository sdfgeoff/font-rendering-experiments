#version 330 core
uniform sampler2D u_nodes;
#ifdef COMPACT_BOUNDS
uniform sampler2D u_bounds;
#endif
in vec2 v_font_pos;
in vec4 v_color;
flat in int v_start;
flat in int v_end;
out vec4 color;

vec4 load_texel(int index) {
    int width = textureSize(u_nodes, 0).x;
    return texelFetch(u_nodes, ivec2(index % width, index / width), 0);
}

#ifdef COMPACT_BOUNDS
vec4 load_bounds(int index) {
    int width = textureSize(u_bounds, 0).x;
    return texelFetch(u_bounds, ivec2(index % width, index / width), 0);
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

vec2 pixel_position(vec2 point, vec2 dx, vec2 dy, float inverse_determinant) {
    vec2 relative = point - v_font_pos;
    return vec2(cross2(relative, dy), cross2(dx, relative)) * inverse_determinant;
}

void main() {
    vec2 dx = dFdx(v_font_pos);
    vec2 dy = dFdy(v_font_pos);
    float inverse_determinant = 1.0 / cross2(dx, dy);
    float transform_a = dy.y * inverse_determinant;
    float transform_b = -dy.x * inverse_determinant;
    float transform_d = -dx.y * inverse_determinant;
    float transform_e = dx.x * inverse_determinant;
    float transform_c = -transform_a * v_font_pos.x - transform_b * v_font_pos.y;
    float flux = 0.0;
    int node = v_start;
    while (node < v_end) {
#ifdef COMPACT_BOUNDS
        int base = node * 2;
        vec4 bounds = load_bounds(node);
        vec4 middle = load_texel(base);
        vec4 tail = load_texel(base + 1);
#else
        int base = node * 3;
        vec4 bounds = load_texel(base);
        vec4 middle = load_texel(base + 1);
        vec4 tail = load_texel(base + 2);
#endif
        vec2 bounds_center = 0.5 * (bounds.xy + bounds.zw);
        vec2 bounds_extent = 0.5 * (bounds.zw - bounds.xy);
        vec2 pixel_center = pixel_position(
            bounds_center, dx, dy, inverse_determinant
        );
        vec2 pixel_extent = vec2(
            abs(transform_a) * bounds_extent.x + abs(transform_b) * bounds_extent.y,
            abs(transform_d) * bounds_extent.x + abs(transform_e) * bounds_extent.y
        );
        vec2 low = pixel_center - pixel_extent;
        vec2 high = pixel_center + pixel_extent;
        int escape = int(tail.z + 0.5);
        if (high.y <= -0.5 || low.y >= 0.5 || high.x <= -0.5) {
            node = escape;
            continue;
        }
        bool leaf = tail.w >= 0.5;
        if (!leaf && low.x >= -0.5 && high.x <= 0.5 &&
            low.y >= -0.5 && high.y <= 0.5) {
            flux += transform_a * transform_d * middle.x
                  + transform_a * transform_e * middle.y
                  + transform_b * transform_d * middle.z
                  + transform_b * transform_e * middle.w
                  + (transform_c + 0.5) *
                    (transform_d * tail.x + transform_e * tail.y);
            node = escape;
            continue;
        }
        if (!leaf && low.x >= 0.5 && low.y >= -0.5 && high.y <= 0.5) {
            flux += transform_d * tail.x + transform_e * tail.y;
            node = escape;
            continue;
        }
        if (!leaf) {
            node++;
            continue;
        }
        vec2 p0 = pixel_position(middle.xy, dx, dy, inverse_determinant);
        vec2 p1 = pixel_position(middle.zw, dx, dy, inverse_determinant);
        vec2 p2 = pixel_position(tail.xy, dx, dy, inverse_determinant);
        if (tail.w < 1.5) {
            flux += line_flux(p0, p2);
        } else {
            flux += segment_flux(p0, p1, p2);
        }
        node++;
    }
    float alpha = clamp(abs(flux), 0.0, 1.0) * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
