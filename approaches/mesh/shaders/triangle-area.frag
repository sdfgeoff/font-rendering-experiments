#version 330 core
uniform sampler2D u_triangles;
in vec2 v_font_pos;
in vec4 v_color;
flat in int v_triangle_start;
flat in int v_triangle_count;
out vec4 color;

vec4 load_texel(int index) {
    int width = textureSize(u_triangles, 0).x;
    return texelFetch(u_triangles, ivec2(index % width, index / width), 0);
}

float cross2(vec2 a, vec2 b) {
    return a.x * b.y - a.y * b.x;
}

bool point_in_pixel(vec2 point, vec2 c0, vec2 c1, vec2 c2, vec2 c3) {
    float orientation = cross2(c1 - c0, c2 - c1) >= 0.0 ? 1.0 : -1.0;
    return orientation * cross2(c1 - c0, point - c0) >= -1.0e-5 &&
           orientation * cross2(c2 - c1, point - c1) >= -1.0e-5 &&
           orientation * cross2(c3 - c2, point - c2) >= -1.0e-5 &&
           orientation * cross2(c0 - c3, point - c3) >= -1.0e-5;
}

bool bounds_inside_pixel(vec4 bounds, vec2 c0, vec2 c1, vec2 c2, vec2 c3) {
    return point_in_pixel(bounds.xy, c0, c1, c2, c3) &&
           point_in_pixel(vec2(bounds.z, bounds.y), c0, c1, c2, c3) &&
           point_in_pixel(bounds.zw, c0, c1, c2, c3) &&
           point_in_pixel(vec2(bounds.x, bounds.w), c0, c1, c2, c3);
}

void clip_edge(vec2 a, vec2 b, float orientation, inout vec2 polygon[7], inout int count) {
    vec2 clipped[7];
    int clipped_count = 0;
    vec2 previous = polygon[count - 1];
    float previous_side = orientation * cross2(b - a, previous - a);
    for (int i = 0; i < 7; ++i) {
        if (i >= count) break;
        vec2 current = polygon[i];
        float current_side = orientation * cross2(b - a, current - a);
        bool previous_inside = previous_side >= -1.0e-5;
        bool current_inside = current_side >= -1.0e-5;
        if (previous_inside != current_inside) {
            float t = previous_side / (previous_side - current_side);
            clipped[clipped_count++] = mix(previous, current, t);
        }
        if (current_inside) clipped[clipped_count++] = current;
        previous = current;
        previous_side = current_side;
    }
    count = clipped_count;
    for (int i = 0; i < 7; ++i) {
        if (i >= count) break;
        polygon[i] = clipped[i];
    }
}

float intersection_area(vec2 c0, vec2 c1, vec2 c2, vec2 c3,
                        vec2 a, vec2 b, vec2 c) {
    vec2 pixel_min = min(min(c0, c1), min(c2, c3));
    vec2 pixel_max = max(max(c0, c1), max(c2, c3));
    vec2 triangle_min = min(a, min(b, c));
    vec2 triangle_max = max(a, max(b, c));
    if (any(lessThanEqual(pixel_max, triangle_min)) ||
        any(greaterThanEqual(pixel_min, triangle_max))) return 0.0;

    vec2 polygon[7];
    polygon[0] = c0;
    polygon[1] = c1;
    polygon[2] = c2;
    polygon[3] = c3;
    int count = 4;
    float orientation = cross2(b - a, c - a) >= 0.0 ? 1.0 : -1.0;
    clip_edge(a, b, orientation, polygon, count);
    if (count < 3) return 0.0;
    clip_edge(b, c, orientation, polygon, count);
    if (count < 3) return 0.0;
    clip_edge(c, a, orientation, polygon, count);
    if (count < 3) return 0.0;

    float twice_area = 0.0;
    vec2 previous = polygon[count - 1];
    for (int i = 0; i < 7; ++i) {
        if (i >= count) break;
        twice_area += cross2(previous, polygon[i]);
        previous = polygon[i];
    }
    return 0.5 * abs(twice_area);
}

void main() {
    vec2 dx = dFdx(v_font_pos);
    vec2 dy = dFdy(v_font_pos);
    vec2 c0 = v_font_pos - 0.5 * dx - 0.5 * dy;
    vec2 c1 = v_font_pos + 0.5 * dx - 0.5 * dy;
    vec2 c2 = v_font_pos + 0.5 * dx + 0.5 * dy;
    vec2 c3 = v_font_pos - 0.5 * dx + 0.5 * dy;
    float pixel_area = max(abs(cross2(dx, dy)), 1.0e-12);
    vec2 pixel_min = min(min(c0, c1), min(c2, c3));
    vec2 pixel_max = max(max(c0, c1), max(c2, c3));
    float covered_area = 0.0;
    int node = v_triangle_start;
    int end = v_triangle_start + v_triangle_count;
    while (node < end) {
        int base = node * 3;
        vec4 bounds = load_texel(base);
        vec4 tail = load_texel(base + 2);
        int escape = int(abs(tail.w) - 0.5);
        bool disjoint = any(lessThanEqual(pixel_max, bounds.xy)) ||
                        any(greaterThanEqual(pixel_min, bounds.zw));
        if (disjoint) {
            node = escape;
            continue;
        }
        if (bounds_inside_pixel(bounds, c0, c1, c2, c3)) {
            covered_area += tail.z;
            node = escape;
            continue;
        }
        if (tail.w < 0.0) {
            vec4 first = load_texel(base + 1);
            covered_area += intersection_area(c0, c1, c2, c3,
                                              first.xy, first.zw, tail.xy);
        }
        node += 1;
    }
    float alpha = clamp(covered_area / pixel_area, 0.0, 1.0) * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
