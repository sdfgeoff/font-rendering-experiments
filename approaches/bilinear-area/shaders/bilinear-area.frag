#version 330 core

in vec2 v_uv;
flat in vec4 v_uv_rect;
in vec4 v_color;
out vec4 color;
uniform sampler2D u_atlas;

// Clip a convex polygon against dot(p, normal) + offset >= 0. A
// parallelogram/rectangle intersection has at most eight vertices.
int clip_plane(in vec2 source[8], int count, vec2 normal, float offset,
               out vec2 target[8]) {
    if (count == 0) return 0;
    int n = 0;
    vec2 a = source[count - 1];
    float da = dot(a, normal) + offset;
    for (int i = 0; i < 8; ++i) {
        if (i >= count) break;
        vec2 b = source[i];
        float db = dot(b, normal) + offset;
        if ((da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0)) {
            target[n++] = mix(a, b, da / (da - db));
        }
        if (db >= 0.0) target[n++] = b;
        a = b;
        da = db;
    }
    return n;
}

// Integral of (1, x, y, xy) over the portion of the pixel in this cell.
// Work in cell-local coordinates to avoid large-atlas cancellation.
vec4 cell_moments(vec2 center, vec2 dx, vec2 dy) {
    vec2 radius = 0.5 * (abs(dx) + abs(dy));
    vec2 lo = max(center - radius, vec2(0));
    vec2 hi = min(center + radius, vec2(1));
    if (any(lessThanEqual(hi, lo))) return vec4(0);
    // Front-facing text (including an axis swap) is by far the commonest case.
    // The clipped footprint is a rectangle with separable moments, requiring no
    // polygon arrays, edge loop or plane clipping.
    if ((dx.y == 0.0 && dy.x == 0.0) || (dx.x == 0.0 && dy.y == 0.0)) {
        float area = (hi.x - lo.x) * (hi.y - lo.y);
        vec2 mean = 0.5 * (lo + hi);
        return area * vec4(1, mean.x, mean.y, mean.x * mean.y);
    }
    float det = dx.x * dy.y - dx.y * dy.x;
    if (all(greaterThanEqual(center - radius, vec2(0))) &&
        all(lessThanEqual(center + radius, vec2(1)))) {
        // A complete parallelogram has a known mixed central moment.
        return abs(det) * vec4(1, center.x, center.y,
            center.x * center.y + (dx.x * dx.y + dy.x * dy.y) / 12.0);
    }
    vec2 inverse_x = vec2(dy.y, -dy.x) / det;
    vec2 inverse_y = vec2(-dx.y, dx.x) / det;
    vec2 delta = vec2(0.5) - center;
    if (abs(dot(inverse_x, delta)) + 0.5 * (abs(inverse_x.x) + abs(inverse_x.y)) <= 0.5 &&
        abs(dot(inverse_y, delta)) + 0.5 * (abs(inverse_y.x) + abs(inverse_y.y)) <= 0.5) {
        return vec4(1, 0.5, 0.5, 0.25);
    }
    vec2 a[8];
    vec2 b[8];
    a[0] = center - 0.5 * dx - 0.5 * dy;
    a[1] = center + 0.5 * dx - 0.5 * dy;
    a[2] = center + 0.5 * dx + 0.5 * dy;
    a[3] = center - 0.5 * dx + 0.5 * dy;
    int n = clip_plane(a, 4, vec2(1, 0), 0.0, b);
    n = clip_plane(b, n, vec2(-1, 0), 1.0, a);
    n = clip_plane(a, n, vec2(0, 1), 0.0, b);
    n = clip_plane(b, n, vec2(0, -1), 1.0, a);
    if (n < 3) return vec4(0);
    vec4 m = vec4(0);
    vec2 p = a[n - 1];
    for (int i = 0; i < 8; ++i) {
        if (i >= n) break;
        vec2 q = a[i];
        float cross = p.x * q.y - q.x * p.y;
        m += cross * vec4(0.5, (p.x + q.x) / 6.0, (p.y + q.y) / 6.0,
            (2.0 * p.x * p.y + p.x * q.y + q.x * p.y + 2.0 * q.x * q.y) / 24.0);
        p = q;
    }
    return m * sign(m.x);
}

float sample_corner(ivec2 p, ivec2 size, int level) {
    if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, size))) return 0.0;
    vec2 uv = (vec2(p) + 0.5) / vec2(size);
    if (any(lessThan(uv, v_uv_rect.xy)) || any(greaterThan(uv, v_uv_rect.zw))) return 0.0;
    return texelFetch(u_atlas, p, level).r;
}

float integrate_level(int level, vec2 dx_uv, vec2 dy_uv) {
    ivec2 size = textureSize(u_atlas, level);
    vec2 dx = dx_uv * vec2(size);
    vec2 dy = dy_uv * vec2(size);
    // Integer coordinates are texel centres, where bilinear density changes cell.
    vec2 center = v_uv * vec2(size) - 0.5;
    vec2 radius = 0.5 * (abs(dx) + abs(dy));
    ivec2 first = ivec2(floor(center - radius));
    ivec2 last = ivec2(floor(center + radius));
    // Skip cells beyond this glyph's transparent allocation. In extreme
    // minification the pixel can exceed the allocation; normalization still
    // uses its full area and the outside contribution is exactly zero.
    first = max(first, ivec2(floor(v_uv_rect.xy * vec2(size) - 0.5)) - ivec2(1));
    last = min(last, ivec2(ceil(v_uv_rect.zw * vec2(size) - 0.5)));
    float area = abs(dx.x * dy.y - dx.y * dy.x);
    if (area < 1.0e-8) return textureLod(u_atlas, v_uv, float(level)).r;
    float integral = 0.0;
    for (int y = first.y; y <= last.y; ++y) {
        for (int x = first.x; x <= last.x; ++x) {
            ivec2 cell = ivec2(x, y);
            vec4 m = cell_moments(center - vec2(cell), dx, dy);
            if (m.x <= 0.0) continue;
            float a = sample_corner(cell, size, level);
            float b = sample_corner(cell + ivec2(1, 0), size, level);
            float c = sample_corner(cell + ivec2(0, 1), size, level);
            float d = sample_corner(cell + ivec2(1, 1), size, level);
            integral += dot(vec4(a, b - a, c - a, d - b - c + a), m);
        }
    }
    return clamp(integral / area, 0.0, 1.0);
}

void main() {
    vec2 dx = dFdx(v_uv);
    vec2 dy = dFdy(v_uv);
    ivec2 base_size = textureSize(u_atlas, 0);
    vec2 extent = (abs(dx) + abs(dy)) * vec2(base_size);
    // Levels up to four cannot include a neighboring glyph through the shared
    // 32-texel guard. Normally <=3 cells per axis; beyond this safe mip the
    // exceptional extra cells are integrated explicitly, never silently dropped.
    float max_level = min(4.0, floor(log2(float(max(base_size.x, base_size.y)))));
    float lod = clamp(log2(max(max(extent.x, extent.y), 1.0)), 0.0, max_level);
    int lo = int(floor(lod));
    int hi = min(lo + 1, int(max_level));
    float coverage = integrate_level(lo, dx, dy);
    float blend = fract(lod);
    if (blend > 0.001 && hi != lo) {
        coverage = mix(coverage, integrate_level(hi, dx, dy), blend);
    }
    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
