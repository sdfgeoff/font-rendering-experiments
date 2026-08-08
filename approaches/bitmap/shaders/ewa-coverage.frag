#version 330 core

in vec2 v_uv;
flat in vec4 v_uv_rect;
in vec4 v_color;
out vec4 color;
uniform sampler2D u_atlas;

float atlas_sample(vec2 uv, float lod, vec2 half_texel) {
    return textureLod(u_atlas, clamp(uv, v_uv_rect.xy + half_texel,
                                        v_uv_rect.zw - half_texel), lod).r;
}

void main() {
    vec2 size = vec2(textureSize(u_atlas, 0));
    vec2 dx = dFdx(v_uv) * size;
    vec2 dy = dFdy(v_uv) * size;

    // Eigenvalues of J*transpose(J) are squared footprint-axis lengths.
    float a = dx.x * dx.x + dy.x * dy.x;
    float b = dx.x * dx.y + dy.x * dy.y;
    float c = dx.y * dx.y + dy.y * dy.y;
    float discriminant = sqrt(max((a - c) * (a - c) + 4.0 * b * b, 0.0));
    float major_squared = max(0.5 * (a + c + discriminant), 1.0e-8);
    float minor_squared = max(0.5 * (a + c - discriminant), 1.0e-8);
    float major_length = sqrt(major_squared);
    float minor_length = sqrt(minor_squared);
    // The source atlas already contains antialiased coverage, so match the
    // coverage pyramid's one-level sharpening bias instead of filtering that
    // source footprint twice.
    float lod = max(log2(max(minor_length, 1.0)) - 1.0, 0.0);

    vec2 major_axis = abs(b) > 1.0e-8
        ? normalize(vec2(b, major_squared - a))
        : (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
    float residual_length = sqrt(max(major_squared - minor_squared, 0.0));
    vec2 half_axis_uv = major_axis * (0.5 * residual_length) / size;
    vec2 half_texel = 0.5 * exp2(lod) / size;

    float coverage;
    if (residual_length < 0.75) {
        coverage = atlas_sample(v_uv, lod, half_texel);
    } else {
        coverage = 0.0;
        coverage += 0.045 * atlas_sample(v_uv - 0.875 * half_axis_uv, lod, half_texel);
        coverage += 0.090 * atlas_sample(v_uv - 0.625 * half_axis_uv, lod, half_texel);
        coverage += 0.160 * atlas_sample(v_uv - 0.375 * half_axis_uv, lod, half_texel);
        coverage += 0.205 * atlas_sample(v_uv - 0.125 * half_axis_uv, lod, half_texel);
        coverage += 0.205 * atlas_sample(v_uv + 0.125 * half_axis_uv, lod, half_texel);
        coverage += 0.160 * atlas_sample(v_uv + 0.375 * half_axis_uv, lod, half_texel);
        coverage += 0.090 * atlas_sample(v_uv + 0.625 * half_axis_uv, lod, half_texel);
        coverage += 0.045 * atlas_sample(v_uv + 0.875 * half_axis_uv, lod, half_texel);
    }
    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
