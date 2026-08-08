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
    vec2 dx_uv = dFdx(v_uv);
    vec2 dy_uv = dFdy(v_uv);
    vec2 dx = dx_uv * size;
    vec2 dy = dy_uv * size;

    // The smallest singular value bounds the narrow dimension of each of the
    // sixteen sub-footprints. The extra one-level bias compensates for the
    // antialiasing already present in the source coverage atlas.
    float a = dot(dx, dx);
    float b = dot(dx, dy);
    float c = dot(dy, dy);
    float discriminant = sqrt(max((a - c) * (a - c) + 4.0 * b * b, 0.0));
    float minor_length = sqrt(max(0.5 * (a + c - discriminant), 1.0e-8));
    float lod = max(log2(max(minor_length * 0.25, 1.0)) - 1.0, 0.0);
    vec2 half_texel = 0.5 * exp2(lod) / size;

    float coverage;
    if (max(length(dx), length(dy)) < 0.75) {
        coverage = atlas_sample(v_uv, 0.0, 0.5 / size);
    } else {
        coverage = 0.0;
        const vec4 offsets = vec4(-0.375, -0.125, 0.125, 0.375);
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                vec2 sample_uv = v_uv + offsets[x] * dx_uv + offsets[y] * dy_uv;
                coverage += atlas_sample(sample_uv, lod, half_texel);
            }
        }
        coverage *= 0.0625;
    }

    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
