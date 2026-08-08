#version 330 core

in vec2 v_uv;
flat in vec4 v_uv_rect;
in vec4 v_color;
out vec4 color;
uniform sampler2D u_atlas;

const float SPREAD = 12.0;

void main() {
    vec2 atlas_size = vec2(textureSize(u_atlas, 0));
    vec2 uv = clamp(v_uv, v_uv_rect.xy + 0.5 / atlas_size,
                          v_uv_rect.zw - 0.5 / atlas_size);
    vec3 field = texture(u_atlas, uv).rgb;

    // Atlas coordinates run downwards in y. The stored vector is in the
    // outline's conventional upward-y design coordinates.
    vec2 displacement = (field.rg - 0.5) * (2.0 * SPREAD);
    displacement.y = -displacement.y;

    // J maps a one-pixel screen displacement to atlas design pixels. A signed
    // distance gradient transforms covariantly as transpose(J) * normal, so
    // dividing design distance by that gradient length gives a locally exact
    // screen distance for a straight edge under any affine transform.
    vec2 atlas_position = v_uv * atlas_size;
    mat2 jacobian = mat2(dFdx(atlas_position), dFdy(atlas_position));
    float design_distance = length(displacement);
    vec2 normal = design_distance > 1.0e-8
        ? displacement / design_distance
        : vec2(1.0, 0.0);
    float gradient_length = length(transpose(jacobian) * normal);
    float signed_distance = design_distance / max(gradient_length, 1.0e-8)
        * (field.b >= 0.5 ? 1.0 : -1.0);
    float coverage = clamp(signed_distance + 0.5, 0.0, 1.0);
    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
