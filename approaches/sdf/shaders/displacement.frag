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

    // J maps a one-pixel screen displacement to atlas design pixels. Its
    // inverse therefore maps the closest-boundary vector into screen pixels.
    vec2 atlas_position = v_uv * atlas_size;
    mat2 jacobian = mat2(dFdx(atlas_position), dFdy(atlas_position));
    float determinant = determinant(jacobian);
    vec2 screen_displacement = abs(determinant) > 1.0e-8
        ? inverse(jacobian) * displacement
        : vec2(0.0);
    float signed_distance = length(screen_displacement)
        * (field.b >= 0.5 ? 1.0 : -1.0);
    float coverage = clamp(signed_distance + 0.5, 0.0, 1.0);
    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
