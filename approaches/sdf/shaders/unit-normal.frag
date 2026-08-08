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
    vec2 normal = field.rg * 2.0 - 1.0;
    normal.y = -normal.y;
    float normal_length = length(normal);
    normal = normal_length > 1.0e-5 ? normal / normal_length : vec2(1.0, 0.0);

    float design_distance = (field.b - 0.5) * (2.0 * SPREAD);
    vec2 atlas_position = v_uv * atlas_size;
    mat2 jacobian = mat2(dFdx(atlas_position), dFdy(atlas_position));
    float gradient_length = length(transpose(jacobian) * normal);
    float screen_distance = design_distance / max(gradient_length, 1.0e-8);
    float coverage = clamp(screen_distance + 0.5, 0.0, 1.0);
    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
