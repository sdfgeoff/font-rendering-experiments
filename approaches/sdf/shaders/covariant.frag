#version 330 core

in vec2 v_uv;
flat in vec4 v_uv_rect;
in vec4 v_color;
out vec4 color;
uniform sampler2D u_distance;
uniform sampler2D u_angle;

const float SPREAD = 12.0;
const float TAU = 6.28318530718;

void main() {
    ivec2 integer_size = textureSize(u_distance, 0);
    vec2 size = vec2(integer_size);
    vec2 uv = clamp(v_uv, v_uv_rect.xy + 0.5 / size,
                          v_uv_rect.zw - 0.5 / size);
    float design_distance = (texture(u_distance, uv).r - 0.5) * (2.0 * SPREAD);

    ivec2 cell = clamp(ivec2(floor(uv * size)), ivec2(0), integer_size - 1);
    float angle = (texelFetch(u_angle, cell, 0).r - 0.5) * TAU;
    vec2 normal = vec2(cos(angle), sin(angle));

    vec2 atlas_position = v_uv * size;
    mat2 jacobian = mat2(dFdx(atlas_position), dFdy(atlas_position));
    float gradient_length = length(transpose(jacobian) * normal);
    float screen_distance = design_distance / max(gradient_length, 1.0e-8);
    float coverage = clamp(screen_distance + 0.5, 0.0, 1.0);
    float alpha = coverage * v_color.a;
    color = vec4(v_color.rgb * alpha, alpha);
}
