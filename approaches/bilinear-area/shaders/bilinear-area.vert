#version 330 core

layout(location=0) in vec4 i_rect;
layout(location=1) in vec4 i_uv;
layout(location=2) in vec4 i_model_row0;
layout(location=3) in vec4 i_model_row1;
layout(location=4) in vec4 i_model_row2;
layout(location=5) in vec4 i_color;
uniform vec2 u_viewport;
uniform mat4 u_view;
uniform mat4 u_projection;
out vec2 v_uv;
flat out vec4 v_uv_rect;
out vec4 v_color;

void main() {
    const vec2 corners[6] = vec2[6](
        vec2(0,0), vec2(1,0), vec2(1,1),
        vec2(0,0), vec2(1,1), vec2(0,1)
    );
    vec2 corner = corners[gl_VertexID];
    vec2 base = i_rect.xy + corner * i_rect.zw;
    mat4 model = transpose(mat4(i_model_row0, i_model_row1, i_model_row2, vec4(0,0,0,1)));
    mat4 mvp = u_projection * u_view * model;
    vec4 clip = mvp * vec4(base, 0, 1);
    // Exact projective Jacobian at this corner, converted to screen pixels.
    vec2 sx = (mvp[0].xy * clip.w - clip.xy * mvp[0].w) /
              max(clip.w * clip.w, 1.0e-16) * u_viewport * 0.5;
    vec2 sy = (mvp[1].xy * clip.w - clip.xy * mvp[1].w) /
              max(clip.w * clip.w, 1.0e-16) * u_viewport * 0.5;
    float determinant = max(abs(sx.x * sy.y - sx.y * sy.x), 1.0e-8);
    vec2 padding = 0.75 * vec2(abs(sy.x) + abs(sy.y), abs(sx.x) + abs(sx.y)) / determinant;
    vec2 expanded = base + (corner * 2.0 - 1.0) * sign(i_rect.zw) * padding;
    gl_Position = mvp * vec4(expanded, 0, 1);
    v_uv = i_uv.xy + ((expanded - i_rect.xy) / i_rect.zw) * (i_uv.zw - i_uv.xy);
    v_uv_rect = i_uv;
    v_color = i_color;
}
