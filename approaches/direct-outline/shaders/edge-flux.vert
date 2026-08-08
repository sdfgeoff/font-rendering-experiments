#version 330 core
layout(location=0) in vec4 i_bounds;
layout(location=1) in vec4 i_range;
layout(location=2) in vec4 i_model_row0;
layout(location=3) in vec4 i_model_row1;
layout(location=4) in vec4 i_model_row2;
layout(location=5) in vec4 i_color;
uniform vec2 u_viewport;
uniform mat4 u_view;
uniform mat4 u_projection;
out vec2 v_font_pos;
out vec4 v_color;
flat out int v_segment_start;
flat out int v_segment_count;
#ifdef PACKED_SEGMENTS
flat out vec4 v_glyph_bounds;
#endif

void main() {
    const vec2 corners[6] = vec2[6](
        vec2(0,0), vec2(1,0), vec2(1,1),
        vec2(0,0), vec2(1,1), vec2(0,1)
    );
    vec2 corner = corners[gl_VertexID];
    vec2 base = mix(i_bounds.xy, i_bounds.zw, corner);
    mat4 model = transpose(mat4(
        i_model_row0, i_model_row1, i_model_row2, vec4(0.0, 0.0, 0.0, 1.0)
    ));
    mat4 mvp = u_projection * u_view * model;
    vec4 clip = mvp * vec4(base, 0.0, 1.0);
    vec4 clip_x = mvp * vec4(base + vec2(1.0, 0.0), 0.0, 1.0);
    vec4 clip_y = mvp * vec4(base + vec2(0.0, 1.0), 0.0, 1.0);
    vec2 sx = (clip_x.xy / clip_x.w - clip.xy / clip.w) * u_viewport * 0.5;
    vec2 sy = (clip_y.xy / clip_y.w - clip.xy / clip.w) * u_viewport * 0.5;
    float determinant = max(abs(sx.x * sy.y - sx.y * sy.x), 1.0e-8);
    vec2 padding = 0.75 * vec2(
        abs(sy.x) + abs(sy.y),
        abs(sx.x) + abs(sx.y)
    ) / determinant;
    v_font_pos = base + (corner * 2.0 - 1.0) * padding;
    gl_Position = mvp * vec4(v_font_pos, 0.0, 1.0);
    v_color = i_color;
    v_segment_start = int(i_range.x + 0.5);
    v_segment_count = int(i_range.y + 0.5);
#ifdef PACKED_SEGMENTS
    v_glyph_bounds = i_bounds;
#endif
}
