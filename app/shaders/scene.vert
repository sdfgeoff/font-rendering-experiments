#version 330 core

uniform mat4 u_view;
uniform mat4 u_projection;

const vec3 POSITIONS[6] = vec3[6](
    vec3(-0.72, -0.18, 0.18),
    vec3( 0.72, -0.18, 0.18),
    vec3( 0.72,  0.18, 0.18),
    vec3(-0.72, -0.18, 0.18),
    vec3( 0.72,  0.18, 0.18),
    vec3(-0.72,  0.18, 0.18)
);

void main() {
    gl_Position = u_projection * u_view * vec4(POSITIONS[gl_VertexID], 1.0);
}
