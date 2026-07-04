#version 330
in vec3 v_color;
out vec4 fragColor;

void main() {
    vec2 d = gl_PointCoord * 2.0 - 1.0;
    float m = smoothstep(1.0, 0.15, length(d));
    fragColor = vec4(v_color, m);
}
