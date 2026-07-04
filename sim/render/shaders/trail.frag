#version 330
in float v_alpha;
in vec3 v_color;
out vec4 fragColor;

void main() {
    fragColor = vec4(v_color, v_alpha * 0.45);
}
