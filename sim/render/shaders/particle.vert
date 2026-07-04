#version 330
// 粒子点精灵（透视衰减大小 + 逐粒子频移颜色）
uniform mat4 u_mvp;
in vec3 in_pos;
in vec3 in_color;
out vec3 v_color;

void main() {
    v_color = in_color;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
    float w = max(gl_Position.w, 0.5);
    gl_PointSize = clamp(140.0 / w, 2.0, 9.0);
}
