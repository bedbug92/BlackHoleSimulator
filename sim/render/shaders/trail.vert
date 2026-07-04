#version 330
// 粒子视路径轨迹线段（逐顶点透明度 + 频移颜色）
uniform mat4 u_mvp;
in vec3 in_pos;
in float in_alpha;
in vec3 in_color;
out float v_alpha;
out vec3 v_color;

void main() {
    v_alpha = in_alpha;
    v_color = in_color;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
