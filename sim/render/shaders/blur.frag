#version 330
// 可分离高斯模糊（9 抽头）；u_dir = 方向 / 分辨率
uniform sampler2D u_tex;
uniform vec2 u_dir;
in vec2 v_uv;
out vec4 fragColor;

void main() {
    vec2 uv = v_uv * 0.5 + 0.5;
    float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 c = texture(u_tex, uv).rgb * w[0];
    for (int i = 1; i < 5; i++) {
        c += texture(u_tex, uv + u_dir * float(i)).rgb * w[i];
        c += texture(u_tex, uv - u_dir * float(i)).rgb * w[i];
    }
    fragColor = vec4(c, 1.0);
}
