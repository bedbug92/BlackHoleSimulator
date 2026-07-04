#version 330
// 泛光第一步：提取 HDR 场景中的亮部（软阈值）
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 fragColor;

void main() {
    vec3 c = texture(u_tex, v_uv * 0.5 + 0.5).rgb;
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    fragColor = vec4(c * smoothstep(0.65, 1.35, l), 1.0);
}
