#version 330
// 最终合成：HDR 场景 + 泛光 → 色调映射 → gamma → 抖动（消除暗部色带）
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_bloom_strength;
in vec2 v_uv;
out vec4 fragColor;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

void main() {
    vec2 uv = v_uv * 0.5 + 0.5;
    vec3 col = texture(u_scene, uv).rgb
             + texture(u_bloom, uv).rgb * u_bloom_strength;
    col = 1.0 - exp(-col * 1.7);          // 曝光型色调映射
    col = pow(col, vec3(1.0 / 2.2));      // gamma
    col += (hash12(gl_FragCoord.xy) - 0.5) / 255.0;   // 抖动
    fragColor = vec4(col, 1.0);
}
