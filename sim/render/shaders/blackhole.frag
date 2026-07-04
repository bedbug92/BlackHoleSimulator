#version 330
// ============================================================
// 史瓦西黑洞光线积分渲染器
//
// 原理：球对称时空中每条光线位于「视线与黑洞中心构成的平面」内，
// 在该平面内对光线 Binet 方程  u'' + u = 3Mu²  （u = 1/r，M = 1）
// 做定角步长 RK4 积分。这是史瓦西渲染的标准平面技巧，比全 3D
// 测地线积分快数倍。
//
// 克尔扩展点：u_spin 已预留。克尔时空没有平面轨迹技巧，
// 需改为 Boyer-Lindquist 坐标下的全 3D 测地线积分。
// ============================================================

uniform vec2  u_resolution;    // 渲染目标像素尺寸
uniform vec3  u_cam_pos;       // 相机位置（M 单位）
uniform vec3  u_cam_right;
uniform vec3  u_cam_up;
uniform vec3  u_cam_fwd;
uniform float u_tan_half_fov;
uniform float u_time;          // 模拟时间（M 单位），驱动吸积盘差速旋转
uniform int   u_max_steps;     // 光线积分步数上限
uniform float u_disk_inner;    // 吸积盘内半径（M）
uniform float u_disk_outer;
uniform float u_disk_bright;
uniform float u_lensing;       // 效应开关（1/0）：引力透镜
uniform float u_doppler;       //               多普勒集束
uniform float u_redshift;      //               引力红移
uniform float u_disk_on;       //               吸积盘
uniform float u_spin;          // 预留：克尔自旋 a/M（本版未使用）
uniform int   u_cam_mode;      // 0 静态轨道相机；1 E=1 径向自由落体（坠入）；
                               // 2 共动相机（骑乘测地线粒子，仅视界外）
uniform float u_cam_v;         // 坠入模式：√(2M/r)（视界内 > 1，仍为正则参量）
uniform vec3  u_cam_vel;       // 骑乘模式：静态观察者测得的相机 3-速度（世界系）
uniform float u_binary;        // 双黑洞模式（Majumdar-Papapetrou 度规）
uniform vec3  u_bh1_pos;       // 两黑洞位置（各向同性笛卡尔坐标）与质量
uniform vec3  u_bh2_pos;
uniform float u_bh1_m;
uniform float u_bh2_m;
uniform float u_binary_tidal;  // 潮汐相互作用强度（0 关闭，1 物理，>1 夸张）
uniform vec3  u_bh1_tint;      // 两洞吸积盘色调
uniform vec3  u_bh2_tint;
uniform int   u_bp_count;      // 双洞间测试粒子数（作为发光球送入光线积分，
uniform vec3  u_bp_pos[32];    // 从而自动获得完整 MP 引力透镜）
uniform vec3  u_bp_col[32];

in vec2 v_uv;
out vec4 fragColor;

const float PI = 3.14159265358979;
const float DPHI = 0.035;      // 角步长（弧度）

// ---------------- 哈希与噪声 ----------------
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 hash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 s = f * f * (3.0 - 2.0 * f);
    float a = hash12(i);
    float b = hash12(i + vec2(1.0, 0.0));
    float c = hash12(i + vec2(0.0, 1.0));
    float d = hash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

float fbm(vec2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 5; i++) {
        v += a * vnoise(p);
        p = p * 2.03 + vec2(17.3, 9.1);
        a *= 0.5;
    }
    return v;
}

// ---------------- 程序化星空 ----------------
vec3 starfield(vec3 d) {
    vec3 col = vec3(0.0);
    // 三层不同密度/亮度的星点（基于方向的 3D 网格哈希）
    for (int layer = 0; layer < 3; layer++) {
        float scale = 26.0 * pow(1.9, float(layer));
        vec3 p = d * scale;
        vec3 id = floor(p);
        vec3 fr = fract(p) - 0.5;
        vec3 h = hash33(id);
        vec3 offs = (h - 0.5) * 0.7;
        float dist = length(fr - offs);
        float sel = smoothstep(0.90, 0.98, h.x);        // 只有少数格子有星
        float core = exp(-dist * dist * 180.0);
        vec3 tint = mix(vec3(1.0, 0.82, 0.65), vec3(0.68, 0.80, 1.0), h.y);
        col += tint * core * sel * (0.5 + 1.6 * h.z);
    }
    // 银河亮带 + 星云噪声（避免使用 atan 以免出现接缝）
    vec3 mwn = normalize(vec3(0.32, 1.0, 0.20));        // 银道面法线
    float band = exp(-pow(dot(d, mwn), 2.0) * 20.0);
    float neb = fbm(vec2(d.x - d.z * 1.7, d.y * 2.0 + d.z) * 4.0 + 7.0);
    col += band * (0.05 + 0.22 * neb * neb) * vec3(0.62, 0.66, 0.85);
    col += band * 0.03 * vec3(0.9, 0.75, 0.6);
    return col;
}

// ---------------- 黑体色温渐变 ----------------
vec3 bb_ramp(float t) {
    // t≈0 暗红 → 0.4 橙 → 0.7 暖白 → 1.0 蓝白
    t = clamp(t, 0.0, 1.4);
    vec3 c1 = vec3(0.95, 0.15, 0.02);
    vec3 c2 = vec3(1.00, 0.55, 0.15);
    vec3 c3 = vec3(1.00, 0.93, 0.78);
    vec3 c4 = vec3(0.78, 0.88, 1.00);
    vec3 c = mix(c1, c2, smoothstep(0.0, 0.4, t));
    c = mix(c, c3, smoothstep(0.4, 0.75, t));
    c = mix(c, c4, smoothstep(0.75, 1.15, t));
    return c;
}

// 无接缝的极坐标条纹噪声：两份错开半圈的样本按角度权重混合
float ring_noise(float r, float ang01) {
    float a1 = ang01 * 7.0;
    float a2 = fract(ang01 + 0.5) * 7.0;
    float n1 = fbm(vec2(r * 3.1, a1));
    float n2 = fbm(vec2(r * 3.1 + 31.7, a2));
    float w = abs(ang01 - 0.5) * 2.0;    // 0.5 处用 n1，接缝处用 n2
    return mix(n1, n2, w);
}

// ---------------- 吸积盘发光 ----------------
// hit: 穿越点（世界坐标）；ray_dir: 光子传播方向（背离相机）
// g_cam: 相机处频移因子 ω_观测/E_光子（静态相机 1/√f_c，坠入相机 1/(1+μv)）
vec3 disk_emission(vec3 hit, vec3 ray_dir, float g_cam, out float alpha) {
    float r = length(hit);
    float x = (r - u_disk_inner) / max(u_disk_outer - u_disk_inner, 0.001);

    // 开普勒差速旋转：Ω = r^-1.5，气体共动角
    float omega = pow(r, -1.5);
    float ang = atan(hit.z, hit.x) + omega * u_time;
    float ang01 = fract(ang / (2.0 * PI));
    float n = ring_noise(r, ang01);

    // 径向亮度/温度轮廓（内热外冷）
    float base = pow(clamp(u_disk_inner / r, 0.0, 1.0), 2.0);
    float fade_in = smoothstep(u_disk_inner, u_disk_inner * 1.06, r);
    float fade_out = 1.0 - smoothstep(0.72, 1.0, x);
    float t_base = 1.05 * pow(clamp(u_disk_inner / r, 0.0, 1.0), 0.75);

    // 相对论效应：多普勒集束 + 引力红移（g 因子）
    float v = min(1.0 / sqrt(max(r - 2.0, 0.3)), 0.85);   // 局域轨道速度（c）
    vec3 vdir = normalize(cross(vec3(0.0, 1.0, 0.0), hit)); // 逆时针（+y 俯视）
    float gamma = 1.0 / sqrt(1.0 - v * v);
    float vlos = v * dot(vdir, -ray_dir);                 // 朝向相机为正
    float g_dop = 1.0 / (gamma * (1.0 - vlos));
    g_dop = mix(1.0, g_dop, u_doppler);
    float g_grav = sqrt(max(1.0 - 2.0 / r, 0.0)) * g_cam;
    g_grav = mix(1.0, g_grav, u_redshift);
    float g = g_dop * g_grav;

    // 观测亮度 ∝ g³（相对论集束），颜色随 g 移动色温
    float lum = u_disk_bright * base * fade_in * fade_out
                * (0.4 + 0.9 * n) * pow(g, 3.0);
    vec3 col = bb_ramp(t_base * g) * lum;

    alpha = clamp(0.85 * fade_in * fade_out * (0.55 + 0.6 * n), 0.0, 1.0);
    return col;
}

// ==================== 双黑洞（Majumdar-Papapetrou 精确度规）====================
// MP 度规是多个极端带电黑洞静态平衡的精确解：
//   ds² = -U⁻²dt² + U²dx²，U = 1 + Σ mᵢ/|x-xᵢ|（各向同性笛卡尔坐标）
// 零测地线（E = 1）：dx/dλ = p/U²，dp/dλ = 2U∇U，零性约束 |p| = U²。
// 静态红移精确为 g = U_相机/U_发射。视界在此坐标中收缩为坐标点，
// 以 |x-xᵢ| < 0.12·mᵢ 判捕获。互绕动画为准静态近似（CPU 侧转动两心）。

float mp_U(vec3 x) {
    return 1.0 + u_bh1_m / max(length(x - u_bh1_pos), 1e-4)
               + u_bh2_m / max(length(x - u_bh2_pos), 1e-4);
}

vec3 mp_gradU(vec3 x) {
    vec3 d1 = x - u_bh1_pos;
    vec3 d2 = x - u_bh2_pos;
    float r1 = max(length(d1), 1e-4);
    float r2 = max(length(d2), 1e-4);
    return -u_bh1_m * d1 / (r1 * r1 * r1)
           - u_bh2_m * d2 / (r2 * r2 * r2);
}

// 单个洞的吸积盘发光：半径以该洞质量为单位（滑块通用）
// 单洞吸积盘发光。cpos/m 为本洞，comp_pos/comp_m 为伴洞（潮汐源），tint 色调。
// 「双洞共同影响」体现在三处：① 引力红移 g_grav 用 MP 双洞势 mp_U（伴洞
// 附近变暗变红，本就精确）；② 洛希瓣潮汐截断（伴洞越近盘外缘被切得越小）；
// ③ m=2 潮汐形变 + 近侧潮汐加热（盘被拉成朝向伴洞的花生形并在近侧增亮）。
vec3 binary_disk_emission(vec3 hit, vec3 seg_dir, vec3 cpos, float m,
                          vec3 comp_pos, float comp_m, vec3 tint,
                          float u_cam, out float alpha) {
    vec3 rel = hit - cpos;
    float rho = length(rel) / m;
    float td = u_binary_tidal;

    // 盘面内的连线方向与方位余弦：+1 朝向伴洞，-1 背离
    vec3 tocomp = comp_pos - cpos;
    vec2 cdir = normalize(tocomp.xz + vec2(1e-6, 0.0));
    vec2 pdir = normalize(rel.xz + vec2(1e-6, 0.0));
    float cost = dot(pdir, cdir);
    float axis = cost * cost;                    // 沿连线轴 =1，垂直 =0

    // 洛希瓣半径（Eggleton 近似，以本洞 m 为单位）→ 潮汐截断外缘
    float q = m / max(comp_m, 1e-3);
    float q23 = pow(q, 0.6667), q13 = pow(q, 0.3333);
    float rL = length(tocomp) * 0.49 * q23 / (0.6 * q23 + log(1.0 + q13));
    float lobe = mix(u_disk_outer, min(u_disk_outer, rL / m), td);
    // m=2 潮汐拉伸：沿连线轴外推、垂直方向收紧 → 花生形外缘
    float r_edge = max(lobe * (1.0 + td * 0.35 * (axis - 0.30)),
                       u_disk_inner + 0.5);

    float om = pow(rho, -1.5) / m;
    float ang = atan(rel.z, rel.x) + om * u_time;
    float ang01 = fract(ang / (2.0 * PI));
    float n = ring_noise(rho, ang01);
    // 双臂潮汐旋臂（对数螺旋，随潮汐强度在外盘显现）
    float arm = 0.5 + 0.5 * cos(2.0 * (ang - 0.5 * log(max(rho, 0.5))));
    n = mix(n, n * (0.6 + 0.9 * arm),
            td * 0.5 * smoothstep(0.4, 1.0, rho / r_edge));

    float base = pow(clamp(u_disk_inner / rho, 0.0, 1.0), 2.0);
    float fade_in = smoothstep(u_disk_inner, u_disk_inner * 1.06, rho);
    float fade_out = 1.0 - smoothstep(0.72 * r_edge, r_edge, rho);
    float t_base = 1.05 * pow(clamp(u_disk_inner / rho, 0.0, 1.0), 0.75);

    // 近伴洞侧潮汐加热：朝伴洞的外缘因潮汐力增温增亮
    float heat = td * max(cost, 0.0) * smoothstep(0.4, 1.0, rho / r_edge);
    t_base *= 1.0 + 0.6 * heat;

    // 多普勒用平直近似开普勒速度；静态红移用 MP 精确式 U_cam/U_hit（含双洞）
    float v = min(inversesqrt(max(rho - 2.0, 0.3)), 0.85);
    vec3 vdir = normalize(cross(vec3(0.0, 1.0, 0.0), rel));
    float gamma = inversesqrt(1.0 - v * v);
    float vlos = v * dot(vdir, -seg_dir);
    float g_dop = mix(1.0, 1.0 / (gamma * (1.0 - vlos)), u_doppler);
    float g_grav = mix(1.0, u_cam / mp_U(hit), u_redshift);
    float g = g_dop * g_grav;

    float lum = u_disk_bright * base * fade_in * fade_out
                * (0.4 + 0.9 * n) * pow(g, 3.0) * (1.0 + 1.4 * heat);
    alpha = clamp(0.85 * fade_in * fade_out * (0.55 + 0.6 * n), 0.0, 1.0);
    return bb_ramp(t_base * g) * lum * tint;
}

vec3 binary_render(vec3 P, vec3 dir) {
    float Ucam = mp_U(P);
    vec3 x = P;
    vec3 p = dir * Ucam * Ucam;              // |p| = U²（E = 1）
    float bend = u_lensing;                  // 0 → 直线传播

    float jitter = 0.25 + 0.75 * hash12(gl_FragCoord.xy);
    vec3 col = vec3(0.0);
    float alpha_acc = 0.0;
    float path_s = 0.0;
    bool captured = false;
    vec3 prev = x;

    for (int i = 0; i < 900; i++) {
        if (i >= u_max_steps + 240) { captured = true; break; }

        float dc1 = length(x - u_bh1_pos);
        float dc2 = length(x - u_bh2_pos);
        if (min(dc1 / u_bh1_m, dc2 / u_bh2_m) < 0.12) {
            captured = true;                 // 视界坐标点附近，冻结判黑
            break;
        }

        float uu = mp_U(x);
        float speed = length(p) / (uu * uu);
        float h = clamp(0.07 * min(dc1, dc2), 0.02, 3.0) / max(speed, 1e-6);
        if (i == 0) h *= jitter;

        // RK4：状态 (x, p)
        vec3 k1x = p / (uu * uu);
        vec3 k1p = 2.0 * bend * uu * mp_gradU(x);
        vec3 xB = x + 0.5 * h * k1x;
        vec3 pB = p + 0.5 * h * k1p;
        float uB = mp_U(xB);
        vec3 k2x = pB / (uB * uB);
        vec3 k2p = 2.0 * bend * uB * mp_gradU(xB);
        vec3 xC = x + 0.5 * h * k2x;
        vec3 pC = p + 0.5 * h * k2p;
        float uC = mp_U(xC);
        vec3 k3x = pC / (uC * uC);
        vec3 k3p = 2.0 * bend * uC * mp_gradU(xC);
        vec3 xD = x + h * k3x;
        vec3 pD = p + h * k3p;
        float uD = mp_U(xD);
        vec3 k4x = pD / (uD * uD);
        vec3 k4p = 2.0 * bend * uD * mp_gradU(xD);
        x += h * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0;
        p += h * (k1p + 2.0 * k2p + 2.0 * k3p + k4p) / 6.0;

        path_s += length(x - prev);

        // 每个洞一个吸积盘（共享 y = 0 盘面，厚度与半径按 mᵢ 缩放）
        if (u_disk_on > 0.5 && path_s > 0.7) {
            for (int k = 0; k < 2; k++) {
                vec3 cpos = (k == 0) ? u_bh1_pos : u_bh2_pos;
                float m = (k == 0) ? u_bh1_m : u_bh2_m;
                vec3 comp = (k == 0) ? u_bh2_pos : u_bh1_pos;
                float cm = (k == 0) ? u_bh2_m : u_bh1_m;
                vec3 tint = (k == 0) ? u_bh1_tint : u_bh2_tint;
                float H = 0.22 * m;
                float y0 = prev.y, y1 = x.y;
                float t0_, t1_;
                if (abs(y1 - y0) < 1e-6) {
                    t0_ = 0.0;
                    t1_ = (abs(y0) < H) ? 1.0 : 0.0;
                } else {
                    float ta = (-H - y0) / (y1 - y0);
                    float tb = ( H - y0) / (y1 - y0);
                    t0_ = clamp(min(ta, tb), 0.0, 1.0);
                    t1_ = clamp(max(ta, tb), 0.0, 1.0);
                }
                if (t1_ > t0_) {
                    vec3 hp = mix(prev, x, 0.5 * (t0_ + t1_));
                    float rho = length(hp - cpos) / m;
                    // 外界放宽到 1.3×：潮汐拉伸可把盘外缘沿连线轴外推
                    if (rho > u_disk_inner && rho < u_disk_outer * 1.3) {
                        float w = (t1_ - t0_) * length(x - prev) / (2.0 * H);
                        float aa;
                        vec3 cd = binary_disk_emission(
                            hp, normalize(x - prev), cpos, m,
                            comp, cm, tint, Ucam, aa);
                        float aseg = 1.0 - exp(-2.6 * aa * w);
                        col += (1.0 - alpha_acc) * cd * min(w, 3.0);
                        alpha_acc += (1.0 - alpha_acc) * aseg;
                    }
                }
            }
            if (alpha_acc > 0.985) break;
        }

        // 测试粒子作为自发光小球：光线段掠过粒子即叠加辉光。这样粒子
        // 与吸积盘/背景走同一套光线积分，自动获得引力透镜（黑影边缘
        // 滑过、多重像），无需单独求解「源→相机」的零测地线边值问题。
        if (u_bp_count > 0) {
            vec3 ab = x - prev;
            float abab = max(dot(ab, ab), 1e-9);
            for (int j = 0; j < 32; j++) {
                if (j >= u_bp_count) break;
                vec3 pc = u_bp_pos[j];
                float t = clamp(dot(pc - prev, ab) / abab, 0.0, 1.0);
                vec3 cl = prev + t * ab;
                float d2 = dot(pc - cl, pc - cl);
                float glow = exp(-d2 / 0.05);                // 半径 ~0.22M 的亮点
                if (glow > 0.004)
                    col += (1.0 - alpha_acc) * u_bp_col[j] * glow * 1.7;
            }
        }
        prev = x;

        if (dot(x, x) > 14400.0 && dot(x, p) > 0.0) break;   // r > 120 逃逸
    }

    if (!captured && alpha_acc <= 0.98) {
        col += (1.0 - alpha_acc) * starfield(normalize(p));
    }
    return col;
}

// ==================== 克尔（旋转黑洞）3D 光线积分 ====================
// Boyer-Lindquist 坐标 + Mino 时间 λ'（dλ = Σ dλ'）：r 与 θ 方程解耦成
// 两个独立的二阶方程 r'' = ½dR/dr、θ'' = ½dΘ/dθ，天然免除转折点
// 开方符号翻转问题。方位角约定 φ = atan(-z, x)，使 φ 增大方向与
// 吸积盘/粒子的旋转方向一致（顺行 = 自旋方向，自旋轴 = 世界 +y）。
// 相机用 ZAMO（零角动量观察者）标架，按 ω_相机 = 1 归一化，
// 因此盘的频移因子就是 g = 1/[u^t_气体·(E - Ω L)]，精确含全部效应。

vec3 kerr_world(float r, float cth, float sth, float ph) {
    float sca = sqrt(r * r + u_spin * u_spin);
    return vec3(sca * sth * cos(ph), r * cth, -sca * sth * sin(ph));
}

void kerr_rhs(float r, float th, float E, float L, float K,
              out float ar, out float ath, out float dph) {
    float a = u_spin;
    float delta = r * r - 2.0 * r + a * a;
    float P_ = E * (r * r + a * a) - a * L;
    ar = 2.0 * r * E * P_ - (r - 1.0) * K;      // ½ dR/dr
    float s = sin(th), c = cos(th);
    float s2 = max(s * s, 1e-8);
    ath = c * (L * L / (s2 * s) - a * a * E * E * s);   // ½ dΘ/dθ
    dph = a * P_ / delta + L / s2 - a * E;
}

vec3 kerr_disk_emission(float r, float ph, float E, float L, out float alpha) {
    float a = u_spin;
    float x = (r - u_disk_inner) / max(u_disk_outer - u_disk_inner, 0.001);

    float om = 1.0 / (pow(r, 1.5) + a);          // 顺行开普勒 Ω = 1/(r^{3/2}+a)
    float ang = ph - om * u_time;                // 共动角（φ 增大 = 气体方向）
    float ang01 = fract(ang / (2.0 * PI));
    float n = ring_noise(r, ang01);

    float base = pow(clamp(u_disk_inner / r, 0.0, 1.0), 2.0);
    float fade_in = smoothstep(u_disk_inner, u_disk_inner * 1.06, r);
    float fade_out = 1.0 - smoothstep(0.72, 1.0, x);
    float t_base = 1.05 * pow(clamp(u_disk_inner / r, 0.0, 1.0), 0.75);

    // 精确 g 因子（ZAMO 相机 ω = 1）：g_总 = 1/[u^t_em (E - Ω L)]，
    // 拆出静态观察者引力部分 √(1-2/r)/E 供教学开关独立控制
    float gtt = -(1.0 - 2.0 / r);
    float gtp = -2.0 * a / r;
    float gpp = r * r + a * a + 2.0 * a * a / r;
    float ut_em = inversesqrt(max(-(gtt + 2.0 * om * gtp + om * om * gpp), 1e-4));
    float g_tot = 1.0 / max(ut_em * (E - om * L), 0.02);
    float ggr = sqrt(max(1.0 - 2.0 / r, 0.0)) / max(E, 0.05);
    float gdo = g_tot / max(ggr, 1e-3);
    float g = mix(1.0, gdo, u_doppler) * mix(1.0, ggr, u_redshift);

    float lum = u_disk_bright * base * fade_in * fade_out
                * (0.4 + 0.9 * n) * pow(g, 3.0);
    vec3 cc = bb_ramp(t_base * g) * lum;
    alpha = clamp(0.85 * fade_in * fade_out * (0.55 + 0.6 * n), 0.0, 1.0);
    return cc;
}

vec3 kerr_render(vec3 Pw, vec3 dir) {
    float a = u_spin;
    float a2 = a * a;
    float r_hor = 1.0 + sqrt(max(1.0 - a2, 0.0));

    // ---- 世界坐标 → Boyer-Lindquist（扁椭球反解）----
    float R2 = dot(Pw, Pw);
    float half_ = 0.5 * (R2 - a2);
    float r2 = half_ + sqrt(half_ * half_ + a2 * Pw.y * Pw.y);
    float r = sqrt(r2);
    float th = acos(clamp(Pw.y / r, -1.0, 1.0));
    float ph = atan(-Pw.z, Pw.x);

    float s = sin(th), c = cos(th);
    float sca = sqrt(r2 + a2);

    // 局域正交方向分解（相机在弱场区，平直近似即可）
    vec3 er_ = normalize(vec3(r / sca * s * cos(ph), c, -r / sca * s * sin(ph)));
    vec3 eph = vec3(-sin(ph), 0.0, -cos(ph));
    vec3 eth = cross(eph, er_);
    float nr = dot(dir, er_);
    float nth = dot(dir, eth);
    float nph = dot(dir, eph);

    // ---- ZAMO 标架 → 守恒量 E、L、卡特常数 Q ----
    float sig = r2 + a2 * c * c;
    float delta = r2 - 2.0 * r + a2;
    float s2 = max(s * s, 1e-8);
    float A_ = (r2 + a2) * (r2 + a2) - a2 * delta * s2;
    float alpha_z = sqrt(delta * sig / A_);
    float omz = 2.0 * a * r / A_;
    float pt_up = 1.0 / alpha_z;
    float pph0 = omz / alpha_z;                     // 方向无关部分
    float pph_up = pph0 + nph * sqrt(sig / A_) / sqrt(s2);
    float E = (1.0 - 2.0 * r / sig) * pt_up + (2.0 * a * r * s2 / sig) * pph_up;
    float L = -(2.0 * a * r * s2 / sig) * pt_up + (A_ * s2 / sig) * pph_up;
    float pth = nth * sqrt(sig);
    float Q = pth * pth + c * c * (L * L / s2 - a2 * E * E);
    float K = (L - a * E) * (L - a * E) + Q;
    // 轨迹用正向追踪光线的 (E, L, K)——过同一点、切向 ±d̂ 的测地线是
    // 同一条曲线；但频移必须用「被观测光子」（传播方向 = -视线）的
    // 守恒量。E、L 对方向分量仿射 ⇒ 翻转方向即 E_s = 2E₀ - E：
    float E0 = (1.0 - 2.0 * r / sig) * pt_up + (2.0 * a * r * s2 / sig) * pph0;
    float L0 = -(2.0 * a * r * s2 / sig) * pt_up + (A_ * s2 / sig) * pph0;
    float Es = 2.0 * E0 - E;
    float Ls = 2.0 * L0 - L;

    // Mino 时间下的速度分量
    float vr = nr * sqrt(delta * sig);       // dr/dλ' = Δ p_r
    float vth = pth;                         // dθ/dλ' = p_θ

    float jitter = 0.25 + 0.75 * hash12(gl_FragCoord.xy);
    vec3 col = vec3(0.0);
    float alpha_acc = 0.0;
    float path_s = 0.0;
    bool captured = false;
    vec3 prev_w = Pw;
    float prev_r = r, prev_ph = ph;

    for (int i = 0; i < 900; i++) {
        // 预算耗尽视为捕获：BL 坐标在视界附近 φ' 发散、步长趋零，
        // 耗尽预算的光线几乎都停滞在视界边缘（或被光子轨道困住），
        // 判黑是正确视觉；若漏到天空采样会在黑影内留下噪点弧
        if (i >= u_max_steps + 240) { captured = true; break; }

        float ar, ath, dph;
        kerr_rhs(r, th, E, L, K, ar, ath, dph);
        // 自适应步长：限制每步 Δr、Δθ、Δφ
        float h = 1.0 / (abs(vr) / (0.22 + 0.06 * r) + abs(vth) / 0.030
                         + abs(dph) / 0.045 + 1.0);
        if (i == 0) h *= jitter;

        // RK4：状态 (r, vr, θ, vθ, φ)
        float k1r = vr, k1vr = ar, k1t = vth, k1vt = ath, k1p = dph;
        float rB = r + 0.5 * h * k1r, vrB = vr + 0.5 * h * k1vr;
        float tB = th + 0.5 * h * k1t, vtB = vth + 0.5 * h * k1vt;
        kerr_rhs(rB, tB, E, L, K, ar, ath, dph);
        float k2r = vrB, k2vr = ar, k2t = vtB, k2vt = ath, k2p = dph;
        float rC = r + 0.5 * h * k2r, vrC = vr + 0.5 * h * k2vr;
        float tC = th + 0.5 * h * k2t, vtC = vth + 0.5 * h * k2vt;
        kerr_rhs(rC, tC, E, L, K, ar, ath, dph);
        float k3r = vrC, k3vr = ar, k3t = vtC, k3vt = ath, k3p = dph;
        float rD = r + h * k3r, vrD = vr + h * k3vr;
        float tD = th + h * k3t, vtD = vth + h * k3vt;
        kerr_rhs(rD, tD, E, L, K, ar, ath, dph);
        r   += h * (k1r + 2.0 * k2r + 2.0 * k3r + vrD) / 6.0;
        vr  += h * (k1vr + 2.0 * k2vr + 2.0 * k3vr + ar) / 6.0;
        th  += h * (k1t + 2.0 * k2t + 2.0 * k3t + vtD) / 6.0;
        vth += h * (k1vt + 2.0 * k2vt + 2.0 * k3vt + ath) / 6.0;
        ph  += h * (k1p + 2.0 * k2p + 2.0 * k3p + dph) / 6.0;

        // 近视界仍在内落的光线不可能返回，提前判捕获避免坐标失速
        if (r < r_hor + 0.02 || (r < r_hor + 0.10 && vr < 0.0)
            || isnan(r) || isnan(th)) { captured = true; break; }

        float cth = cos(th), sth = sin(th);
        vec3 cur_w = kerr_world(r, cth, sth, ph);
        path_s += length(cur_w - prev_w);

        // 吸积盘薄板（近裁剪同史瓦西路径）
        if (u_disk_on > 0.5 && path_s > 0.7) {
            const float DKH = 0.22;
            float y0 = prev_w.y, y1 = cur_w.y;
            float t0_, t1_;
            if (abs(y1 - y0) < 1e-6) {
                t0_ = 0.0;
                t1_ = (abs(y0) < DKH) ? 1.0 : 0.0;
            } else {
                float ta = (-DKH - y0) / (y1 - y0);
                float tb = ( DKH - y0) / (y1 - y0);
                t0_ = clamp(min(ta, tb), 0.0, 1.0);
                t1_ = clamp(max(ta, tb), 0.0, 1.0);
            }
            if (t1_ > t0_) {
                float tm = 0.5 * (t0_ + t1_);
                float rh = mix(prev_r, r, tm);
                float phh = mix(prev_ph, ph, tm);
                if (rh > u_disk_inner && rh < u_disk_outer) {
                    float w = (t1_ - t0_) * length(cur_w - prev_w) / (2.0 * DKH);
                    float aa;
                    vec3 cd = kerr_disk_emission(rh, phh, Es, Ls, aa);
                    float aseg = 1.0 - exp(-2.6 * aa * w);
                    col += (1.0 - alpha_acc) * cd * min(w, 3.0);
                    alpha_acc += (1.0 - alpha_acc) * aseg;
                    if (alpha_acc > 0.985) break;
                }
            }
        }
        prev_w = cur_w;
        prev_r = r;
        prev_ph = ph;

        if (r > 120.0 && vr > 0.0) break;    // 已入弱场区，出射方向足够收敛
    }

    if (!captured && alpha_acc <= 0.98) {
        // 出射方向：BL 速度分量 → 世界速度（公共 Σ 因子在归一化中消去）
        float cth = cos(th), sth = sin(th);
        float sca2 = sqrt(r * r + a2);
        float arE, athE, dphE;
        kerr_rhs(r, th, E, L, K, arE, athE, dphE);
        float cp = cos(ph), sp = sin(ph);
        vec3 dPdr = vec3(r / sca2 * sth * cp, cth, -r / sca2 * sth * sp);
        vec3 dPdt = vec3(sca2 * cth * cp, -r * sth, -sca2 * cth * sp);
        vec3 dPdp = vec3(-sca2 * sth * sp, 0.0, -sca2 * sth * cp);
        vec3 vout = normalize(vr * dPdr + vth * dPdt + dphE * dPdp);
        col += (1.0 - alpha_acc) * starfield(vout);
    }
    return col;
}

// ---------------- 主光线积分 ----------------
void main() {
    vec2 uv = v_uv;
    uv.x *= u_resolution.x / u_resolution.y;
    vec3 dir = normalize(u_cam_fwd
                         + u_tan_half_fov * (uv.x * u_cam_right + uv.y * u_cam_up));

    vec3 P = u_cam_pos;
    float r_cam = length(P);

    // 双黑洞模式：MP 度规 3D 笛卡尔积分（内部处理透镜开关）
    if (u_binary > 0.5) {
        fragColor = vec4(binary_render(P, dir), 1.0);
        return;
    }

    // 克尔模式：自旋 > 0 且透镜开启时走 3D 积分路径；
    // 关闭透镜时按平直空间处理（走下方直线路径，自旋无可见效应）
    if (u_spin > 0.001 && u_lensing > 0.5) {
        fragColor = vec4(kerr_render(P, dir), 1.0);
        return;
    }

    // 骑乘模式：把粒子系视线经洛伦兹光行差换到局域静态系，
    // 之后全部沿用静态相机公式，只需额外乘一个多普勒因子。
    float dop_cam = 1.0;               // ω_粒子系 / ω_静态系
    if (u_cam_mode == 2) {
        vec3 vv = u_cam_vel;
        float v2 = min(dot(vv, vv), 0.998);
        float gam = inversesqrt(1.0 - v2);
        vec3 np = -dir;                // 粒子系中的光子传播方向
        float nv = dot(np, vv);
        vec3 ns = (np / gam + vv * (1.0 + nv * gam / (1.0 + gam)))
                  / max(1.0 + nv, 1e-4);
        ns = normalize(ns);            // 静态系中的光子传播方向
        dop_cam = gam * (1.0 - dot(vv, ns));
        dir = -ns;                     // 静态系视线方向
    }

    // 光线平面基：径向 er + 横向 et
    vec3 er = P / r_cam;
    float mu = dot(dir, er);                 // 视线的径向分量
    vec3 dtan = dir - mu * er;
    float dtl = length(dtan);
    vec3 et = dtl > 1e-5 ? dtan / dtl
                         : normalize(cross(er, abs(er.y) < 0.99 ? vec3(0, 1, 0)
                                                                : vec3(1, 0, 0)));

    float bend = u_lensing;    // 0 时 u'' = -u，其解正是直线（透镜关闭）
    float u = 1.0 / r_cam;
    float du;
    float g_cam;               // 相机处频移因子 ω_观测/E_光子
    if (u_cam_mode == 1) {
        // 自由落体相机（E=1）：撞击参数与频移直接由局域标架给出，
        // 光行差自动包含；所有量在视界处正则（v = √(2/r) 可 > 1）。
        // 到达光子传播方向 n̂ = -视线方向 ⇒ n_r = -μ。
        float v = u_cam_v;
        float b = r_cam * dtl / (1.0 + mu * v);
        float W = 1.0 / max(b * b, 1e-8) - u * u + 2.0 * u * u * u;
        // 逆向（过去向）光线沿视线参数的径向趋势由 sign(v + μ) 决定
        du = -sign(v + mu) * sqrt(max(W, 0.0));
        g_cam = 1.0 / (1.0 + mu * v);
    } else {
        // 静态/骑乘相机（骑乘已换到光行差后的静态系视线）。
        // 注意：不能把近径向（b ≈ 0）光线提前判黑——相机贴近盘面时
        // 这些光线在坠入视界之前会先穿过近侧吸积盘，提前返回会在
        // 盘带正中切出黑色缺口。让积分自己处理：du 很大时光线一两步
        // 就触发 u > 0.5 捕获，途中的盘穿越照常累积（近直线段足够准）。
        du = -u * mu / max(dtl, 1e-4);
        g_cam = dop_cam * inversesqrt(max(1.0 - 2.0 / r_cam, 0.001));
    }
    float u0 = u;
    float phi = 0.0;
    // 弱场截止：u < U_FAR（r > 50）后改用解析渐近方向。
    // 阈值必须远大于单步 Δu，否则光线会一步冲过判定线落到 u ≤ 0，
    // 走进数值保护分支、丢掉渐近角修正，按步相位形成量化条带。
    const float U_FAR = 0.02;

    vec3 prev_pos = P;
    vec3 cur_pos = P;
    vec3 col = vec3(0.0);
    float alpha_acc = 0.0;
    float path_s = 0.0;        // 累计路径长度（近裁剪用）
    bool captured = false;
    // 逐像素步进相位抖动：把极端透镜区残余的整步量化台阶打散成噪点
    float jitter = 0.25 + 0.75 * hash12(gl_FragCoord.xy);

    for (int i = 0; i < 600; i++) {
        if (i >= u_max_steps) break;

        // 深远场（仅内射光线会走到）放大步长以免耗尽步数预算；
        // 阈值低于 U_FAR，保证外射光线在小步长下平稳越过截止线
        float h = (u < 0.018) ? DPHI * 4.0 : DPHI;
        if (i == 0) h *= jitter;

        // RK4 积分 y = (u, u')，y' = (u', 3·bend·u² - u)
        float k1u = du,               k1d = 3.0 * bend * u * u - u;
        float au = u + 0.5 * h * k1u, ad = du + 0.5 * h * k1d;
        float k2u = ad,               k2d = 3.0 * bend * au * au - au;
        float bu = u + 0.5 * h * k2u, bd = du + 0.5 * h * k2d;
        float k3u = bd,               k3d = 3.0 * bend * bu * bu - bu;
        float cu = u + h * k3u,       cd = du + h * k3d;
        float k4u = cd,               k4d = 3.0 * bend * cu * cu - cu;
        u  += h * (k1u + 2.0 * k2u + 2.0 * k3u + k4u) / 6.0;
        du += h * (k1d + 2.0 * k2d + 2.0 * k3d + k4d) / 6.0;
        phi += h;

        // 静态/骑乘相机：光线一旦进入 r < 2M 即无法返回。
        // 坠入相机：起点本身可在视界内（u0 > 0.5），逆向光线先向外爬升
        // （du < 0），只有转折回落（du > 0）后越过视界才真正来自黑暗。
        if (u > 0.5 && (u_cam_mode != 1 || du > 0.0)) { captured = true; break; }
        if (u > 8.0) { captured = true; break; }    // 逼近奇点，安全终止
        if (u <= 0.0) break;                        // 数值保护

        cur_pos = (cos(phi) * er + sin(phi) * et) / u;
        path_s += length(cur_pos - prev_pos);

        // 吸积盘：有限厚度薄板（|y| < DISK_H）内按路径长度累积发光。
        // 相比无限薄平面的符号翻转检测，对近切向光线稳定——否则一步内
        // 两次穿越会被漏检，随积分步相位在画面上形成量化条带。
        // 近裁剪 0.7M：骑乘/坠入相机穿过盘面时不被身边的气体糊满视野。
        if (u_disk_on > 0.5 && path_s > 0.7) {
            const float DISK_H = 0.22;
            float y0 = prev_pos.y, y1 = cur_pos.y;
            float t0, t1;
            if (abs(y1 - y0) < 1e-6) {
                t0 = 0.0;
                t1 = (abs(y0) < DISK_H) ? 1.0 : 0.0;
            } else {
                float ta = (-DISK_H - y0) / (y1 - y0);
                float tb = ( DISK_H - y0) / (y1 - y0);
                t0 = clamp(min(ta, tb), 0.0, 1.0);
                t1 = clamp(max(ta, tb), 0.0, 1.0);
            }
            if (t1 > t0) {
                // 段内双点采样 + 指数吸收：切向长程穿盘时若用单点采样
                // 和线性 alpha 截断，可见"表面"会量化到步边界形成台阶块
                vec3 rd = normalize(cur_pos - prev_pos);
                vec3 pa = mix(prev_pos, cur_pos, mix(t0, t1, 0.25));
                vec3 pb = mix(prev_pos, cur_pos, mix(t0, t1, 0.75));
                float w = (t1 - t0) * length(cur_pos - prev_pos)
                          / (2.0 * DISK_H);          // 斜穿柱密度（垂直 ≈ 1）
                vec3 csum = vec3(0.0);
                float asum = 0.0;
                float aa;
                float ra_ = length(pa);
                if (ra_ > u_disk_inner && ra_ < u_disk_outer) {
                    csum += 0.5 * disk_emission(pa, rd, g_cam, aa);
                    asum += 0.5 * aa;
                }
                float rb_ = length(pb);
                if (rb_ > u_disk_inner && rb_ < u_disk_outer) {
                    csum += 0.5 * disk_emission(pb, rd, g_cam, aa);
                    asum += 0.5 * aa;
                }
                if (asum > 0.0) {
                    float aseg = 1.0 - exp(-2.6 * asum * w);
                    col += (1.0 - alpha_acc) * csum * min(w, 3.0);
                    alpha_acc += (1.0 - alpha_acc) * aseg;
                    if (alpha_acc > 0.985) break;
                }
            }
        }
        prev_pos = cur_pos;

        if (du < 0.0 && u < U_FAR) break;          // 已入弱场区，转解析渐近
    }

    if (!captured && alpha_acc <= 0.98) {
        vec3 out_dir;
        if (bend < 0.5 && u_cam_mode == 0) {
            out_dir = dir;   // 透镜关闭：直线传播，出射方向精确等于视线
        } else {
            // 解析渐近方向：远区 u'' ≈ -u（直线），u = C·sin(φ∞ - φ)，
            // 由末端 (u, du) 得 φ∞ = φ + atan(u, -du)。
            // 相比用离散末端状态重建方向，此式对步长量化完全免疫
            //（否则平滑背景上会出现量化条带）。
            float phi_inf = phi + atan(max(u, 0.0), max(-du, 1e-6));
            out_dir = cos(phi_inf) * er + sin(phi_inf) * et;
        }
        vec3 sky = starfield(out_dir);
        if (u_cam_mode != 0) {
            // 运动相机（坠入/骑乘）：星光（来自无穷远，ω_∞ = E）的频移与集束
            float gs = min(g_cam, 4.0);
            sky *= gs * gs * gs;
            sky *= mix(vec3(1.0), vec3(0.62, 0.76, 1.30), clamp(gs - 1.0, 0.0, 0.7));
            sky *= mix(vec3(1.0), vec3(1.35, 0.78, 0.52), clamp(1.0 - gs, 0.0, 0.8));
        }
        col += (1.0 - alpha_acc) * sky;
    }

    // 逼近奇点：潮汐撕裂前的最后时刻，视野归零
    if (u_cam_mode == 1) {
        col *= smoothstep(0.18, 0.45, r_cam);
    }

    // 输出线性 HDR；色调映射与 gamma 在泛光合成（compose.frag）阶段统一处理
    fragColor = vec4(col, 1.0);
}
