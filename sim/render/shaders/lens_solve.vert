#version 330
// ============================================================
// 逐粒子引力透镜求解器（transform feedback，不做光栅化）
//
// 问题：粒子真实位置 X 发出的光被黑洞弯曲后到达相机 P，
// 观察者看到的粒子在哪个方向？
//
// 解法：光路位于 (P, X, 黑洞) 平面内。对相机发射角 θ（相对
// 指向黑洞的轴）做二分：沿 θ 用与 blackhole.frag 完全相同的
// Binet 方程 u'' + u = 3u² 积分到扫过角 ψ（P、X 对黑洞的夹角），
// 使末端半径等于 |X|。θ 越小光线越贴近黑洞、u(ψ) 越大 → 单调，
// 二分必收敛于主像（次级像为 2π−ψ 解，未实现）。
//
// 同时输出频移因子 g：
//   g_grav = √(f_source/f_camera)     —— 精确（静态源）
//   g_dop  = √(1−v²)/(1−v·n̂)          —— 用坐标速度的狭义相对论
//                                        近似（教学可视化足够）
// ============================================================

uniform vec3  u_cam_pos;
uniform float u_lensing;   // 0 → 直接返回直线方向（与场景透镜开关联动）

in vec3 in_pos;   // 粒子真实世界坐标
in vec3 in_vel;   // 粒子坐标速度 dx/dt

out vec4 v_result;   // xyz = 视方向（单位向量），w = 频移因子 g

const int STEPS = 64;
const float PI = 3.14159265358979;

// 从相机沿发射角 theta 积分 Binet 方程到扫过角 psi，返回末端 (u, du/dφ)
vec2 integrate_ray(float u0, float theta, float psi) {
    float u = u0;
    float du = u0 * cos(theta) / sin(theta);
    float h = psi / float(STEPS);
    for (int i = 0; i < STEPS; i++) {
        float k1u = du,                 k1d = 3.0 * u * u - u;
        float au = u + 0.5 * h * k1u,   ad = du + 0.5 * h * k1d;
        float k2u = ad,                 k2d = 3.0 * au * au - au;
        float bu = u + 0.5 * h * k2u,   bd = du + 0.5 * h * k2d;
        float k3u = bd,                 k3d = 3.0 * bu * bu - bu;
        float cu = u + h * k3u,         cd = du + h * k3d;
        float k4u = cd,                 k4d = 3.0 * cu * cu - cu;
        u  += h * (k1u + 2.0 * k2u + 2.0 * k3u + k4u) / 6.0;
        du += h * (k1d + 2.0 * k2d + 2.0 * k3d + k4d) / 6.0;
        if (u > 0.55) return vec2(10.0, du);    // 中途坠入视界 → 半径过小
        if (u < 1e-7) return vec2(1e-7, du);    // 中途跑到无穷远 → 半径过大
    }
    return vec2(u, du);
}

void main() {
    gl_Position = vec4(0.0);
    vec3 P = u_cam_pos;
    float rc = length(P);
    float rs = length(in_pos);
    vec3 Ph = P / rc;
    vec3 Xh = in_pos / rs;
    float cpsi = clamp(dot(Ph, Xh), -1.0, 1.0);
    float psi = acos(cpsi);

    float f_c = 1.0 - 2.0 / rc;
    float f_s = 1.0 - 2.0 / max(rs, 2.02);
    float g_grav = sqrt(max(f_s, 0.0) / f_c);
    float v2 = min(dot(in_vel, in_vel), 0.9);

    vec3 d_straight = normalize(in_pos - P);

    // 透镜关闭，或源几乎在相机—黑洞轴的相机一侧（偏折可忽略）→ 直线
    if (u_lensing < 0.5 || psi < 0.02) {
        vec3 n = -d_straight;   // 源 → 相机
        float g_dop = sqrt(1.0 - v2) / max(1.0 - dot(in_vel, n), 0.05);
        v_result = vec4(d_straight, g_grav * g_dop);
        return;
    }

    // 光路平面内垂直于 Ph、指向源一侧的基向量；
    // 源恰在正后方（爱因斯坦环退化）时任取一个垂直方向
    vec3 w = Xh - cpsi * Ph;
    float wl = length(w);
    if (wl < 1e-5) {
        w = normalize(cross(Ph, abs(Ph.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
    } else {
        w /= wl;
    }

    float u0 = 1.0 / rc;
    float uT = 1.0 / rs;

    // 二分发射角：θ 小 → 贴近黑洞 → u(ψ) 大
    float lo = 0.015, hi = PI - 0.015;
    for (int it = 0; it < 18; it++) {
        float th = 0.5 * (lo + hi);
        float ue = integrate_ray(u0, th, psi).x;
        if (ue > uT) lo = th;
        else         hi = th;
    }
    float theta = 0.5 * (lo + hi);
    vec2 end = integrate_ray(u0, theta, psi);

    // 视方向：从「指向黑洞」的轴向源一侧张开 θ
    vec3 dir = -cos(theta) * Ph + sin(theta) * w;

    // 源处光子传播方向（相机→源为 t̂，源→相机为 -t̂）
    float ue = clamp(end.x, 1e-4, 0.55);
    float re = 1.0 / ue;
    float drdphi = -end.y * re * re;
    vec3 rhat = cos(psi) * Ph + sin(psi) * w;
    vec3 phat = -sin(psi) * Ph + cos(psi) * w;
    vec3 n = -normalize(drdphi * rhat + re * phat);
    float g_dop = sqrt(1.0 - v2) / max(1.0 - dot(in_vel, n), 0.05);

    v_result = vec4(dir, g_grav * g_dop);
}
