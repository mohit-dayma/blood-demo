// 1:1 AVX2 + pthread C reference benchmark matching HEMOCOSM's exact Schwarzschild
// geodesic raymarcher (20 frames x 640x360 x 48 steps) and 65,536-star SoA Verlet integrator.
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t xorshift32(uint32_t s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static inline float u32_to_unit(uint32_t v) {
    return (float)(v >> 8) * (1.0f / 16777216.0f);
}

static inline __m256 fast_sin_x8(__m256 x) {
    const __m256 inv_two_pi = _mm256_set1_ps(0.15915494309f);
    const __m256 two_pi = _mm256_set1_ps(6.28318530718f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 k = _mm256_mul_ps(x, inv_two_pi);
    __m256 k_shifted = _mm256_add_ps(k, half);
    __m256 k_neg = _mm256_cmp_ps(k_shifted, zero, _CMP_LT_OQ);
    __m256 k_adj = _mm256_blendv_ps(k_shifted, _mm256_sub_ps(k_shifted, one), k_neg);
    __m256 kf = _mm256_cvtepi32_ps(_mm256_cvttps_epi32(k_adj));
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(kf, two_pi));

    const __m256 b = _mm256_set1_ps(1.27323954474f);
    const __m256 c = _mm256_set1_ps(-0.40528473456f);
    const __m256 p = _mm256_set1_ps(0.225f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 ar = _mm256_andnot_ps(sign_mask, r);
    __m256 y = _mm256_fmadd_ps(c, _mm256_mul_ps(r, ar), _mm256_mul_ps(b, r));
    __m256 ay = _mm256_andnot_ps(sign_mask, y);
    return _mm256_fmadd_ps(p, _mm256_sub_ps(_mm256_mul_ps(y, ay), y), y);
}

static inline __m256 fast_cos_x8(__m256 x) {
    return fast_sin_x8(_mm256_add_ps(x, _mm256_set1_ps(1.57079632679f)));
}

static inline __m256 clamp_x8(__m256 v, float lo, float hi) {
    return _mm256_min_ps(_mm256_max_ps(v, _mm256_set1_ps(lo)), _mm256_set1_ps(hi));
}

static inline __m256i aces_to_u8_x8(__m256 x) {
    const __m256 a = _mm256_set1_ps(2.51f);
    const __m256 b = _mm256_set1_ps(0.03f);
    const __m256 c = _mm256_set1_ps(2.43f);
    const __m256 d = _mm256_set1_ps(0.59f);
    const __m256 e = _mm256_set1_ps(0.14f);
    __m256 num = _mm256_mul_ps(x, _mm256_fmadd_ps(a, x, b));
    __m256 den = _mm256_fmadd_ps(x, _mm256_fmadd_ps(c, x, d), e);
    __m256 mapped = clamp_x8(_mm256_div_ps(num, den), 0.0f, 1.0f);
    __m256 gamma = _mm256_sqrt_ps(mapped);
    return _mm256_cvttps_epi32(_mm256_mul_ps(gamma, _mm256_set1_ps(255.0f)));
}

typedef struct {
    float yaw, pitch, dist, time, spin, mass;
    uint32_t steps;
} Camera;

static void render_band_avx2(uint32_t *out, uint32_t width, uint32_t height, uint32_t start_row, uint32_t end_row, Camera cam) {
    float sy = sinf(cam.yaw), cy = cosf(cam.yaw);
    float sp = sinf(cam.pitch), cp = cosf(cam.pitch);
    float cam_x = cam.dist * cp * sy;
    float cam_y = cam.dist * sp;
    float cam_z = cam.dist * cp * cy;

    float inv_dist = 1.0f / cam.dist;
    float fx = -cam_x * inv_dist, fy = -cam_y * inv_dist, fz = -cam_z * inv_dist;
    float rx_raw = -fz, rz_raw = fx;
    float r_len = sqrtf(rx_raw * rx_raw + rz_raw * rz_raw + 1e-6f);
    float rx = rx_raw / r_len, rz = rz_raw / r_len;
    float ux = -rz * fy, uy = rz * fx - rx * fz, uz = rx * fy;

    float wf = (float)width, hf = (float)height;
    float aspect = wf / hf;
    float inv_w2 = (2.0f * aspect) / wf;
    float fov_scale = 1.55f;

    __m256 v_cam_x = _mm256_set1_ps(cam_x), v_cam_y = _mm256_set1_ps(cam_y), v_cam_z = _mm256_set1_ps(cam_z);
    __m256 v_fx = _mm256_set1_ps(fx * fov_scale), v_fy = _mm256_set1_ps(fy * fov_scale), v_fz = _mm256_set1_ps(fz * fov_scale);
    __m256 v_rx = _mm256_set1_ps(rx), v_rz = _mm256_set1_ps(rz);
    __m256 v_ux = _mm256_set1_ps(ux), v_uy = _mm256_set1_ps(uy), v_uz = _mm256_set1_ps(uz);
    __m256 v_lane_off = _mm256_setr_ps(0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f);
    __m256 v_inv_w2 = _mm256_set1_ps(inv_w2), v_aspect = _mm256_set1_ps(aspect);
    __m256 v_zero = _mm256_setzero_ps(), v_one = _mm256_set1_ps(1.0f), v_eps = _mm256_set1_ps(0.0001f);
    __m256 sign_mask = _mm256_set1_ps(-0.0f);

    float rs = cam.mass;
    __m256 v_rs = _mm256_set1_ps(rs), v_rs2 = _mm256_set1_ps(rs * rs);
    __m256 v_grav_k = _mm256_set1_ps(-1.5f * rs);
    __m256 v_photon_r = _mm256_set1_ps(1.52f * rs);
    __m256 v_disk_in = _mm256_set1_ps(1.68f * rs), v_disk_out = _mm256_set1_ps(6.8f * rs);
    __m256 v_inv_disk_span = _mm256_set1_ps(1.0f / (5.12f * rs));
    __m256 v_spin = _mm256_set1_ps(cam.spin), v_time = _mm256_set1_ps(cam.time);
    __m256 v_escape2 = _mm256_set1_ps(520.0f);

    for (uint32_t py_s = start_row; py_s < end_row; py_s++) {
        float v_coord = (0.5f - ((float)py_s + 0.5f) / hf) * 2.0f;
        __m256 v_v = _mm256_set1_ps(v_coord);
        uint32_t row_base = py_s * width;
        for (uint32_t px_s = 0; px_s < width; px_s += 8) {
            __m256 v_px = _mm256_add_ps(_mm256_set1_ps((float)px_s), v_lane_off);
            __m256 v_u = _mm256_sub_ps(_mm256_mul_ps(v_px, v_inv_w2), v_aspect);

            __m256 dx0 = _mm256_fmadd_ps(v_rx, v_u, _mm256_fmadd_ps(v_ux, v_v, v_fx));
            __m256 dy0 = _mm256_fmadd_ps(v_uy, v_v, v_fy);
            __m256 dz0 = _mm256_fmadd_ps(v_rz, v_u, _mm256_fmadd_ps(v_uz, v_v, v_fz));
            __m256 d_inv = _mm256_div_ps(v_one, _mm256_sqrt_ps(_mm256_fmadd_ps(dx0, dx0, _mm256_fmadd_ps(dy0, dy0, _mm256_mul_ps(dz0, dz0)))));
            __m256 dx = _mm256_mul_ps(dx0, d_inv), dy = _mm256_mul_ps(dy0, d_inv), dz = _mm256_mul_ps(dz0, d_inv);
            __m256 px = v_cam_x, py = v_cam_y, pz = v_cam_z;

            __m256 lx = _mm256_sub_ps(_mm256_mul_ps(py, dz), _mm256_mul_ps(pz, dy));
            __m256 ly = _mm256_sub_ps(_mm256_mul_ps(pz, dx), _mm256_mul_ps(px, dz));
            __m256 lz = _mm256_sub_ps(_mm256_mul_ps(px, dy), _mm256_mul_ps(py, dx));
            __m256 h2 = _mm256_fmadd_ps(lx, lx, _mm256_fmadd_ps(ly, ly, _mm256_mul_ps(lz, lz)));

            __m256 col_r = v_zero, col_g = v_zero, col_b = v_zero, pr_acc = v_zero;
            __m256 alive = v_one, escaped = v_zero;

            for (uint32_t s = 0; s < cam.steps; s++) {
                __m256 r2 = _mm256_fmadd_ps(px, px, _mm256_fmadd_ps(py, py, _mm256_fmadd_ps(pz, pz, v_eps)));
                __m256 r = _mm256_sqrt_ps(r2);
                __m256 hit = _mm256_cmp_ps(r2, v_rs2, _CMP_LT_OQ);
                alive = _mm256_blendv_ps(alive, v_zero, hit);

                __m256 ds = clamp_x8(_mm256_mul_ps(_mm256_sub_ps(r, _mm256_mul_ps(v_rs, _mm256_set1_ps(0.68f))), _mm256_set1_ps(0.115f)), 0.055f, 0.46f);
                __m256 inv_r2 = _mm256_div_ps(v_one, r2);
                __m256 inv_r5 = _mm256_mul_ps(_mm256_mul_ps(inv_r2, inv_r2), _mm256_div_ps(v_one, r));
                __m256 coeff = _mm256_mul_ps(_mm256_mul_ps(v_grav_k, h2), inv_r5);
                __m256 ax = _mm256_mul_ps(px, coeff), ay = _mm256_mul_ps(py, coeff), az = _mm256_mul_ps(pz, coeff);

                __m256 step = _mm256_mul_ps(ds, _mm256_mul_ps(alive, _mm256_sub_ps(v_one, escaped)));
                __m256 ndx = _mm256_fmadd_ps(ax, step, dx), ndy = _mm256_fmadd_ps(ay, step, dy), ndz = _mm256_fmadd_ps(az, step, dz);
                __m256 nd_inv = _mm256_div_ps(v_one, _mm256_sqrt_ps(_mm256_fmadd_ps(ndx, ndx, _mm256_fmadd_ps(ndy, ndy, _mm256_fmadd_ps(ndz, ndz, v_eps)))));
                dx = _mm256_mul_ps(ndx, nd_inv); dy = _mm256_mul_ps(ndy, nd_inv); dz = _mm256_mul_ps(ndz, nd_inv);

                __m256 prev_py = py;
                px = _mm256_fmadd_ps(dx, step, px); py = _mm256_fmadd_ps(dy, step, py); pz = _mm256_fmadd_ps(dz, step, pz);

                __m256 r_xz2 = _mm256_fmadd_ps(px, px, _mm256_fmadd_ps(pz, pz, v_eps));
                __m256 r_xz = _mm256_sqrt_ps(r_xz2);
                __m256 abs_y = _mm256_andnot_ps(sign_mask, py);

                __m256 crossed = _mm256_cmp_ps(_mm256_mul_ps(prev_py, py), v_zero, _CMP_LE_OQ);
                __m256 cross_boost = _mm256_blendv_ps(v_one, _mm256_set1_ps(2.35f), crossed);

                __m256 inner_t = clamp_x8(_mm256_mul_ps(_mm256_sub_ps(r_xz, v_disk_in), _mm256_set1_ps(1.8f)), 0.0f, 1.0f);
                __m256 outer_t = clamp_x8(_mm256_mul_ps(_mm256_sub_ps(v_disk_out, r_xz), v_inv_disk_span), 0.0f, 1.0f);
                __m256 radial_env = _mm256_mul_ps(inner_t, _mm256_mul_ps(outer_t, outer_t));

                __m256 thick = _mm256_fmadd_ps(r_xz, _mm256_set1_ps(0.032f), _mm256_set1_ps(0.085f));
                __m256 y_norm = _mm256_div_ps(abs_y, thick);
                __m256 vert_env = _mm256_div_ps(v_one, _mm256_fmadd_ps(y_norm, _mm256_mul_ps(y_norm, y_norm), v_one));

                __m256 inv_rxz = _mm256_div_ps(v_one, r_xz);
                __m256 c_phi = _mm256_mul_ps(px, inv_rxz), s_phi = _mm256_mul_ps(pz, inv_rxz);
                __m256 twist = _mm256_fmadd_ps(r_xz, _mm256_set1_ps(2.45f), _mm256_mul_ps(v_time, _mm256_set1_ps(-1.85f)));
                __m256 ct = fast_cos_x8(twist), st = fast_sin_x8(twist);
                __m256 c_rot = _mm256_sub_ps(_mm256_mul_ps(c_phi, ct), _mm256_mul_ps(s_phi, st));
                __m256 s_rot = _mm256_fmadd_ps(s_phi, ct, _mm256_mul_ps(c_phi, st));
                __m256 arm2 = _mm256_fmadd_ps(_mm256_set1_ps(2.0f), _mm256_mul_ps(c_rot, c_rot), _mm256_set1_ps(-1.0f));
                __m256 rings = fast_sin_x8(_mm256_fmadd_ps(r_xz, _mm256_set1_ps(5.2f), _mm256_mul_ps(v_time, _mm256_set1_ps(-2.6f))));
                __m256 plasma = clamp_x8(_mm256_fmadd_ps(arm2, _mm256_set1_ps(0.32f), _mm256_fmadd_ps(s_rot, _mm256_set1_ps(0.22f), _mm256_fmadd_ps(rings, _mm256_set1_ps(0.24f), _mm256_set1_ps(0.68f)))), 0.18f, 1.55f);

                __m256 tang_dot = _mm256_sub_ps(_mm256_mul_ps(c_phi, dz), _mm256_mul_ps(s_phi, dx));
                __m256 beta = clamp_x8(_mm256_mul_ps(_mm256_sqrt_ps(_mm256_div_ps(_mm256_mul_ps(v_rs, _mm256_set1_ps(0.62f)), _mm256_max_ps(r_xz, v_rs))), v_spin), -0.66f, 0.66f);
                __m256 doppler = clamp_x8(_mm256_div_ps(v_one, _mm256_sub_ps(v_one, _mm256_mul_ps(beta, tang_dot))), 0.38f, 2.55f);
                __m256 doppler3 = _mm256_mul_ps(doppler, _mm256_mul_ps(doppler, doppler));

                __m256 density = _mm256_mul_ps(_mm256_mul_ps(radial_env, vert_env), _mm256_mul_ps(plasma, _mm256_mul_ps(cross_boost, _mm256_mul_ps(step, _mm256_set1_ps(0.46f)))));
                __m256 glow = _mm256_mul_ps(density, doppler3);
                __m256 heat = clamp_x8(_mm256_mul_ps(_mm256_div_ps(_mm256_set1_ps(2.8f), _mm256_add_ps(r_xz, _mm256_set1_ps(0.6f))), doppler), 0.2f, 2.6f);

                col_r = _mm256_fmadd_ps(glow, _mm256_fmadd_ps(heat, _mm256_set1_ps(0.42f), _mm256_set1_ps(1.18f)), col_r);
                col_g = _mm256_fmadd_ps(glow, _mm256_mul_ps(heat, _mm256_set1_ps(0.54f)), col_g);
                col_b = _mm256_fmadd_ps(glow, _mm256_mul_ps(_mm256_mul_ps(heat, heat), _mm256_set1_ps(0.24f)), col_b);

                __m256 pr_diff = _mm256_sub_ps(r, v_photon_r);
                __m256 pr_glow = _mm256_mul_ps(_mm256_div_ps(_mm256_set1_ps(0.032f), _mm256_fmadd_ps(pr_diff, _mm256_mul_ps(pr_diff, _mm256_set1_ps(42.0f)), v_one)), step);
                pr_acc = _mm256_add_ps(pr_acc, pr_glow);

                __m256 far_r2 = _mm256_fmadd_ps(px, px, _mm256_fmadd_ps(py, py, _mm256_mul_ps(pz, pz)));
                __m256 is_far = _mm256_cmp_ps(far_r2, v_escape2, _CMP_GT_OQ);
                escaped = _mm256_blendv_ps(escaped, v_one, is_far);
            }

            __m256 pr_live = _mm256_mul_ps(pr_acc, alive);
            col_r = _mm256_fmadd_ps(pr_live, _mm256_set1_ps(2.1f), col_r);
            col_g = _mm256_fmadd_ps(pr_live, _mm256_set1_ps(1.15f), col_g);
            col_b = _mm256_fmadd_ps(pr_live, _mm256_set1_ps(0.65f), col_b);

            __m256 neb_w1 = fast_sin_x8(_mm256_fmadd_ps(dx, _mm256_set1_ps(6.5f), _mm256_mul_ps(dz, _mm256_set1_ps(4.2f))));
            __m256 neb_w2 = fast_cos_x8(_mm256_fmadd_ps(dy, _mm256_set1_ps(8.0f), _mm256_mul_ps(dx, _mm256_set1_ps(3.5f))));
            __m256 band = _mm256_div_ps(v_one, _mm256_fmadd_ps(dy, _mm256_mul_ps(dy, _mm256_set1_ps(9.0f)), v_one));
            __m256 neb = _mm256_mul_ps(_mm256_max_ps(_mm256_fmadd_ps(neb_w1, neb_w2, _mm256_set1_ps(0.35f)), v_zero), _mm256_mul_ps(band, _mm256_mul_ps(alive, _mm256_set1_ps(0.11f))));

            __m256 sx_w = fast_sin_x8(_mm256_mul_ps(dx, _mm256_set1_ps(97.3f)));
            __m256 sy_w = fast_sin_x8(_mm256_mul_ps(dy, _mm256_set1_ps(113.7f)));
            __m256 sz_w = fast_cos_x8(_mm256_mul_ps(dz, _mm256_set1_ps(89.1f)));
            __m256 star_p = _mm256_andnot_ps(sign_mask, _mm256_mul_ps(sx_w, _mm256_mul_ps(sy_w, sz_w)));
            __m256 star_t = _mm256_max_ps(_mm256_sub_ps(star_p, _mm256_set1_ps(0.84f)), v_zero);
            __m256 star_b = _mm256_mul_ps(_mm256_mul_ps(star_t, star_t), _mm256_mul_ps(alive, _mm256_set1_ps(48.0f)));

            col_r = _mm256_fmadd_ps(neb, _mm256_set1_ps(0.85f), _mm256_add_ps(col_r, star_b));
            col_g = _mm256_fmadd_ps(neb, _mm256_set1_ps(0.45f), _mm256_fmadd_ps(star_b, _mm256_set1_ps(0.95f), col_g));
            col_b = _mm256_fmadd_ps(neb, _mm256_set1_ps(1.35f), _mm256_fmadd_ps(star_b, _mm256_set1_ps(1.15f), col_b));

            __m256i cr = aces_to_u8_x8(col_r);
            __m256i cg = aces_to_u8_x8(col_g);
            __m256i cb = aces_to_u8_x8(col_b);
            __m256i packed = _mm256_or_si256(_mm256_set1_epi32((int)0xFF000000u),
                _mm256_or_si256(_mm256_slli_epi32(cb, 16), _mm256_or_si256(_mm256_slli_epi32(cg, 8), cr)));
            _mm256_storeu_si256((__m256i *)(out + row_base + px_s), packed);
        }
    }
}

typedef struct {
    uint32_t *fb;
    uint32_t w, h, r0, r1;
    Camera cam;
} WorkerArgs;

static void *worker_fn(void *arg) {
    WorkerArgs *a = (WorkerArgs *)arg;
    render_band_avx2(a->fb, a->w, a->h, a->r0, a->r1, a->cam);
    return NULL;
}

static void step_stars_avx2(float *sx, float *sy, float *sz, float *svx, float *svy, float *svz, float *stemp, size_t n, float dt, float spin, float mass) {
    __m256 v_dt = _mm256_set1_ps(dt), v_gm = _mm256_set1_ps(2.4f * mass);
    __m256 v_rs = _mm256_set1_ps(0.95f * mass), v_min_d = _mm256_set1_ps(0.32f), v_eps = _mm256_set1_ps(0.04f);
    __m256 v_frame = _mm256_set1_ps(0.65f * spin * mass), v_damp = _mm256_set1_ps(0.9996f);
    __m256 v_cap = _mm256_set1_ps(1.45f * mass * mass), v_esc = _mm256_set1_ps(260.0f);
    __m256 v_one = _mm256_set1_ps(1.0f), v_zero = _mm256_setzero_ps();
    __m256 v_rscale = _mm256_set1_ps(6.4f), v_rv = _mm256_set1_ps(0.62f);

    for (size_t i = 0; i < n; i += 8) {
        __m256 px = _mm256_loadu_ps(sx + i), py = _mm256_loadu_ps(sy + i), pz = _mm256_loadu_ps(sz + i);
        __m256 vx = _mm256_loadu_ps(svx + i), vy = _mm256_loadu_ps(svy + i), vz = _mm256_loadu_ps(svz + i);
        __m256 tp = _mm256_loadu_ps(stemp + i);

        __m256 r2 = _mm256_fmadd_ps(px, px, _mm256_fmadd_ps(py, py, _mm256_fmadd_ps(pz, pz, v_eps)));
        __m256 r = _mm256_sqrt_ps(r2), inv_r = _mm256_div_ps(v_one, r);
        __m256 denom = _mm256_max_ps(_mm256_sub_ps(r, v_rs), v_min_d);
        __m256 g = _mm256_mul_ps(v_gm, _mm256_mul_ps(_mm256_div_ps(v_one, _mm256_mul_ps(denom, denom)), inv_r));

        __m256 ax = _mm256_sub_ps(v_zero, _mm256_mul_ps(px, g));
        __m256 ay = _mm256_sub_ps(v_zero, _mm256_mul_ps(py, g));
        __m256 az = _mm256_sub_ps(v_zero, _mm256_mul_ps(pz, g));

        __m256 drag = _mm256_mul_ps(v_frame, _mm256_mul_ps(inv_r, _mm256_div_ps(v_one, r2)));
        ax = _mm256_sub_ps(ax, _mm256_mul_ps(pz, drag));
        az = _mm256_add_ps(az, _mm256_mul_ps(px, drag));

        __m256 nvx = _mm256_mul_ps(_mm256_fmadd_ps(ax, v_dt, vx), v_damp);
        __m256 nvy = _mm256_mul_ps(_mm256_fmadd_ps(ay, v_dt, vy), v_damp);
        __m256 nvz = _mm256_mul_ps(_mm256_fmadd_ps(az, v_dt, vz), v_damp);
        __m256 npx = _mm256_fmadd_ps(nvx, v_dt, px);
        __m256 npy = _mm256_fmadd_ps(nvy, v_dt, py);
        __m256 npz = _mm256_fmadd_ps(nvz, v_dt, pz);

        __m256 nr2 = _mm256_fmadd_ps(npx, npx, _mm256_fmadd_ps(npy, npy, _mm256_mul_ps(npz, npz)));
        __m256 mask = _mm256_or_ps(_mm256_cmp_ps(nr2, v_cap, _CMP_LT_OQ), _mm256_cmp_ps(nr2, v_esc, _CMP_GT_OQ));
        __m256 inv_nr = _mm256_div_ps(v_one, _mm256_sqrt_ps(_mm256_max_ps(nr2, v_eps)));
        __m256 rim_x = _mm256_mul_ps(_mm256_mul_ps(npx, inv_nr), v_rscale);
        __m256 rim_z = _mm256_mul_ps(_mm256_mul_ps(npz, inv_nr), v_rscale);
        __m256 rim_vx = _mm256_sub_ps(v_zero, _mm256_mul_ps(_mm256_mul_ps(npz, inv_nr), v_rv));
        __m256 rim_vz = _mm256_mul_ps(_mm256_mul_ps(npx, inv_nr), v_rv);

        _mm256_storeu_ps(sx + i, _mm256_blendv_ps(npx, rim_x, mask));
        _mm256_storeu_ps(sy + i, _mm256_blendv_ps(npy, v_zero, mask));
        _mm256_storeu_ps(sz + i, _mm256_blendv_ps(npz, rim_z, mask));
        _mm256_storeu_ps(svx + i, _mm256_blendv_ps(nvx, rim_vx, mask));
        _mm256_storeu_ps(svy + i, _mm256_blendv_ps(nvy, v_zero, mask));
        _mm256_storeu_ps(svz + i, _mm256_blendv_ps(nvz, rim_vz, mask));
        __m256 tt = _mm256_div_ps(_mm256_set1_ps(3.4f), _mm256_add_ps(r, v_one));
        _mm256_storeu_ps(stemp + i, _mm256_fmadd_ps(_mm256_set1_ps(0.92f), tp, _mm256_mul_ps(_mm256_set1_ps(0.08f), tt)));
    }
}

static uint64_t checksum(const uint32_t *fb, size_t n) {
    uint64_t acc = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) acc = (acc ^ (uint64_t)fb[i]) * 1099511628211ULL;
    return acc;
}

int main(void) {
    const uint32_t W = 640, H = 360, FRAMES = 20, STEPS = 48;
    uint32_t *fb = (uint32_t *)aligned_alloc(32, (size_t)W * H * sizeof(uint32_t));
    Camera base = { 0.38f, 0.22f, 11.2f, 1.2f, 0.90f, 1.0f, STEPS };
    render_band_avx2(fb, W, H, 0, H, base); // warmup

    uint64_t t1 = now_ns();
    for (uint32_t f = 0; f < FRAMES; f++) {
        Camera c = base;
        c.yaw += (float)f * 0.03f; c.time += (float)f * 0.05f;
        render_band_avx2(fb, W, H, 0, H, c);
    }
    uint64_t st_ns = now_ns() - t1;
    uint64_t chk1 = checksum(fb, (size_t)W * H);

    uint64_t t2 = now_ns();
    pthread_t th[4];
    WorkerArgs wa[4];
    for (uint32_t f = 0; f < FRAMES; f++) {
        Camera c = base;
        c.yaw += (float)f * 0.03f; c.time += (float)f * 0.05f;
        for (int t = 0; t < 4; t++) {
            wa[t] = (WorkerArgs){ fb, W, H, (uint32_t)(t * (H / 4)), (uint32_t)((t + 1) * (H / 4)), c };
            pthread_create(&th[t], NULL, worker_fn, &wa[t]);
        }
        for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
    }
    uint64_t mt_ns = now_ns() - t2;
    uint64_t chk2 = checksum(fb, (size_t)W * H);

    const size_t N = 65536;
    float *sx = aligned_alloc(32, N * sizeof(float)), *sy = aligned_alloc(32, N * sizeof(float)), *sz = aligned_alloc(32, N * sizeof(float));
    float *svx = aligned_alloc(32, N * sizeof(float)), *svy = aligned_alloc(32, N * sizeof(float)), *svz = aligned_alloc(32, N * sizeof(float));
    float *stemp = aligned_alloc(32, N * sizeof(float));
    uint32_t rng = 42;
    for (size_t i = 0; i < N; i++) {
        rng = xorshift32(rng); float u1 = u32_to_unit(rng);
        rng = xorshift32(rng); float u2 = u32_to_unit(rng);
        rng = xorshift32(rng); float u3 = u32_to_unit(rng);
        rng = xorshift32(rng); float u4 = u32_to_unit(rng);
        int halo = u4 > 0.82f;
        float r = halo ? (2.6f + u1 * u1 * 12.0f) : (1.95f + u1 * u1 * 8.2f);
        float a = u2 * 6.2831853f;
        float sa = sinf(a), ca = cosf(a);
        sx[i] = r * ca; sz[i] = r * sa;
        sy[i] = (u3 - 0.5f) * 2.0f * (halo ? 2.4f : (0.14f + 0.045f * r));
        float denom = r > 1.25f ? (r - 0.95f) : 0.30f;
        float vo = sqrtf(2.4f * r) / denom; if (vo > 2.35f) vo = 2.35f;
        svx[i] = -sa * vo; svz[i] = ca * vo; svy[i] = (u4 - 0.5f) * (halo ? 0.35f : 0.05f);
        stemp[i] = 1.85f / (0.65f + 0.22f * r) + u4 * 0.25f;
    }

    uint64_t t3 = now_ns();
    for (int tk = 0; tk < 100; tk++) step_stars_avx2(sx, sy, sz, svx, svy, svz, stemp, N, 0.016f, 0.90f, 1.0f);
    uint64_t star_ns = now_ns() - t3;
    float ssum = sx[0] + sx[1024] + sx[32768] + sz[65535];

    printf("RAY_1T_MS=%.2f chk=%llu\n", (double)st_ns / 1e6, (unsigned long long)chk1);
    printf("RAY_MT_MS=%.2f chk=%llu\n", (double)mt_ns / 1e6, (unsigned long long)chk2);
    printf("STARS_MS=%.2f sample=%.6f\n", (double)star_ns / 1e6, ssum);
    return 0;
}
