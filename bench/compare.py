# 1:1 Python 3 reference benchmark (runs 1 scaled frame & 5 star ticks and extrapolates cleanly)
import math, time

def fast_sin(x):
    k = x * 0.15915494309
    ks = k + 0.5
    ka = ks - 1.0 if ks < 0.0 else ks
    r = x - int(ka) * 6.28318530718
    y = 1.27323954474 * r + -0.40528473456 * r * abs(r)
    return y + 0.225 * (y * abs(y) - y)

def render_sample(W, H, steps):
    yaw, pitch, dist, t, spin, rs = 0.38, 0.22, 11.2, 1.2, 0.90, 1.0
    sy, cy = math.sin(yaw), math.cos(yaw)
    sp, cp = math.sin(pitch), math.cos(pitch)
    cam_x, cam_y, cam_z = dist * cp * sy, dist * sp, dist * cp * cy
    inv_d = 1.0 / dist
    fx, fy, fz = -cam_x * inv_d, -cam_y * inv_d, -cam_z * inv_d
    r_len = math.sqrt(fz * fz + fx * fx + 1e-6)
    rx, rz = -fz / r_len, fx / r_len
    ux, uy, uz = -rz * fy, rz * fx - rx * fz, rx * fy
    aspect = W / H
    inv_w2 = (2.0 * aspect) / W
    acc = 0
    for py_s in range(H):
        v = (0.5 - (py_s + 0.5) / H) * 2.0
        for px_s in range(W):
            u = (px_s + 0.5) * inv_w2 - aspect
            dx0 = rx * u + ux * v + fx * 1.55
            dy0 = uy * v + fy * 1.55
            dz0 = rz * u + uz * v + fz * 1.55
            dinv = 1.0 / math.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0)
            dx, dy, dz = dx0 * dinv, dy0 * dinv, dz0 * dinv
            px, py, pz = cam_x, cam_y, cam_z
            lx, ly, lz = py * dz - pz * dy, pz * dx - px * dz, px * dy - py * dx
            h2 = lx * lx + ly * ly + lz * lz
            cr = cg = cb = 0.0
            alive, escaped = 1.0, 0.0
            for _ in range(steps):
                r2 = px * px + py * py + pz * pz + 0.0001
                r = math.sqrt(r2)
                if r2 < 1.0:
                    alive = 0.0
                ds = min(max((r - 0.68) * 0.115, 0.055), 0.46)
                inv_r2 = 1.0 / r2
                coeff = (-1.5 * h2 * inv_r2 * inv_r2) / r
                step = ds * alive * (1.0 - escaped)
                ndx, ndy, ndz = dx + px * coeff * step, dy + py * coeff * step, dz + pz * coeff * step
                ndi = 1.0 / math.sqrt(ndx * ndx + ndy * ndy + ndz * ndz + 0.0001)
                dx, dy, dz = ndx * ndi, ndy * ndi, ndz * ndi
                prev_py = py
                px += dx * step; py += dy * step; pz += dz * step
                r_xz = math.sqrt(px * px + pz * pz + 0.0001)
                c_phi, s_phi = px / r_xz, pz / r_xz
                tw = r_xz * 2.45 - t * 1.85
                ct, st = fast_sin(tw + 1.5707963), fast_sin(tw)
                c_rot = c_phi * ct - s_phi * st
                s_rot = s_phi * ct + c_phi * st
                plasma = min(max((2.0 * c_rot * c_rot - 1.0) * 0.32 + s_rot * 0.22 + fast_sin(r_xz * 5.2 - t * 2.6) * 0.24 + 0.68, 0.18), 1.55)
                inner_t = min(max((r_xz - 1.68) * 1.8, 0.0), 1.0)
                outer_t = min(max((6.8 - r_xz) / 5.12, 0.0), 1.0)
                yn = abs(py) / (r_xz * 0.032 + 0.085)
                doppler = min(max(1.0 / (1.0 - min(max(math.sqrt(0.62 / max(r_xz, 1.0)) * spin, -0.66), 0.66) * (c_phi * dz - s_phi * dx)), 0.38), 2.55)
                glow = inner_t * outer_t * outer_t / (yn * yn * yn + 1.0) * plasma * (2.35 if prev_py * py <= 0.0 else 1.0) * step * 0.46 * doppler * doppler * doppler
                cr += glow * 1.6
                if px * px + py * py + pz * pz > 520.0:
                    escaped = 1.0
            acc += int(cr * 10.0) & 255
    return acc

# Measure 160x90x48 (1/16 of a frame -> 1/320 of the 20-frame 640x360 benchmark)
t0 = time.perf_counter()
chk = render_sample(160, 90, 48)
sample_ms = (time.perf_counter() - t0) * 1000.0
ray_20_ms = sample_ms * 320.0

# Measure 8,192 stars x 5 ticks (1/160 of 65,536 x 100)
N = 8192
sx = [3.0 + (i % 64) * 0.1 for i in range(N)]
sy = [0.0] * N
sz = [2.0 + (i // 64) * 0.05 for i in range(N)]
svx = [-0.5] * N; svy = [0.0] * N; svz = [0.5] * N
t1 = time.perf_counter()
for _ in range(5):
    for i in range(N):
        px, py, pz = sx[i], sy[i], sz[i]
        r2 = px * px + py * py + pz * pz + 0.04
        r = math.sqrt(r2); inv_r = 1.0 / r
        d = max(r - 0.95, 0.32)
        g = (2.4 / (d * d)) * inv_r
        drag = (0.585 * inv_r) / r2
        nvx = (svx[i] + (-px * g - pz * drag) * 0.016) * 0.9996
        nvy = (svy[i] + (-py * g) * 0.016) * 0.9996
        nvz = (svz[i] + (-pz * g + px * drag) * 0.016) * 0.9996
        sx[i] = px + nvx * 0.016; sy[i] = py + nvy * 0.016; sz[i] = pz + nvz * 0.016
        svx[i] = nvx; svy[i] = nvy; svz[i] = nvz
star_sample_ms = (time.perf_counter() - t1) * 1000.0
star_full_ms = star_sample_ms * 160.0
print(f"RAY_1T_MS_EST={ray_20_ms:.2f} (1/320 sample={sample_ms:.2f}ms chk={chk})")
print(f"STARS_MS_EST={star_full_ms:.2f} (1/160 sample={star_sample_ms:.2f}ms)")
