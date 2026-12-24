// 1:1 safe Rust (zero unsafe!) reference benchmark matching HEMOCOSM's exact
// Schwarzschild geodesic raymarcher and 65,536-star SoA Verlet integrator.
use std::time::Instant;

#[inline(always)]
fn xorshift32(mut s: u32) -> u32 {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    s
}

#[inline(always)]
fn fast_sin(x: f32) -> f32 {
    let k = x * 0.15915494309f32;
    let ks = k + 0.5f32;
    let ka = if ks < 0.0f32 { ks - 1.0f32 } else { ks };
    let r = x - (ka as i32 as f32) * 6.28318530718f32;
    let y = 1.27323954474f32 * r + (-0.40528473456f32) * r * r.abs();
    y + 0.225f32 * (y * y.abs() - y)
}

#[inline(always)]
fn fast_cos(x: f32) -> f32 {
    fast_sin(x + 1.57079632679f32)
}

#[inline(always)]
fn aces_u8(x: f32) -> u32 {
    let num = x * (2.51f32 * x + 0.03f32);
    let den = x * (2.43f32 * x + 0.59f32) + 0.14f32;
    let m = (num / den).clamp(0.0f32, 1.0f32);
    (m.sqrt() * 255.0f32) as u32
}

#[derive(Copy, Clone)]
struct Camera {
    yaw: f32, pitch: f32, dist: f32, time: f32, spin: f32, mass: f32, steps: usize,
}

fn render_band(out: &mut [u32], width: usize, height: usize, start_row: usize, cam: Camera) {
    let (sy, cy) = cam.yaw.sin_cos();
    let (sp, cp) = cam.pitch.sin_cos();
    let cam_x = cam.dist * cp * sy;
    let cam_y = cam.dist * sp;
    let cam_z = cam.dist * cp * cy;
    let inv_d = 1.0f32 / cam.dist;
    let (fx, fy, fz) = (-cam_x * inv_d, -cam_y * inv_d, -cam_z * inv_d);
    let r_len = (fz * fz + fx * fx + 1e-6f32).sqrt();
    let (rx, rz) = (-fz / r_len, fx / r_len);
    let (ux, uy, uz) = (-rz * fy, rz * fx - rx * fz, rx * fy);

    let wf = width as f32;
    let hf = height as f32;
    let aspect = wf / hf;
    let inv_w2 = (2.0f32 * aspect) / wf;
    let fov = 1.55f32;
    let rs = cam.mass;
    let rs2 = rs * rs;
    let grav_k = -1.5f32 * rs;
    let photon_r = 1.52f32 * rs;
    let disk_in = 1.68f32 * rs;
    let disk_out = 6.8f32 * rs;
    let inv_span = 1.0f32 / (5.12f32 * rs);

    let band_rows = out.len() / width;
    for r_idx in 0..band_rows {
        let py_s = start_row + r_idx;
        let v = (0.5f32 - (py_s as f32 + 0.5f32) / hf) * 2.0f32;
        let row = &mut out[r_idx * width..(r_idx + 1) * width];
        for px_s in 0..width {
            let u = (px_s as f32 + 0.5f32) * inv_w2 - aspect;
            let dx0 = rx * u + ux * v + fx * fov;
            let dy0 = uy * v + fy * fov;
            let dz0 = rz * u + uz * v + fz * fov;
            let dinv = 1.0f32 / (dx0 * dx0 + dy0 * dy0 + dz0 * dz0).sqrt();
            let (mut dx, mut dy, mut dz) = (dx0 * dinv, dy0 * dinv, dz0 * dinv);
            let (mut px, mut py, mut pz) = (cam_x, cam_y, cam_z);

            let lx = py * dz - pz * dy;
            let ly = pz * dx - px * dz;
            let lz = px * dy - py * dx;
            let h2 = lx * lx + ly * ly + lz * lz;

            let (mut cr, mut cg, mut cb, mut pr_acc) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut alive, mut escaped) = (1.0f32, 0.0f32);

            for _ in 0..cam.steps {
                let r2 = px * px + py * py + pz * pz + 0.0001f32;
                let r = r2.sqrt();
                if r2 < rs2 { alive = 0.0f32; }
                let ds = ((r - 0.68f32 * rs) * 0.115f32).clamp(0.055f32, 0.46f32);
                let inv_r2 = 1.0f32 / r2;
                let coeff = grav_k * h2 * inv_r2 * inv_r2 / r;
                let step = ds * alive * (1.0f32 - escaped);

                let ndx = dx + px * coeff * step;
                let ndy = dy + py * coeff * step;
                let ndz = dz + pz * coeff * step;
                let nd_inv = 1.0f32 / (ndx * ndx + ndy * ndy + ndz * ndz + 0.0001f32).sqrt();
                dx = ndx * nd_inv; dy = ndy * nd_inv; dz = ndz * nd_inv;

                let prev_py = py;
                px += dx * step; py += dy * step; pz += dz * step;

                let r_xz = (px * px + pz * pz + 0.0001f32).sqrt();
                let abs_y = py.abs();
                let cross_boost = if prev_py * py <= 0.0f32 { 2.35f32 } else { 1.0f32 };

                let inner_t = ((r_xz - disk_in) * 1.8f32).clamp(0.0f32, 1.0f32);
                let outer_t = ((disk_out - r_xz) * inv_span).clamp(0.0f32, 1.0f32);
                let radial_env = inner_t * outer_t * outer_t;
                let thick = r_xz * 0.032f32 + 0.085f32;
                let yn = abs_y / thick;
                let vert_env = 1.0f32 / (yn * yn * yn + 1.0f32);

                let inv_rxz = 1.0f32 / r_xz;
                let (c_phi, s_phi) = (px * inv_rxz, pz * inv_rxz);
                let twist = r_xz * 2.45f32 - cam.time * 1.85f32;
                let (ct, st) = (fast_cos(twist), fast_sin(twist));
                let c_rot = c_phi * ct - s_phi * st;
                let s_rot = s_phi * ct + c_phi * st;
                let arm2 = 2.0f32 * c_rot * c_rot - 1.0f32;
                let rings = fast_sin(r_xz * 5.2f32 - cam.time * 2.6f32);
                let plasma = (arm2 * 0.32f32 + s_rot * 0.22f32 + rings * 0.24f32 + 0.68f32).clamp(0.18f32, 1.55f32);

                let tang_dot = c_phi * dz - s_phi * dx;
                let beta = ((0.62f32 * rs / r_xz.max(rs)).sqrt() * cam.spin).clamp(-0.66f32, 0.66f32);
                let doppler = (1.0f32 / (1.0f32 - beta * tang_dot)).clamp(0.38f32, 2.55f32);
                let glow = radial_env * vert_env * plasma * cross_boost * step * 0.46f32 * doppler * doppler * doppler;
                let heat = ((2.8f32 / (r_xz + 0.6f32)) * doppler).clamp(0.2f32, 2.6f32);

                cr += glow * (heat * 0.42f32 + 1.18f32);
                cg += glow * (heat * 0.54f32);
                cb += glow * (heat * heat * 0.24f32);

                let pr_d = r - photon_r;
                pr_acc += (0.032f32 / (pr_d * pr_d * 42.0f32 + 1.0f32)) * step;
                if px * px + py * py + pz * pz > 520.0f32 { escaped = 1.0f32; }
            }

            let pr_l = pr_acc * alive;
            cr += pr_l * 2.1f32; cg += pr_l * 1.15f32; cb += pr_l * 0.65f32;

            let nw1 = fast_sin(dx * 6.5f32 + dz * 4.2f32);
            let nw2 = fast_cos(dy * 8.0f32 + dx * 3.5f32);
            let band = 1.0f32 / (dy * dy * 9.0f32 + 1.0f32);
            let neb = (nw1 * nw2 + 0.35f32).max(0.0f32) * band * alive * 0.11f32;
            let sp_v = (fast_sin(dx * 97.3f32) * fast_sin(dy * 113.7f32) * fast_cos(dz * 89.1f32)).abs();
            let st_v = (sp_v - 0.84f32).max(0.0f32);
            let sb = st_v * st_v * alive * 48.0f32;

            cr += neb * 0.85f32 + sb;
            cg += neb * 0.45f32 + sb * 0.95f32;
            cb += neb * 1.35f32 + sb * 1.15f32;

            row[px_s] = 0xFF000000u32 | (aces_u8(cb) << 16) | (aces_u8(cg) << 8) | aces_u8(cr);
        }
    }
}

fn step_stars(sx: &mut [f32], sy: &mut [f32], sz: &mut [f32], svx: &mut [f32], svy: &mut [f32], svz: &mut [f32], stemp: &mut [f32], dt: f32, spin: f32, mass: f32) {
    let gm = 2.4f32 * mass;
    let rs = 0.95f32 * mass;
    let frame = 0.65f32 * spin * mass;
    let cap = 1.45f32 * mass * mass;
    for i in 0..sx.len() {
        let (px, py, pz) = (sx[i], sy[i], sz[i]);
        let r2 = px * px + py * py + pz * pz + 0.04f32;
        let r = r2.sqrt();
        let inv_r = 1.0f32 / r;
        let d = (r - rs).max(0.32f32);
        let g = gm / (d * d) * inv_r;
        let drag = frame * inv_r / r2;
        let ax = -px * g - pz * drag;
        let ay = -py * g;
        let az = -pz * g + px * drag;
        let nvx = (svx[i] + ax * dt) * 0.9996f32;
        let nvy = (svy[i] + ay * dt) * 0.9996f32;
        let nvz = (svz[i] + az * dt) * 0.9996f32;
        let npx = px + nvx * dt;
        let npy = py + nvy * dt;
        let npz = pz + nvz * dt;
        let nr2 = npx * npx + npy * npy + npz * npz;
        if nr2 < cap || nr2 > 260.0f32 {
            let inv_nr = 1.0f32 / nr2.max(0.04f32).sqrt();
            sx[i] = npx * inv_nr * 6.4f32; sy[i] = 0.0f32; sz[i] = npz * inv_nr * 6.4f32;
            svx[i] = -npz * inv_nr * 0.62f32; svy[i] = 0.0f32; svz[i] = npx * inv_nr * 0.62f32;
        } else {
            sx[i] = npx; sy[i] = npy; sz[i] = npz;
            svx[i] = nvx; svy[i] = nvy; svz[i] = nvz;
        }
        stemp[i] = stemp[i] * 0.92f32 + 0.08f32 * (3.4f32 / (r + 1.0f32));
    }
}

fn checksum(fb: &[u32]) -> u64 {
    let mut acc: u64 = 14695981039346656037;
    for &p in fb { acc = (acc ^ p as u64).wrapping_mul(1099511628211); }
    acc
}

fn main() {
    const W: usize = 640;
    const H: usize = 360;
    const FRAMES: usize = 20;
    const STEPS: usize = 48;
    let mut fb = vec![0u32; W * H];
    let base = Camera { yaw: 0.38, pitch: 0.22, dist: 11.2, time: 1.2, spin: 0.90, mass: 1.0, steps: STEPS };
    render_band(&mut fb, W, H, 0, base);

    let t1 = Instant::now();
    for f in 0..FRAMES {
        let c = Camera { yaw: base.yaw + f as f32 * 0.03, time: base.time + f as f32 * 0.05, ..base };
        render_band(&mut fb, W, H, 0, c);
    }
    let st_ms = t1.elapsed().as_secs_f64() * 1e3;
    let chk1 = checksum(&fb);

    let t2 = Instant::now();
    for f in 0..FRAMES {
        let c = Camera { yaw: base.yaw + f as f32 * 0.03, time: base.time + f as f32 * 0.05, ..base };
        let rows_per = H / 4;
        std::thread::scope(|s| {
            for (idx, chunk) in fb.chunks_mut(rows_per * W).enumerate() {
                let start = idx * rows_per;
                s.spawn(move || render_band(chunk, W, H, start, c));
            }
        });
    }
    let mt_ms = t2.elapsed().as_secs_f64() * 1e3;
    let chk2 = checksum(&fb);

    const N: usize = 65536;
    let (mut sx, mut sy, mut sz) = (vec![0.0f32; N], vec![0.0f32; N], vec![0.0f32; N]);
    let (mut svx, mut svy, mut svz) = (vec![0.0f32; N], vec![0.0f32; N], vec![0.0f32; N]);
    let mut stemp = vec![0.0f32; N];
    let mut rng = 42u32;
    for i in 0..N {
        rng = xorshift32(rng); let u1 = ((rng >> 8) as f32) / 16777216.0f32;
        rng = xorshift32(rng); let u2 = ((rng >> 8) as f32) / 16777216.0f32;
        rng = xorshift32(rng); let u3 = ((rng >> 8) as f32) / 16777216.0f32;
        rng = xorshift32(rng); let u4 = ((rng >> 8) as f32) / 16777216.0f32;
        let halo = u4 > 0.82f32;
        let r = if halo { 2.6 + u1 * u1 * 12.0 } else { 1.95 + u1 * u1 * 8.2 };
        let (sa, ca) = (u2 * 6.2831853f32).sin_cos();
        sx[i] = r * ca; sz[i] = r * sa;
        sy[i] = (u3 - 0.5) * 2.0 * if halo { 2.4 } else { 0.14 + 0.045 * r };
        let denom = if r > 1.25 { r - 0.95 } else { 0.30 };
        let vo = ((2.4 * r).sqrt() / denom).min(2.35);
        svx[i] = -sa * vo; svz[i] = ca * vo; svy[i] = (u4 - 0.5) * if halo { 0.35 } else { 0.05 };
        stemp[i] = 1.85 / (0.65 + 0.22 * r) + u4 * 0.25;
    }

    let t3 = Instant::now();
    for _ in 0..100 {
        step_stars(&mut sx, &mut sy, &mut sz, &mut svx, &mut svy, &mut svz, &mut stemp, 0.016, 0.90, 1.0);
    }
    let star_ms = t3.elapsed().as_secs_f64() * 1e3;
    let ssum = sx[0] + sx[1024] + sx[32768] + sz[65535];

    println!("RAY_1T_MS={:.2} chk={}", st_ms, chk1);
    println!("RAY_MT_MS={:.2} chk={}", mt_ms, chk2);
    println!("STARS_MS={:.2} sample={:.6}", star_ms, ssum);
}
