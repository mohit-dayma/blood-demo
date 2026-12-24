// 1:1 Node.js (V8 JIT) reference benchmark matching HEMOCOSM's exact math and workload.
const { performance } = require("perf_hooks");

function fastSin(x) {
  const k = x * 0.15915494309;
  const ks = k + 0.5;
  const ka = ks < 0 ? ks - 1.0 : ks;
  const r = x - (ka | 0) * 6.28318530718;
  const y = 1.27323954474 * r + -0.40528473456 * r * Math.abs(r);
  return y + 0.225 * (y * Math.abs(y) - y);
}
function fastCos(x) { return fastSin(x + 1.57079632679); }
function clamp(x, lo, hi) { return x < lo ? lo : x > hi ? hi : x; }
function acesU8(x) {
  const m = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1);
  return (Math.sqrt(m) * 255) | 0;
}

function renderFrame(fb, W, H, yaw, pitch, dist, time, spin, mass, steps) {
  const sy = Math.sin(yaw), cy = Math.cos(yaw);
  const sp = Math.sin(pitch), cp = Math.cos(pitch);
  const camX = dist * cp * sy, camY = dist * sp, camZ = dist * cp * cy;
  const invD = 1 / dist;
  const fx = -camX * invD, fy = -camY * invD, fz = -camZ * invD;
  const rLen = Math.sqrt(fz * fz + fx * fx + 1e-6);
  const rx = -fz / rLen, rz = fx / rLen;
  const ux = -rz * fy, uy = rz * fx - rx * fz, uz = rx * fy;
  const aspect = W / H, invW2 = (2 * aspect) / W, fov = 1.55;
  const rs = mass, rs2 = rs * rs, gravK = -1.5 * rs, photonR = 1.52 * rs;
  const diskIn = 1.68 * rs, diskOut = 6.8 * rs, invSpan = 1 / (5.12 * rs);

  for (let pyS = 0; pyS < H; pyS++) {
    const v = (0.5 - (pyS + 0.5) / H) * 2;
    const row = pyS * W;
    for (let pxS = 0; pxS < W; pxS++) {
      const u = (pxS + 0.5) * invW2 - aspect;
      const dx0 = rx * u + ux * v + fx * fov;
      const dy0 = uy * v + fy * fov;
      const dz0 = rz * u + uz * v + fz * fov;
      const dinv = 1 / Math.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
      let dx = dx0 * dinv, dy = dy0 * dinv, dz = dz0 * dinv;
      let px = camX, py = camY, pz = camZ;
      const lx = py * dz - pz * dy, ly = pz * dx - px * dz, lz = px * dy - py * dx;
      const h2 = lx * lx + ly * ly + lz * lz;
      let cr = 0, cg = 0, cb = 0, prAcc = 0, alive = 1, escaped = 0;

      for (let s = 0; s < steps; s++) {
        const r2 = px * px + py * py + pz * pz + 0.0001;
        const r = Math.sqrt(r2);
        if (r2 < rs2) alive = 0;
        const ds = clamp((r - 0.68 * rs) * 0.115, 0.055, 0.46);
        const invR2 = 1 / r2;
        const coeff = (gravK * h2 * invR2 * invR2) / r;
        const step = ds * alive * (1 - escaped);
        const ndx = dx + px * coeff * step, ndy = dy + py * coeff * step, ndz = dz + pz * coeff * step;
        const ndInv = 1 / Math.sqrt(ndx * ndx + ndy * ndy + ndz * ndz + 0.0001);
        dx = ndx * ndInv; dy = ndy * ndInv; dz = ndz * ndInv;
        const prevPy = py;
        px += dx * step; py += dy * step; pz += dz * step;
        const rXz = Math.sqrt(px * px + pz * pz + 0.0001);
        const absY = Math.abs(py);
        const crossBoost = prevPy * py <= 0 ? 2.35 : 1.0;
        const innerT = clamp((rXz - diskIn) * 1.8, 0, 1);
        const outerT = clamp((diskOut - rXz) * invSpan, 0, 1);
        const radialEnv = innerT * outerT * outerT;
        const thick = rXz * 0.032 + 0.085;
        const yn = absY / thick;
        const vertEnv = 1 / (yn * yn * yn + 1);
        const invRxz = 1 / rXz;
        const cPhi = px * invRxz, sPhi = pz * invRxz;
        const twist = rXz * 2.45 - time * 1.85;
        const ct = fastCos(twist), st = fastSin(twist);
        const cRot = cPhi * ct - sPhi * st, sRot = sPhi * ct + cPhi * st;
        const arm2 = 2 * cRot * cRot - 1;
        const rings = fastSin(rXz * 5.2 - time * 2.6);
        const plasma = clamp(arm2 * 0.32 + sRot * 0.22 + rings * 0.24 + 0.68, 0.18, 1.55);
        const tangDot = cPhi * dz - sPhi * dx;
        const beta = clamp(Math.sqrt((0.62 * rs) / Math.max(rXz, rs)) * spin, -0.66, 0.66);
        const doppler = clamp(1 / (1 - beta * tangDot), 0.38, 2.55);
        const glow = radialEnv * vertEnv * plasma * crossBoost * step * 0.46 * doppler * doppler * doppler;
        const heat = clamp((2.8 / (rXz + 0.6)) * doppler, 0.2, 2.6);
        cr += glow * (heat * 0.42 + 1.18);
        cg += glow * (heat * 0.54);
        cb += glow * (heat * heat * 0.24);
        const prD = r - photonR;
        prAcc += (0.032 / (prD * prD * 42 + 1)) * step;
        if (px * px + py * py + pz * pz > 520) escaped = 1;
      }
      const prL = prAcc * alive;
      cr += prL * 2.1; cg += prL * 1.15; cb += prL * 0.65;
      const nw1 = fastSin(dx * 6.5 + dz * 4.2), nw2 = fastCos(dy * 8.0 + dx * 3.5);
      const neb = Math.max(nw1 * nw2 + 0.35, 0) * (1 / (dy * dy * 9 + 1)) * alive * 0.11;
      const spV = Math.abs(fastSin(dx * 97.3) * fastSin(dy * 113.7) * fastCos(dz * 89.1));
      const stV = Math.max(spV - 0.84, 0);
      const sb = stV * stV * alive * 48;
      cr += neb * 0.85 + sb; cg += neb * 0.45 + sb * 0.95; cb += neb * 1.35 + sb * 1.15;
      fb[row + pxS] = (0xff000000 | (acesU8(cb) << 16) | (acesU8(cg) << 8) | acesU8(cr)) >>> 0;
    }
  }
}

const W = 640, H = 360, FRAMES = 20, STEPS = 48;
const fb = new Uint32Array(W * H);
renderFrame(fb, W, H, 0.38, 0.22, 11.2, 1.2, 0.9, 1.0, STEPS); // warmup
const t1 = performance.now();
for (let f = 0; f < FRAMES; f++) {
  renderFrame(fb, W, H, 0.38 + f * 0.03, 0.22, 11.2, 1.2 + f * 0.05, 0.9, 1.0, STEPS);
}
const rayMs = performance.now() - t1;

const N = 65536;
const sx = new Float32Array(N), sy = new Float32Array(N), sz = new Float32Array(N);
const svx = new Float32Array(N), svy = new Float32Array(N), svz = new Float32Array(N);
const stemp = new Float32Array(N);
let rng = 42 >>> 0;
const xsh = (s) => { s = (s ^ (s << 13)) >>> 0; s = (s ^ (s >>> 17)) >>> 0; return (s ^ (s << 5)) >>> 0; };
for (let i = 0; i < N; i++) {
  rng = xsh(rng); const u1 = (rng >>> 8) / 16777216;
  rng = xsh(rng); const u2 = (rng >>> 8) / 16777216;
  rng = xsh(rng); const u3 = (rng >>> 8) / 16777216;
  rng = xsh(rng); const u4 = (rng >>> 8) / 16777216;
  const halo = u4 > 0.82;
  const r = halo ? 2.6 + u1 * u1 * 12 : 1.95 + u1 * u1 * 8.2;
  const a = u2 * 6.2831853, sa = Math.sin(a), ca = Math.cos(a);
  sx[i] = r * ca; sz[i] = r * sa; sy[i] = (u3 - 0.5) * 2 * (halo ? 2.4 : 0.14 + 0.045 * r);
  const vo = Math.min(Math.sqrt(2.4 * r) / (r > 1.25 ? r - 0.95 : 0.3), 2.35);
  svx[i] = -sa * vo; svz[i] = ca * vo; svy[i] = (u4 - 0.5) * (halo ? 0.35 : 0.05);
  stemp[i] = 1.85 / (0.65 + 0.22 * r) + u4 * 0.25;
}
const t2 = performance.now();
for (let tk = 0; tk < 100; tk++) {
  for (let i = 0; i < N; i++) {
    const px = sx[i], py = sy[i], pz = sz[i];
    const r2 = px * px + py * py + pz * pz + 0.04;
    const r = Math.sqrt(r2), invR = 1 / r;
    const d = Math.max(r - 0.95, 0.32);
    const g = (2.4 / (d * d)) * invR;
    const drag = (0.585 * invR) / r2;
    const ax = -px * g - pz * drag, ay = -py * g, az = -pz * g + px * drag;
    const nvx = (svx[i] + ax * 0.016) * 0.9996, nvy = (svy[i] + ay * 0.016) * 0.9996, nvz = (svz[i] + az * 0.016) * 0.9996;
    const npx = px + nvx * 0.016, npy = py + nvy * 0.016, npz = pz + nvz * 0.016;
    const nr2 = npx * npx + npy * npy + npz * npz;
    if (nr2 < 1.45 || nr2 > 260) {
      const invNr = 1 / Math.sqrt(Math.max(nr2, 0.04));
      sx[i] = npx * invNr * 6.4; sy[i] = 0; sz[i] = npz * invNr * 6.4;
      svx[i] = -npz * invNr * 0.62; svy[i] = 0; svz[i] = npx * invNr * 0.62;
    } else {
      sx[i] = npx; sy[i] = npy; sz[i] = npz; svx[i] = nvx; svy[i] = nvy; svz[i] = nvz;
    }
    stemp[i] = stemp[i] * 0.92 + 0.08 * (3.4 / (r + 1));
  }
}
const starMs = performance.now() - t2;
console.log(`RAY_1T_MS=${rayMs.toFixed(2)}`);
console.log(`STARS_MS=${starMs.toFixed(2)} sample=${(sx[0] + sx[1024] + sx[32768] + sz[65535]).toFixed(6)}`);
