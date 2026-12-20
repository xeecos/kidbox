//! KidBox 3D 星球
//!
//! 运行在 RK3528（Mali-450 / Lima，OpenGL ES 2.0）上的原生 Rust GUI 应用：
//! - 鼠标滚轮缩放
//! - 鼠标左键拖拽旋转 / 翻滚星球（带惯性）
//! - 双击复位
//!
//! 渲染走 eframe/egui 的 `glow` 后端 + 自定义 GLES2 着色器（不使用 wgpu/Vulkan/GLES3）。

use eframe::egui::{
    self, pos2, vec2, Align2, Color32, CornerRadius, FontId, PointerButton, Rect, Sense,
};
use eframe::glow::{self, HasContext};
use std::sync::Arc;

// ============================================================================
// 基础数学
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
struct V3 {
    x: f32,
    y: f32,
    z: f32,
}

impl V3 {
    const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };

    fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    fn len(self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }
    fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
    fn clamp_len(self, max_len: f32) -> Self {
        let l = self.len();
        if l > max_len && l > 1e-6 {
            self.scale(max_len / l)
        } else {
            self
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Quat {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

impl Quat {
    const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    fn axis_angle(axis: V3, angle: f32) -> Self {
        let l = axis.len();
        if l < 1e-6 || angle.abs() < 1e-7 {
            return Self::IDENTITY;
        }
        let inv = 1.0 / l;
        let (s, c) = (angle * 0.5).sin_cos();
        Self {
            x: axis.x * inv * s,
            y: axis.y * inv * s,
            z: axis.z * inv * s,
            w: c,
        }
    }

    /// 四元数乘法：self * rhs（先做 rhs 旋转，再做 self 旋转）。
    fn mul(self, rhs: Self) -> Self {
        Self {
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        }
    }

    fn normalize(self) -> Self {
        let l = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if l < 1e-8 {
            return Self::IDENTITY;
        }
        let inv = 1.0 / l;
        Self {
            x: self.x * inv,
            y: self.y * inv,
            z: self.z * inv,
            w: self.w * inv,
        }
    }

    /// 列主序 3x3 旋转矩阵。
    fn mat3(&self) -> [f32; 9] {
        let (x, y, z, w) = (self.x, self.y, self.z, self.w);
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + z * w),
            2.0 * (x * z - y * w),
            2.0 * (x * y - z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + x * w),
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y),
        ]
    }
}

fn mat4_from_mat3(m: [f32; 9]) -> [f32; 16] {
    [
        m[0], m[1], m[2], 0.0, m[3], m[4], m[5], 0.0, m[6], m[7], m[8], 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn mat4_mul(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = s;
        }
    }
    out
}

fn perspective(fovy: f32, aspect: f32, near: f32, far: f32) -> [f32; 16] {
    let f = 1.0 / (fovy * 0.5).tan();
    let nf = 1.0 / (near - far);
    [
        f / aspect,
        0.0,
        0.0,
        0.0,
        0.0,
        f,
        0.0,
        0.0,
        0.0,
        0.0,
        (far + near) * nf,
        -1.0,
        0.0,
        0.0,
        2.0 * far * near * nf,
        0.0,
    ]
}

fn translate_z(z: f32) -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, z, 1.0,
    ]
}

// ============================================================================
// 程序化纹理：星空背景 & 星球表面
// ============================================================================

struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Self(seed.max(1))
    }
    fn next_u32(&mut self) -> u32 {
        // xorshift32
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn f32(&mut self) -> f32 {
        (self.next_u32() & 0x00ff_ffff) as f32 / 16_777_215.0
    }
}

fn hash3(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut n = (x.wrapping_mul(73856093))
        ^ (y.wrapping_mul(19349663))
        ^ (z.wrapping_mul(83492791))
        ^ (seed as i32);
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    n ^= n >> 16;
    ((n as u32) & 0x00ff_ffff) as f32 / 16_777_215.0
}

fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn noise3(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let zi = z.floor() as i32;
    let tx = smoothstep(x - xi as f32);
    let ty = smoothstep(y - yi as f32);
    let tz = smoothstep(z - zi as f32);

    let c000 = hash3(xi, yi, zi, seed);
    let c100 = hash3(xi + 1, yi, zi, seed);
    let c010 = hash3(xi, yi + 1, zi, seed);
    let c110 = hash3(xi + 1, yi + 1, zi, seed);
    let c001 = hash3(xi, yi, zi + 1, seed);
    let c101 = hash3(xi + 1, yi, zi + 1, seed);
    let c011 = hash3(xi, yi + 1, zi + 1, seed);
    let c111 = hash3(xi + 1, yi + 1, zi + 1, seed);

    let x00 = lerp(c000, c100, tx);
    let x10 = lerp(c010, c110, tx);
    let x01 = lerp(c001, c101, tx);
    let x11 = lerp(c011, c111, tx);
    let y0 = lerp(x00, x10, ty);
    let y1 = lerp(x01, x11, ty);
    lerp(y0, y1, tz)
}

fn fbm3(x: f32, y: f32, z: f32, octaves: u32, seed: u32) -> f32 {
    let mut fx = x;
    let mut fy = y;
    let mut fz = z;
    let mut amp = 0.5;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for i in 0..octaves {
        sum += amp * noise3(fx, fy, fz, seed.wrapping_add(i * 37));
        norm += amp;
        fx = fx * 2.03 + 13.1;
        fy = fy * 2.03 - 7.7;
        fz = fz * 2.03 + 3.3;
        amp *= 0.5;
    }
    sum / norm
}

fn mix_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    ]
}

/// 生成 1024x512 的深空背景纹理（星云 + 星星），RGBA8。
fn make_starfield(w: usize, h: usize) -> Vec<u8> {
    let mut data = vec![0u8; w * h * 4];
    // 预生成一些柔和星云团
    let mut rng = Rng::new(0x51A7_2026);
    let mut blobs: Vec<(f32, f32, f32, [f32; 3], f32)> = Vec::new();
    for i in 0..7 {
        let cx = rng.f32();
        let cy = 0.2 + rng.f32() * 0.6;
        let r = 0.12 + rng.f32() * 0.22;
        let col = match i % 4 {
            0 => [0.10, 0.20, 0.55],
            1 => [0.28, 0.12, 0.48],
            2 => [0.06, 0.28, 0.42],
            _ => [0.32, 0.18, 0.42],
        };
        blobs.push((cx, cy, r, col, 0.32 + rng.f32() * 0.28));
    }

    for y in 0..h {
        let fy = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let fx = (x as f32 + 0.5) / w as f32;
            // 深空底色渐变
            let mut r = 0.008 + 0.010 * fy;
            let mut g = 0.012 + 0.016 * fy;
            let mut b = 0.035 + 0.045 * fy;
            for (cx, cy, rad, col, strength) in &blobs {
                let dx = fx - cx;
                let dy = (fy - cy) * 1.4;
                let d2 = (dx * dx + dy * dy) / (rad * rad);
                let fall = (-d2 * 2.2).exp() * strength;
                // 用噪声打散星云边缘
                let n = noise3(fx * 5.0, fy * 5.0, 1.5, 99);
                let k = fall * (0.55 + 0.75 * n);
                r += col[0] * k;
                g += col[1] * k;
                b += col[2] * k;
            }
            let i = (y * w + x) * 4;
            data[i] = (r.clamp(0.0, 1.0) * 255.0) as u8;
            data[i + 1] = (g.clamp(0.0, 1.0) * 255.0) as u8;
            data[i + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
            data[i + 3] = 255;
        }
    }

    // 星星：叠加小高斯光斑（含少量彩色亮星）
    for i in 0..1500 {
        let sx = rng.f32() * (w - 1) as f32;
        let sy = rng.f32() * (h - 1) as f32;
        let bright = 0.25 + rng.f32().powf(2.2) * 0.95;
        let radius = 0.65 + bright * 1.25;
        let (sr, sg, sb) = match i % 11 {
            0 => (1.0, 0.82, 0.68),
            1 => (0.74, 0.86, 1.0),
            2 => (1.0, 0.95, 0.84),
            _ => (0.95, 0.97, 1.0),
        };
        let ri = radius.ceil() as i32;
        let cx = sx.round() as i32;
        let cy = sy.round() as i32;
        for dy in -ri..=ri {
            for dx in -ri..=ri {
                let px = cx + dx;
                let py = cy + dy;
                if px < 0 || py < 0 || px >= w as i32 || py >= h as i32 {
                    continue;
                }
                let d2 = (px as f32 - sx).powi(2) + (py as f32 - sy).powi(2);
                let f = (-d2 / (radius * radius) * 2.4).exp() * bright;
                if f < 0.01 {
                    continue;
                }
                let idx = (py as usize * w + px as usize) * 4;
                data[idx] = (data[idx] as f32 + sr * f * 255.0).min(255.0) as u8;
                data[idx + 1] = (data[idx + 1] as f32 + sg * f * 255.0).min(255.0) as u8;
                data[idx + 2] = (data[idx + 2] as f32 + sb * f * 255.0).min(255.0) as u8;
            }
        }
    }
    data
}

/// 生成 1024x512 的星球表面纹理（类地行星：海洋/陆地/山脉/冰盖/云层）。
/// 返回 RGBA8，alpha 通道存“水面反光强度”（海洋≈1，陆地≈0.1）。
fn make_planet_texture(w: usize, h: usize) -> Vec<u8> {
    let mut data = vec![0u8; w * h * 4];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(2, 4)
        .min(h);
    let rows_per = (h + threads - 1) / threads;
    let row_bytes = w * 4;

    std::thread::scope(|s| {
        for (ti, chunk) in data.chunks_mut(rows_per * row_bytes).enumerate() {
            let y0 = ti * rows_per;
            s.spawn(move || {
                for (row, out_row) in chunk.chunks_mut(row_bytes).enumerate() {
                    let y = y0 + row;
                    let v = (y as f32 + 0.5) / h as f32;
                    let lat = (0.5 - v) * std::f32::consts::PI;
                    let (slat, clat) = lat.sin_cos();
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / w as f32;
                        let lon = (u - 0.5) * std::f32::consts::TAU;
                        let (slon, clon) = lon.sin_cos();
                        // 与球体 UV 对应的方向（经度 0 朝向 +Z）
                        let dx = clat * clon;
                        let dy = slat;
                        let dz = clat * slon;

                        // 低频域扭曲，让大陆边缘不规则
                        let wx = fbm3(dx * 2.1 + 5.2, dy * 2.1 + 1.3, dz * 2.1 + 9.1, 3, 11);
                        let wy = fbm3(dx * 2.1 - 3.7, dy * 2.1 + 8.4, dz * 2.1 - 2.5, 3, 23);
                        let wz = fbm3(dx * 2.1 + 7.9, dy * 2.1 - 4.6, dz * 2.1 + 6.8, 3, 37);
                        let px = dx + (wx - 0.5) * 0.55;
                        let py = dy + (wy - 0.5) * 0.55;
                        let pz = dz + (wz - 0.5) * 0.55;

                        let elev = fbm3(px * 1.65 + 2.0, py * 1.65 - 1.0, pz * 1.65 + 4.0, 6, 101);
                        let detail = fbm3(px * 5.2 + 1.0, py * 5.2, pz * 5.2 - 3.0, 4, 211);

                        let sea_level = 0.535;
                        let mut wet: f32;
                        let mut col: [f32; 3];

                        if elev < sea_level {
                            // 海洋：近岸浅青 → 深海深蓝
                            let coast = ((elev - 0.37) / (sea_level - 0.37)).clamp(0.0, 1.0);
                            let deep = [0.020, 0.075, 0.24];
                            let mid = [0.055, 0.26, 0.46];
                            let shallow = [0.16, 0.56, 0.66];
                            let c = if coast < 0.55 {
                                mix_rgb(deep, mid, coast / 0.55)
                            } else {
                                mix_rgb(mid, shallow, (coast - 0.55) / 0.45)
                            };
                            col = c;
                            wet = 1.0;
                        } else {
                            // 陆地：低地绿 → 高原棕 → 雪峰；干旱度由单独噪声控制
                            let land_h = ((elev - sea_level) / 0.235).clamp(0.0, 1.0);
                            let moist = fbm3(px * 2.8 + 20.0, py * 2.8 - 5.0, pz * 2.8 + 11.0, 4, 303);
                            let sand = [0.72, 0.65, 0.43];
                            let lush = [0.16, 0.44, 0.20];
                            let olive = [0.34, 0.49, 0.21];
                            let arid = [0.57, 0.45, 0.29];
                            let rock = [0.50, 0.42, 0.34];
                            let snow = [0.87, 0.90, 0.94];

                            let low = mix_rgb(lush, olive, (moist - 0.42).clamp(0.0, 1.0) / 0.30);
                            let low = if moist < 0.42 {
                                mix_rgb(arid, low, (moist - 0.30).clamp(0.0, 1.0) / 0.12)
                            } else {
                                low
                            };
                            let shore = (land_h / 0.10).clamp(0.0, 1.0);
                            let mut land_col = mix_rgb(sand, low, smoothstep(shore));
                            if land_h > 0.42 {
                                let t = ((land_h - 0.42) / 0.30).clamp(0.0, 1.0);
                                land_col = mix_rgb(land_col, rock, smoothstep(t));
                            }
                            if land_h > 0.70 {
                                let t = ((land_h - 0.70) / 0.24).clamp(0.0, 1.0);
                                land_col = mix_rgb(land_col, snow, smoothstep(t));
                            }
                            col = land_col;
                            wet = 0.10;
                        }

                        // 细节明暗
                        let shade = 0.86 + 0.28 * detail;
                        col[0] *= shade;
                        col[1] *= shade;
                        col[2] *= shade;

                        // 极地冰盖
                        let noise_ice = fbm3(dx * 3.3, dy * 3.3, dz * 3.3, 3, 177);
                        let cap_edge = 1.10 + (noise_ice - 0.5) * 0.22;
                        let cap = smoothstep(
                            ((lat.abs() - cap_edge) / 0.20).clamp(0.0, 1.0),
                        );
                        if cap > 0.0 {
                            let ice = [0.91, 0.95, 1.0];
                            col = mix_rgb(col, ice, cap);
                            wet = lerp(wet, 0.04, cap);
                        }

                        // 云层：两套不同尺度的 fbm 叠加
                        let c1 = fbm3(dx * 2.4 + 7.0, dy * 3.1 - 1.5, dz * 2.4 - 3.0, 5, 401);
                        let c2 = fbm3(dx * 6.3 - 2.0, dy * 6.3 + 2.0, dz * 6.3 + 5.0, 3, 503);
                        let cloud = smoothstep(((c1 + (c2 - 0.5) * 0.24) - 0.56) / 0.17);
                        if cloud > 0.0 {
                            let cl = [0.96, 0.97, 1.0];
                            col = mix_rgb(col, cl, cloud * 0.82);
                            wet *= 1.0 - cloud * 0.85;
                        }

                        let idx = x * 4;
                        out_row[idx] = (col[0].clamp(0.0, 1.0) * 255.0) as u8;
                        out_row[idx + 1] = (col[1].clamp(0.0, 1.0) * 255.0) as u8;
                        out_row[idx + 2] = (col[2].clamp(0.0, 1.0) * 255.0) as u8;
                        out_row[idx + 3] = (wet.clamp(0.0, 1.0) * 255.0) as u8;
                    }
                }
            });
        }
    });
    data
}

// ============================================================================
// 网格
// ============================================================================

struct SphereMesh {
    /// 交错顶点：pos3 + normal3 + uv2
    verts: Vec<f32>,
    indices: Vec<u16>,
}

fn build_sphere(lon_seg: usize, lat_seg: usize) -> SphereMesh {
    let mut verts =
        Vec::with_capacity((lon_seg + 1) * (lat_seg + 1) * 8);
    for iy in 0..=lat_seg {
        let v = iy as f32 / lat_seg as f32;
        let lat = (0.5 - v) * std::f32::consts::PI;
        let (slat, clat) = lat.sin_cos();
        for ix in 0..=lon_seg {
            let u = ix as f32 / lon_seg as f32;
            let lon = (u - 0.5) * std::f32::consts::TAU;
            let (slon, clon) = lon.sin_cos();
            let x = clat * clon;
            let y = slat;
            let z = clat * slon;
            verts.extend_from_slice(&[x, y, z, x, y, z, u, v]);
        }
    }

    let ring = lon_seg + 1;
    let mut indices: Vec<u16> = Vec::with_capacity(lon_seg * lat_seg * 6);
    for iy in 0..lat_seg {
        for ix in 0..lon_seg {
            let a = (iy * ring + ix) as u16;
            let b = ((iy + 1) * ring + ix) as u16;
            let c = a + 1;
            let d = b + 1;
            // 从球外侧看逆时针
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    SphereMesh { verts, indices }
}

// ============================================================================
// OpenGL（GLES2 兼容）渲染器
// ============================================================================

struct PaintParams {
    mvp: [f32; 16],
    model3: [f32; 9],
    cam_z: f32,
}

struct PlanetGl {
    bg_prog: glow::Program,
    bg_vbo: glow::Buffer,
    bg_vao: Option<glow::VertexArray>,
    bg_u_tex: Option<glow::UniformLocation>,
    bg_tex: glow::Texture,
    bg_locs: [u32; 2],

    planet_prog: glow::Program,
    planet_vbo: glow::Buffer,
    planet_ebo: glow::Buffer,
    planet_vao: Option<glow::VertexArray>,
    planet_index_count: i32,
    planet_tex: glow::Texture,
    u_mvp: Option<glow::UniformLocation>,
    u_model3: Option<glow::UniformLocation>,
    u_light: Option<glow::UniformLocation>,
    u_cam: Option<glow::UniformLocation>,
    u_tex: Option<glow::UniformLocation>,
    planet_locs: [u32; 3],
}

unsafe fn compile_program(
    gl: &glow::Context,
    vert_src: &str,
    frag_src: &str,
) -> Result<glow::Program, String> {
    let vs = gl
        .create_shader(glow::VERTEX_SHADER)
        .map_err(|e| format!("create vertex shader: {e}"))?;
    gl.shader_source(vs, vert_src);
    gl.compile_shader(vs);
    if !gl.get_shader_compile_status(vs) {
        let log = gl.get_shader_info_log(vs);
        gl.delete_shader(vs);
        return Err(format!("vertex shader compile failed: {log}"));
    }
    let fs = gl
        .create_shader(glow::FRAGMENT_SHADER)
        .map_err(|e| format!("create fragment shader: {e}"))?;
    gl.shader_source(fs, frag_src);
    gl.compile_shader(fs);
    if !gl.get_shader_compile_status(fs) {
        let log = gl.get_shader_info_log(fs);
        gl.delete_shader(vs);
        gl.delete_shader(fs);
        return Err(format!("fragment shader compile failed: {log}"));
    }
    let prog = gl
        .create_program()
        .map_err(|e| format!("create program: {e}"))?;
    gl.attach_shader(prog, vs);
    gl.attach_shader(prog, fs);
    gl.link_program(prog);
    gl.detach_shader(prog, vs);
    gl.detach_shader(prog, fs);
    gl.delete_shader(vs);
    gl.delete_shader(fs);
    if !gl.get_program_link_status(prog) {
        let log = gl.get_program_info_log(prog);
        gl.delete_program(prog);
        return Err(format!("program link failed: {log}"));
    }
    Ok(prog)
}

fn supports_vao(gl: &glow::Context) -> bool {
    let version = unsafe { gl.get_parameter_string(glow::VERSION) };
    if version.contains("OpenGL ES") {
        if version.contains("2.0") {
            let exts = gl.supported_extensions();
            exts.iter()
                .any(|e| e == "GL_OES_vertex_array_object" || e == "OES_vertex_array_object")
        } else {
            true
        }
    } else if version.starts_with('2') {
        let exts = gl.supported_extensions();
        exts.iter()
            .any(|e| e == "GL_ARB_vertex_array_object" || e == "ARB_vertex_array_object")
    } else {
        true
    }
}

impl PlanetGl {
    fn new(
        gl: &glow::Context,
        bg_pixels: &[u8],
        planet_pixels: &[u8],
        tex_w: usize,
        tex_h: usize,
    ) -> Result<Self, String> {
        let is_es = unsafe { gl.get_parameter_string(glow::VERSION) }.contains("OpenGL ES");
        let frag_precision = if is_es {
            "precision mediump float;\n"
        } else {
            ""
        };

        let bg_vert = r#"
attribute vec2 a_pos;
attribute vec2 a_uv;
varying vec2 v_uv;
void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"#;
        let bg_frag = format!(
            r#"{frag_precision}uniform sampler2D u_tex;
varying vec2 v_uv;
void main() {{
    vec3 c = texture2D(u_tex, v_uv).rgb;
    vec2 p = v_uv - vec2(0.5, 0.5);
    float v = smoothstep(0.95, 0.30, length(p));
    c *= 0.55 + 0.45 * v;
    gl_FragColor = vec4(c, 1.0);
}}
"#
        );

        let planet_vert = r#"
attribute vec3 a_pos;
attribute vec3 a_normal;
attribute vec2 a_uv;
uniform mat4 u_mvp;
uniform mat3 u_model3;
varying vec3 v_normal;
varying vec3 v_pos;
varying vec2 v_uv;
void main() {
    v_normal = u_model3 * a_normal;
    v_pos = u_model3 * a_pos;
    v_uv = a_uv;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"#;
        let planet_frag = format!(
            r#"{frag_precision}uniform sampler2D u_tex;
uniform vec3 u_light;
uniform vec3 u_cam;
varying vec3 v_normal;
varying vec3 v_pos;
varying vec2 v_uv;
void main() {{
    vec4 texel = texture2D(u_tex, v_uv);
    vec3 N = normalize(v_normal);
    vec3 L = normalize(u_light);
    vec3 V = normalize(u_cam - v_pos);
    float diff = max(dot(N, L), 0.0);
    vec3 base = texel.rgb;
    // 轻微暖色环境光 + 主光
    vec3 lit = base * (vec3(0.055, 0.065, 0.085) + vec3(1.02, 0.98, 0.94) * pow(diff, 0.85));
    // 海面高光（alpha 存反光强度）
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 48.0) * texel.a * 0.75 * step(0.0001, diff);
    lit += vec3(1.0, 0.94, 0.84) * spec;
    // 大气边缘辉光
    float rim = pow(1.0 - max(dot(N, V), 0.0), 2.6);
    lit += vec3(0.22, 0.50, 1.0) * rim * (0.25 + 0.75 * diff) * 0.95;
    gl_FragColor = vec4(lit, 1.0);
}}
"#
        );

        unsafe {
            let bg_prog = compile_program(gl, bg_vert, &bg_frag)?;
            let planet_prog = compile_program(gl, planet_vert, &planet_frag)?;

            let bg_locs = [
                gl.get_attrib_location(bg_prog, "a_pos")
                    .ok_or_else(|| "bg a_pos missing".to_string())?,
                gl.get_attrib_location(bg_prog, "a_uv")
                    .ok_or_else(|| "bg a_uv missing".to_string())?,
            ];
            let planet_locs = [
                gl.get_attrib_location(planet_prog, "a_pos")
                    .ok_or_else(|| "planet a_pos missing".to_string())?,
                gl.get_attrib_location(planet_prog, "a_normal")
                    .ok_or_else(|| "planet a_normal missing".to_string())?,
                gl.get_attrib_location(planet_prog, "a_uv")
                    .ok_or_else(|| "planet a_uv missing".to_string())?,
            ];
            let bg_u_tex = gl.get_uniform_location(bg_prog, "u_tex");
            let u_mvp = gl.get_uniform_location(planet_prog, "u_mvp");
            let u_model3 = gl.get_uniform_location(planet_prog, "u_model3");
            let u_light = gl.get_uniform_location(planet_prog, "u_light");
            let u_cam = gl.get_uniform_location(planet_prog, "u_cam");
            let u_tex = gl.get_uniform_location(planet_prog, "u_tex");

            // 背景全屏四边形
            let bg_vbo = gl
                .create_buffer()
                .map_err(|e| format!("create bg vbo: {e}"))?;
            let quad: [f32; 24] = [
                -1.0, -1.0, 0.0, 0.0, //
                1.0, -1.0, 1.0, 0.0, //
                -1.0, 1.0, 0.0, 1.0, //
                -1.0, 1.0, 0.0, 1.0, //
                1.0, -1.0, 1.0, 0.0, //
                1.0, 1.0, 1.0, 1.0,
            ];
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(bg_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                slice_as_bytes(&quad),
                glow::STATIC_DRAW,
            );

            // 星球球体
            let mesh = build_sphere(72, 44);
            let planet_vbo = gl
                .create_buffer()
                .map_err(|e| format!("create planet vbo: {e}"))?;
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(planet_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                slice_as_bytes(&mesh.verts),
                glow::STATIC_DRAW,
            );
            let planet_ebo = gl
                .create_buffer()
                .map_err(|e| format!("create planet ebo: {e}"))?;
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(planet_ebo));
            gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                slice_as_bytes(&mesh.indices),
                glow::STATIC_DRAW,
            );
            let planet_index_count = mesh.indices.len() as i32;

            let use_vao = supports_vao(gl);
            let bg_vao = if use_vao {
                let vao = gl
                    .create_vertex_array()
                    .map_err(|e| format!("create bg vao: {e}"))?;
                gl.bind_vertex_array(Some(vao));
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(bg_vbo));
                gl.enable_vertex_attrib_array(bg_locs[0]);
                gl.vertex_attrib_pointer_f32(bg_locs[0], 2, glow::FLOAT, false, 16, 0);
                gl.enable_vertex_attrib_array(bg_locs[1]);
                gl.vertex_attrib_pointer_f32(bg_locs[1], 2, glow::FLOAT, false, 16, 8);
                gl.bind_vertex_array(None);
                Some(vao)
            } else {
                None
            };
            let planet_vao = if use_vao {
                let vao = gl
                    .create_vertex_array()
                    .map_err(|e| format!("create planet vao: {e}"))?;
                gl.bind_vertex_array(Some(vao));
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(planet_vbo));
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(planet_ebo));
                let stride = 32;
                gl.enable_vertex_attrib_array(planet_locs[0]);
                gl.vertex_attrib_pointer_f32(planet_locs[0], 3, glow::FLOAT, false, stride, 0);
                gl.enable_vertex_attrib_array(planet_locs[1]);
                gl.vertex_attrib_pointer_f32(planet_locs[1], 3, glow::FLOAT, false, stride, 12);
                gl.enable_vertex_attrib_array(planet_locs[2]);
                gl.vertex_attrib_pointer_f32(planet_locs[2], 2, glow::FLOAT, false, stride, 24);
                gl.bind_vertex_array(None);
                Some(vao)
            } else {
                None
            };

            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);

            let bg_tex = upload_texture(gl, bg_pixels, tex_w, tex_h, glow::CLAMP_TO_EDGE)?;
            let planet_tex = upload_texture(gl, planet_pixels, tex_w, tex_h, glow::REPEAT)?;

            println!(
                "[planet3d] GL 初始化完成: {} | VAO={} | 星球顶点 {}，三角形 {}",
                if is_es {
                    "OpenGL ES"
                } else {
                    "OpenGL"
                },
                use_vao,
                mesh.verts.len() / 8,
                mesh.indices.len() / 3
            );

            Ok(Self {
                bg_prog,
                bg_vbo,
                bg_vao,
                bg_u_tex,
                bg_tex,
                bg_locs,
                planet_prog,
                planet_vbo,
                planet_ebo,
                planet_vao,
                planet_index_count,
                planet_tex,
                u_mvp,
                u_model3,
                u_light,
                u_cam,
                u_tex,
                planet_locs,
            })
        }
    }

    fn paint(&self, gl: &glow::Context, info: &egui::PaintCallbackInfo, params: &PaintParams) {
        let vp = info.viewport_in_pixels();
        let w_px = vp.width_px.max(1) as f32;
        let h_px = vp.height_px.max(1) as f32;
        let aspect = w_px / h_px;

        unsafe {
            // 清屏（先关掉 scissor，确保整个回调区域都被清空）
            gl.disable(glow::SCISSOR_TEST);
            gl.viewport(vp.left_px, vp.from_bottom_px, vp.width_px, vp.height_px);
            gl.depth_mask(true);
            gl.color_mask(true, true, true, true);
            gl.clear_color(0.004, 0.006, 0.02, 1.0);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);

            // 1) 星空背景
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);
            gl.disable(glow::BLEND);
            gl.depth_mask(false);
            gl.use_program(Some(self.bg_prog));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.bg_tex));
            gl.uniform_1_i32(self.bg_u_tex.as_ref(), 0);
            if let Some(vao) = self.bg_vao {
                gl.bind_vertex_array(Some(vao));
            } else {
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.bg_vbo));
                gl.enable_vertex_attrib_array(self.bg_locs[0]);
                gl.vertex_attrib_pointer_f32(self.bg_locs[0], 2, glow::FLOAT, false, 16, 0);
                gl.enable_vertex_attrib_array(self.bg_locs[1]);
                gl.vertex_attrib_pointer_f32(self.bg_locs[1], 2, glow::FLOAT, false, 16, 8);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 6);
            if self.bg_vao.is_some() {
                gl.bind_vertex_array(None);
            } else {
                gl.disable_vertex_attrib_array(self.bg_locs[0]);
                gl.disable_vertex_attrib_array(self.bg_locs[1]);
            }

            // 2) 星球
            gl.depth_mask(true);
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LEQUAL);
            gl.enable(glow::CULL_FACE);
            gl.cull_face(glow::BACK);
            gl.front_face(glow::CCW);
            gl.use_program(Some(self.planet_prog));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.planet_tex));
            gl.uniform_1_i32(self.u_tex.as_ref(), 0);
            gl.uniform_matrix_4_f32_slice(self.u_mvp.as_ref(), false, &params.mvp);
            gl.uniform_matrix_3_f32_slice(self.u_model3.as_ref(), false, &params.model3);
            gl.uniform_3_f32(self.u_light.as_ref(), -0.52, 0.42, 0.74);
            gl.uniform_3_f32(self.u_cam.as_ref(), 0.0, 0.0, params.cam_z);

            if let Some(vao) = self.planet_vao {
                gl.bind_vertex_array(Some(vao));
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.planet_ebo));
            } else {
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.planet_vbo));
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.planet_ebo));
                let stride = 32;
                gl.enable_vertex_attrib_array(self.planet_locs[0]);
                gl.vertex_attrib_pointer_f32(self.planet_locs[0], 3, glow::FLOAT, false, stride, 0);
                gl.enable_vertex_attrib_array(self.planet_locs[1]);
                gl.vertex_attrib_pointer_f32(
                    self.planet_locs[1],
                    3,
                    glow::FLOAT,
                    false,
                    stride,
                    12,
                );
                gl.enable_vertex_attrib_array(self.planet_locs[2]);
                gl.vertex_attrib_pointer_f32(
                    self.planet_locs[2],
                    2,
                    glow::FLOAT,
                    false,
                    stride,
                    24,
                );
            }
            gl.draw_elements(
                glow::TRIANGLES,
                self.planet_index_count,
                glow::UNSIGNED_SHORT,
                0,
            );

            // 恢复状态，交给 egui_glow 继续绘制 HUD
            if self.planet_vao.is_some() {
                gl.bind_vertex_array(None);
            } else {
                for loc in self.planet_locs {
                    gl.disable_vertex_attrib_array(loc);
                }
            }
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.use_program(None);
            gl.disable(glow::CULL_FACE);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::BLEND);
            gl.depth_mask(true);
            let _ = aspect;
        }
    }
}

fn slice_as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

unsafe fn upload_texture(
    gl: &glow::Context,
    pixels: &[u8],
    w: usize,
    h: usize,
    wrap_s: u32,
) -> Result<glow::Texture, String> {
    let tex = gl.create_texture().map_err(|e| format!("create texture: {e}"))?;
    gl.bind_texture(glow::TEXTURE_2D, Some(tex));
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, wrap_s as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);
    gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
    gl.tex_image_2d(
        glow::TEXTURE_2D,
        0,
        glow::RGBA as i32,
        w as i32,
        h as i32,
        0,
        glow::RGBA,
        glow::UNSIGNED_BYTE,
        glow::PixelUnpackData::Slice(Some(pixels)),
    );
    gl.bind_texture(glow::TEXTURE_2D, None);
    Ok(tex)
}

// ============================================================================
// egui 应用
// ============================================================================

const TEX_W: usize = 1024;
const TEX_H: usize = 512;
const DEFAULT_ZOOM: f32 = 3.25;
const MIN_ZOOM: f32 = 1.75;
const MAX_ZOOM: f32 = 7.0;
const DRAG_SENS: f32 = 0.0068;

fn initial_rotation() -> Quat {
    Quat::axis_angle(V3::X, -0.22)
        .mul(Quat::axis_angle(V3::Y, 0.55))
        .normalize()
}

struct PlanetApp {
    gl: Option<Arc<PlanetGl>>,
    gl_error: Option<String>,
    rot: Quat,
    zoom: f32,
    target_zoom: f32,
    ang_vel: V3,
}

impl PlanetApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let bg = make_starfield(TEX_W, TEX_H);
        let planet = make_planet_texture(TEX_W, TEX_H);
        let mut gl = None;
        let mut gl_error = None;
        match cc.gl.as_ref() {
            Some(gl_ctx) => match PlanetGl::new(gl_ctx, &bg, &planet, TEX_W, TEX_H) {
                Ok(g) => gl = Some(Arc::new(g)),
                Err(e) => {
                    eprintln!("[planet3d] GL 初始化失败: {e}");
                    gl_error = Some(e);
                }
            },
            None => {
                gl_error = Some("当前渲染后端没有可用的 OpenGL 上下文".to_string());
            }
        }
        Self {
            gl,
            gl_error,
            rot: initial_rotation(),
            zoom: DEFAULT_ZOOM,
            target_zoom: DEFAULT_ZOOM,
            ang_vel: V3::ZERO,
        }
    }
}

impl eframe::App for PlanetApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let full = ui.max_rect();
        let resp = ui.interact(
            full,
            egui::Id::unique("planet3d-canvas"),
            Sense::click_and_drag(),
        );
        let dt = ctx.input(|i| i.stable_dt.clamp(0.001, 0.05));

        // 滚轮缩放（含触控板/捏合）
        let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
        let zoom_delta = ctx.input(|i| i.zoom_delta());
        if scroll_y.abs() > 0.001 {
            self.target_zoom =
                (self.target_zoom * (-scroll_y * 0.0016).exp()).clamp(MIN_ZOOM, MAX_ZOOM);
            ctx.request_repaint();
        }
        if (zoom_delta - 1.0).abs() > 0.001 {
            self.target_zoom = (self.target_zoom / zoom_delta).clamp(MIN_ZOOM, MAX_ZOOM);
            ctx.request_repaint();
        }

        // 左键拖拽旋转（视图空间内绕 Y/X 轴）
        if resp.dragged_by(PointerButton::Primary) {
            let d = resp.drag_delta();
            if d.length_sq() > 0.0001 {
                let q = Quat::axis_angle(V3::Y, d.x * DRAG_SENS)
                    .mul(Quat::axis_angle(V3::X, d.y * DRAG_SENS));
                self.rot = q.mul(self.rot).normalize();
                self.ang_vel = V3::new(d.y * DRAG_SENS / dt, d.x * DRAG_SENS / dt, 0.0)
                    .clamp_len(9.0);
                ctx.request_repaint();
            }
        } else if self.ang_vel.len() > 0.015 {
            let w = self.ang_vel;
            let speed = w.len();
            let axis = V3::new(w.x / speed, w.y / speed, w.z / speed);
            let q = Quat::axis_angle(axis, speed * dt);
            self.rot = q.mul(self.rot).normalize();
            self.ang_vel = w.scale((-2.8 * dt).exp());
            if self.ang_vel.len() <= 0.015 {
                self.ang_vel = V3::ZERO;
            }
            ctx.request_repaint();
        }

        // 双击复位
        if resp.double_clicked() {
            self.rot = initial_rotation();
            self.ang_vel = V3::ZERO;
            self.target_zoom = DEFAULT_ZOOM;
            ctx.request_repaint();
        }

        // 鼠标右键：退出应用，回到 KidBox 平台主页
        if resp.secondary_clicked() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        // 平滑缩放
        let dz = self.target_zoom - self.zoom;
        if dz.abs() > 0.0005 {
            let k = 1.0 - (-dt * 11.0).exp();
            self.zoom += dz * k;
            ctx.request_repaint();
        } else {
            self.zoom = self.target_zoom;
        }

        // 光标形态
        let cursor = if resp.dragged_by(PointerButton::Primary) || self.ang_vel.len() > 0.35 {
            egui::CursorIcon::Grabbing
        } else {
            egui::CursorIcon::Grab
        };
        ctx.set_cursor_icon(cursor);

        // 渲染回调
        if let Some(gl_state) = &self.gl {
            let aspect = (full.width() / full.height().max(1.0)).max(0.01);
            let model3 = self.rot.mat3();
            let model4 = mat4_from_mat3(model3);
            let view = translate_z(-self.zoom);
            let proj = perspective(45f32.to_radians(), aspect, 0.05, 100.0);
            let mvp = mat4_mul(proj, mat4_mul(view, model4));
            let params = PaintParams {
                mvp,
                model3,
                cam_z: self.zoom,
            };
            let state = Arc::clone(gl_state);
            let cb = eframe::egui_glow::CallbackFn::new(move |info, painter| {
                state.paint(painter.gl(), &info, &params);
            });
            ui.painter().add(egui::PaintCallback {
                rect: full,
                callback: Arc::new(cb),
            });
        } else {
            let p = ui.painter();
            p.rect_filled(full, CornerRadius::ZERO, Color32::from_rgb(6, 10, 26));
            p.text(
                full.center(),
                Align2::CENTER_CENTER,
                "3D Planet: OpenGL 初始化失败",
                FontId::proportional(28.0),
                Color32::from_rgb(255, 190, 160),
            );
            if let Some(err) = &self.gl_error {
                p.text(
                    pos2(full.center().x, full.center().y + 42.0),
                    Align2::CENTER_CENTER,
                    err,
                    FontId::proportional(16.0),
                    Color32::from_rgb(200, 205, 220),
                );
            }
        }

        // HUD 覆盖层
        draw_hud(ui, full, self.zoom);
    }
}

fn draw_hud(ui: &mut egui::Ui, full: Rect, zoom: f32) {
    let p = ui.painter();

    // 左上角标题
    let title_rect = Rect::from_min_size(full.min + vec2(26.0, 22.0), vec2(186.0, 50.0));
    p.rect_filled(
        title_rect,
        CornerRadius::same(16),
        Color32::from_rgba_unmultiplied(8, 14, 34, 160),
    );
    p.rect_stroke(
        title_rect,
        CornerRadius::same(16),
        egui::Stroke::new(1.5, Color32::from_rgba_unmultiplied(120, 175, 255, 90)),
        egui::StrokeKind::Inside,
    );
    // 标题前的小星球点
    p.circle_filled(
        pos2(title_rect.left() + 26.0, title_rect.center().y),
        9.0,
        Color32::from_rgb(74, 150, 255),
    );
    p.circle_filled(
        pos2(title_rect.left() + 23.0, title_rect.center().y - 3.0),
        3.5,
        Color32::from_rgb(150, 215, 255),
    );
    p.text(
        pos2(title_rect.left() + 46.0, title_rect.center().y),
        Align2::LEFT_CENTER,
        "3D PLANET",
        FontId::proportional(23.0),
        Color32::from_rgb(226, 238, 255),
    );

    // 右上角缩放倍率
    let zoom_rect = Rect::from_min_size(
        pos2(full.right() - 26.0 - 138.0, full.top() + 22.0),
        vec2(138.0, 50.0),
    );
    p.rect_filled(
        zoom_rect,
        CornerRadius::same(16),
        Color32::from_rgba_unmultiplied(8, 14, 34, 150),
    );
    p.rect_stroke(
        zoom_rect,
        CornerRadius::same(16),
        egui::Stroke::new(1.5, Color32::from_rgba_unmultiplied(120, 175, 255, 70)),
        egui::StrokeKind::Inside,
    );
    let scale_pct = (DEFAULT_ZOOM / zoom.max(0.1)) * 100.0;
    p.text(
        zoom_rect.center(),
        Align2::CENTER_CENTER,
        format!("Zoom {:.0}%", scale_pct),
        FontId::proportional(19.0),
        Color32::from_rgb(190, 215, 245),
    );

    // 底部操作提示
    let hint = "Drag to rotate   ·   Scroll to zoom   ·   Double-click reset   ·   Right-click exit";
    let galley = p.layout_no_wrap(
        hint.to_string(),
        FontId::proportional(18.0),
        Color32::from_rgb(210, 224, 246),
    );
    let pill = Rect::from_center_size(
        pos2(full.center().x, full.bottom() - 38.0),
        vec2(galley.size().x + 44.0, galley.size().y + 18.0),
    );
    p.rect_filled(
        pill,
        CornerRadius::same(18),
        Color32::from_rgba_unmultiplied(8, 14, 34, 150),
    );
    p.rect_stroke(
        pill,
        CornerRadius::same(18),
        egui::Stroke::new(1.5, Color32::from_rgba_unmultiplied(120, 175, 255, 70)),
        egui::StrokeKind::Inside,
    );
    p.galley(
        pos2(
            pill.center().x - galley.size().x * 0.5,
            pill.center().y - galley.size().y * 0.5,
        ),
        galley,
        Color32::from_rgb(210, 224, 246),
    );
}

fn main() -> eframe::Result {
    let on_tv = cfg!(target_arch = "aarch64")
        || std::env::var("WAYLAND_DISPLAY")
            .map(|v| v.contains("wayland-kb"))
            .unwrap_or(false)
        || std::env::var("KIDBOX_GLES2").is_ok();

    let viewport = if on_tv {
        egui::ViewportBuilder::default()
            .with_title("3D Planet")
            .with_decorations(false)
            .with_fullscreen(true)
    } else {
        egui::ViewportBuilder::default()
            .with_title("3D Planet — KidBox")
            .with_inner_size([1280.0, 720.0])
    };

    let glow_options = eframe::egui_glow::GlowConfiguration {
        shader_version: if on_tv {
            Some(eframe::egui_glow::ShaderVersion::Es100)
        } else {
            None
        },
        ..Default::default()
    };

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        depth_buffer: 24,
        glow_options,
        ..Default::default()
    };

    eframe::run_native(
        "3D Planet",
        options,
        Box::new(|cc| Ok(Box::new(PlanetApp::new(cc)))),
    )
}
