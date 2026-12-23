//! OpenGL ES 2.0（Mali-450 / Lima / GLSL ES 1.00）3D 足球场与人物渲染器。
//!
//! 优化要点：
//! - 全程仅 ~7 次 draw call，全部索引使用 `u16`（无需 OES_element_index_uint）
//! - 支持 VAO 与无 VAO 回退路径
//! - 程序化生成 2048x2048 球场草坪 + 解析抗锯齿白线（mipmap + 三线性过滤）、1024x128 滚动广告牌、256x256 五边形足球纹理
//! - 22 名多关节球员 + 角旗合并至单个动态 VBO/EBO 每帧上传一次（无看台/裁判）
//! - 动态球网波纹顶点形变、软阴影椭圆、P1 指示环、任意球/点球瞄准轨迹与日/黄昏/夜光影切换

use crate::math::{mat4_mul, Mat4, Rng, Vec3};
use crate::sim::{
    KickStyle, MatchSim, PlayerAction, TimeOfDay, BALL_RADIUS, GK_DIVE_RECOVER_DUR, GOAL_BOX_HALF_Z,
    GOAL_BOX_X, GOAL_DEPTH, GOAL_HALF_Z, GOAL_HEIGHT, PENALTY_BOX_HALF_Z, PENALTY_BOX_X,
    PENALTY_SPOT_X, PITCH_HALF_X, PITCH_HALF_Z,
};
use crate::teams::{Kit, KitPattern, PlayerRole};
use eframe::egui;
use eframe::glow::{self, HasContext};
use std::f32::consts::{PI, TAU};

#[repr(C)]
#[derive(Clone, Copy)]
struct TexVert {
    pos: [f32; 3],
    norm: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ColVert {
    pub pos: [f32; 3],
    norm: [f32; 3],
    col: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct AlphaVert {
    pos: [f32; 3],
    col: [f32; 4],
}

struct MeshBuf<V> {
    verts: Vec<V>,
    indices: Vec<u16>,
}

impl<V> MeshBuf<V> {
    fn new() -> Self {
        Self {
            verts: Vec::new(),
            indices: Vec::new(),
        }
    }

    #[allow(dead_code)]
    fn clear(&mut self) {
        self.verts.clear();
        self.indices.clear();
    }

    fn push_quad(&mut self, v0: V, v1: V, v2: V, v3: V) {
        let base = self.verts.len() as u16;
        self.verts.push(v0);
        self.verts.push(v1);
        self.verts.push(v2);
        self.verts.push(v3);
        self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

pub struct RenderSnapshot {
    pub vp: Mat4,
    pub ball_mvp: Mat4,
    pub ball_model3: [f32; 9],
    pub eye: Vec3,
    pub tod: TimeOfDay,
    pub players_verts: Vec<ColVert>,
    pub players_indices: Vec<u16>,
    pub net_verts: Vec<AlphaVert>,
    pub net_indices: Vec<u16>,
    pub alpha_verts: Vec<AlphaVert>,
    pub alpha_indices: Vec<u16>,
}

impl RenderSnapshot {
    pub fn from_sim(sim: &MatchSim, aspect: f32) -> Self {
        let vp = sim.view_proj(aspect);
        let ball_model = sim.ball.rot.mat4(sim.ball.pos, BALL_RADIUS);
        let ball_mvp = mat4_mul(vp, ball_model);
        let ball_model3 = sim.ball.rot.mat3();

        let mut pmesh = MeshBuf::new();
        pmesh.verts.reserve(10_500);
        pmesh.indices.reserve(16_000);

        // 22 名球员
        for p in &sim.players {
            if !p.active || (p.red_card && p.pos.z.abs() >= PITCH_HALF_Z + 1.4) {
                continue;
            }
            let kit = match (p.team, p.role) {
                (0, PlayerRole::Gk) => sim.home_gk_kit,
                (1, PlayerRole::Gk) => sim.away_gk_kit,
                (0, _) => sim.home_kit,
                _ => sim.away_kit,
            };
            let right_x = -p.facing.sin();
            let right_z = p.facing.cos();
            let lat_spd = p.vel.x * right_x + p.vel.z * right_z;
            let fwd_spd = p.vel.x * p.facing.cos() + p.vel.z * p.facing.sin();
            let lat_ratio = if p.vel.xz_len() > 0.15 {
                (lat_spd / (lat_spd.abs() + fwd_spd.abs() + 0.01)).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            append_player_mesh(
                &mut pmesh,
                p.pos,
                p.facing,
                &kit,
                p.skin,
                p.hair,
                p.action,
                p.action_timer,
                p.anim_phase,
                p.anim_speed,
                p.dive_dir,
                lat_ratio,
                p.lean_pitch,
                p.lean_roll,
                p.shot_windup_frac,
                p.kick_style,
                p.trap_high,
                p.trap_zone,
                p.dribble_foot,
                p.dribble_intensity,
                p.dribble_kick_timer,
                p.has_ball,
                false,
                p.role == PlayerRole::Gk,
            );
        }

        // 4 根随风飘动角旗
        let flag_wave = (sim.corner_flag_phase).sin() * 0.25;
        for sx in [-1.0f32, 1.0f32] {
            for sz in [-1.0f32, 1.0f32] {
                let fx = sx * PITCH_HALF_X;
                let fz = sz * PITCH_HALF_Z;
                add_box_col(&mut pmesh, Vec3::new(fx, 0.75, fz), Vec3::new(0.05, 1.5, 0.05), 0.0, [0.96, 0.96, 0.96]);
                add_box_col(&mut pmesh, Vec3::new(fx + 0.25, 1.35, fz + flag_wave * 0.2), Vec3::new(0.45, 0.32, 0.04), flag_wave, [0.98, 0.78, 0.10]);
            }
        }

        // 练习模式绕桩标志桶
        for &c in &sim.practice_cones {
            add_box_col(&mut pmesh, Vec3::new(c.x, 0.03, c.z), Vec3::new(0.46, 0.06, 0.46), 0.0, [0.96, 0.96, 0.96]);
            add_box_col(&mut pmesh, Vec3::new(c.x, 0.22, c.z), Vec3::new(0.28, 0.32, 0.28), 0.0, [1.0, 0.48, 0.08]);
            add_box_col(&mut pmesh, Vec3::new(c.x, 0.44, c.z), Vec3::new(0.14, 0.16, 0.14), 0.0, [1.0, 0.86, 0.22]);
        }

        // 动态球网（双门后网/顶网/侧网带涟漪）
        let mut nmesh = MeshBuf::new();
        for side in [-1.0f32, 1.0f32] {
            let side_team = if side > 0.0 { 1 } else { 0 };
            let active = sim.net_ripple_team == Some(side_team);
            let amp = if active { sim.net_ripple_amp } else { 0.0 };
            append_goal_net(&mut nmesh, side, sim.net_ripple_pos, amp, sim.net_ripple_time);
        }

        // 半透明阴影、脚下光圈、瞄准轨迹、照明光晕
        let mut amesh = MeshBuf::new();
        for p in &sim.players {
            if !p.active || (p.red_card && p.pos.z.abs() >= PITCH_HALF_Z + 1.4) {
                continue;
            }
            add_shadow_disc(&mut amesh, p.pos.x, p.pos.z, 0.56, 0.36);
        }

        // 足球投影阴影（随高度缩放变淡）
        let bh = (sim.ball.pos.y - BALL_RADIUS).max(0.0);
        let b_r = (0.34 + bh * 0.08).min(0.95);
        let b_a = (0.48 - bh * 0.055).clamp(0.10, 0.48);
        add_shadow_disc(&mut amesh, sim.ball.pos.x, sim.ball.pos.z, b_r, b_a);

        // 控球/当前操控球员光圈
        if !sim.title_demo && !sim.cfg.ai_home {
            let ap = sim.players[sim.active_home].pos;
            add_ring(&mut amesh, ap.x, ap.z, 0.68, 0.90, [1.0, 0.88, 0.22, 0.88], 16);
            if let Some(sp_idx) = sim.second_press_idx {
                let sp = sim.players[sp_idx].pos;
                add_ring(&mut amesh, sp.x, sp.z, 0.66, 0.84, [0.35, 0.95, 0.45, 0.72], 14);
            }
        }
        if let Some(preview) = sim.preview_pass_target {
            if !sim.title_demo && !sim.cfg.ai_home && sim.ball.owner == Some(sim.active_home) {
                let pp = sim.players[preview].pos;
                add_ring(&mut amesh, pp.x, pp.z, 0.62, 0.88, [0.28, 0.88, 1.0, 0.58], 14);
            }
        }
        if let Some(hint) = sim.pass_target_hint {
            if !sim.title_demo && sim.ball.owner.is_none() {
                let hp = sim.players[hint].pos;
                add_ring(&mut amesh, hp.x, hp.z, 0.72, 0.92, [0.30, 0.82, 1.0, 0.70], 14);
            }
        }
        // 射门蓄力引腿地面警示/蓄力光环（随击球时刻逼近向脚下收缩）
        if let Some(ps) = sim.pending_shot {
            let sp = sim.players[ps.shooter].pos;
            let rem = (ps.timer / ps.total.max(0.01)).clamp(0.0, 1.0);
            let outer = 0.78 + rem * 0.42;
            let inner = (outer - 0.18).max(0.45);
            add_ring(&mut amesh, sp.x, sp.z, inner, outer, [1.0, 0.56, 0.16, 0.82], 16);
        }

        // 定位球 / 点球瞄准轨迹
        if let Some(aim_pos) = sim.aim_indicator_pos {
            let start = sim.ball.pos;
            for step in 1..=8 {
                let t = step as f32 / 8.0;
                let p = start.lerp(aim_pos, t);
                let r = 0.22 + (1.0 - t) * 0.14;
                let col = [1.0, 0.92, 0.28, 0.85 - t * 0.35];
                add_ring(&mut amesh, p.x, p.z, r * 0.4, r, col, 8);
            }
            add_ring(&mut amesh, aim_pos.x, aim_pos.z, 0.45, 0.72, [1.0, 0.32, 0.22, 0.90], 14);
        }


        Self {
            vp,
            ball_mvp,
            ball_model3,
            eye: sim.camera.eye,
            tod: sim.cfg.time_of_day,
            players_verts: pmesh.verts,
            players_indices: pmesh.indices,
            net_verts: nmesh.verts,
            net_indices: nmesh.indices,
            alpha_verts: amesh.verts,
            alpha_indices: amesh.indices,
        }
    }
}

pub struct SoccerGl {
    tex_prog: glow::Program,
    tex_u_mvp: Option<glow::UniformLocation>,
    tex_u_light_dir: Option<glow::UniformLocation>,
    tex_u_light_col: Option<glow::UniformLocation>,
    tex_u_ambient: Option<glow::UniformLocation>,
    tex_u_tex: Option<glow::UniformLocation>,
    tex_u_model3: Option<glow::UniformLocation>,
    tex_locs: [u32; 3],

    col_prog: glow::Program,
    col_u_mvp: Option<glow::UniformLocation>,
    col_u_light_dir: Option<glow::UniformLocation>,
    col_u_light_col: Option<glow::UniformLocation>,
    col_u_ambient: Option<glow::UniformLocation>,
    col_locs: [u32; 3],

    alpha_prog: glow::Program,
    alpha_u_mvp: Option<glow::UniformLocation>,
    alpha_locs: [u32; 2],

    pitch_vbo: glow::Buffer,
    pitch_ebo: glow::Buffer,
    pitch_count: i32,
    pitch_tex: glow::Texture,

    ad_vbo: glow::Buffer,
    ad_ebo: glow::Buffer,
    ad_count: i32,
    ad_tex: glow::Texture,

    ball_vbo: glow::Buffer,
    ball_ebo: glow::Buffer,
    ball_count: i32,
    ball_tex: glow::Texture,

    stadium_col_vbo: glow::Buffer,
    stadium_col_ebo: glow::Buffer,
    stadium_col_count: i32,

    dyn_players_vbo: glow::Buffer,
    dyn_players_ebo: glow::Buffer,

    dyn_net_vbo: glow::Buffer,
    dyn_net_ebo: glow::Buffer,

    dyn_alpha_vbo: glow::Buffer,
    dyn_alpha_ebo: glow::Buffer,

    use_vao: bool,
    dummy_vao: Option<glow::VertexArray>,
}

impl SoccerGl {
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        let is_es = unsafe { gl.get_parameter_string(glow::VERSION) }.contains("OpenGL ES");
        let prec = if is_es {
            // GLES2 片元默认 float 精度是 mediump（fp16）：插值得到的 v_uv 只有 ~10 位有效位，
            // 采样 2048² 球场贴图时 UV 被量化成 ~2 texel 的台阶，同时导数断裂导致 mipmap LOD
            // 失效 → 白线锯齿/草地马赛克。支持 highp 的设备（Mali-450/Mesa lima 等）必须用 highp。
            "#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif\n"
        } else {
            ""
        };

        let tex_vs = r#"
attribute vec3 a_pos;
attribute vec3 a_norm;
attribute vec2 a_uv;
uniform mat4 u_mvp;
uniform mat3 u_model3;
varying vec3 v_norm;
varying vec2 v_uv;
void main() {
    v_norm = normalize(u_model3 * a_norm);
    v_uv = a_uv;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"#;
        let tex_fs = format!(
            r#"{prec}uniform sampler2D u_tex;
uniform vec3 u_light_dir;
uniform vec3 u_light_col;
uniform vec3 u_ambient;
varying vec3 v_norm;
varying vec2 v_uv;
void main() {{
    vec4 t = texture2D(u_tex, v_uv);
    float diff = max(dot(normalize(v_norm), normalize(u_light_dir)), 0.0);
    vec3 col = t.rgb * (u_ambient + u_light_col * diff);
    gl_FragColor = vec4(col, t.a);
}}
"#
        );

        let col_vs = r#"
attribute vec3 a_pos;
attribute vec3 a_norm;
attribute vec3 a_col;
uniform mat4 u_mvp;
varying vec3 v_norm;
varying vec3 v_col;
void main() {
    v_norm = normalize(a_norm);
    v_col = a_col;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"#;
        let col_fs = format!(
            r#"{prec}uniform vec3 u_light_dir;
uniform vec3 u_light_col;
uniform vec3 u_ambient;
varying vec3 v_norm;
varying vec3 v_col;
void main() {{
    vec3 n = normalize(v_norm);
    float diff = max(dot(n, normalize(u_light_dir)), 0.0);
    float hemi = 0.5 + 0.5 * n.y;
    vec3 col = v_col * (u_ambient * (0.75 + 0.35 * hemi) + u_light_col * diff * 0.92);
    gl_FragColor = vec4(col, 1.0);
}}
"#
        );

        let alpha_vs = r#"
attribute vec3 a_pos;
attribute vec4 a_col;
uniform mat4 u_mvp;
varying vec4 v_col;
void main() {
    v_col = a_col;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"#;
        let alpha_fs = format!(
            r#"{prec}varying vec4 v_col;
void main() {{
    gl_FragColor = v_col;
}}
"#
        );

        unsafe {
            let tex_prog = compile_program(gl, tex_vs, &tex_fs)?;
            let col_prog = compile_program(gl, col_vs, &col_fs)?;
            let alpha_prog = compile_program(gl, alpha_vs, &alpha_fs)?;

            let tex_locs = [
                gl.get_attrib_location(tex_prog, "a_pos").ok_or("tex a_pos")?,
                gl.get_attrib_location(tex_prog, "a_norm").ok_or("tex a_norm")?,
                gl.get_attrib_location(tex_prog, "a_uv").ok_or("tex a_uv")?,
            ];
            let col_locs = [
                gl.get_attrib_location(col_prog, "a_pos").ok_or("col a_pos")?,
                gl.get_attrib_location(col_prog, "a_norm").ok_or("col a_norm")?,
                gl.get_attrib_location(col_prog, "a_col").ok_or("col a_col")?,
            ];
            let alpha_locs = [
                gl.get_attrib_location(alpha_prog, "a_pos").ok_or("alpha a_pos")?,
                gl.get_attrib_location(alpha_prog, "a_col").ok_or("alpha a_col")?,
            ];

            // 球场：2048² 解析抗锯齿草坪/白线 + mipmap（三线性过滤），消除斜视/远景白线锯齿
            const PITCH_TEX_SIZE: usize = 2048;
            let pitch_tex = upload_tex(
                gl,
                &make_pitch_texture(PITCH_TEX_SIZE, PITCH_TEX_SIZE),
                PITCH_TEX_SIZE,
                PITCH_TEX_SIZE,
                glow::CLAMP_TO_EDGE,
                glow::CLAMP_TO_EDGE,
                true,
            )?;
            let ad_tex = upload_tex(gl, &make_adboard_texture(1024, 128), 1024, 128, glow::REPEAT, glow::CLAMP_TO_EDGE, false)?;
            let ball_tex = upload_tex(gl, &make_ball_texture(256, 256), 256, 256, glow::REPEAT, glow::CLAMP_TO_EDGE, false)?;
            let (pitch_mesh, ad_mesh, stadium_col) = build_stadium_meshes();
            let ball_mesh = build_sphere_mesh(20, 14);

            let (pitch_vbo, pitch_ebo, pitch_count) = upload_static_mesh(gl, &pitch_mesh.verts, &pitch_mesh.indices)?;
            let (ad_vbo, ad_ebo, ad_count) = upload_static_mesh(gl, &ad_mesh.verts, &ad_mesh.indices)?;
            let (ball_vbo, ball_ebo, ball_count) = upload_static_mesh(gl, &ball_mesh.verts, &ball_mesh.indices)?;
            let (stadium_col_vbo, stadium_col_ebo, stadium_col_count) =
                upload_static_mesh(gl, &stadium_col.verts, &stadium_col.indices)?;

            let dyn_players_vbo = gl.create_buffer()?;
            let dyn_players_ebo = gl.create_buffer()?;
            let dyn_net_vbo = gl.create_buffer()?;
            let dyn_net_ebo = gl.create_buffer()?;
            let dyn_alpha_vbo = gl.create_buffer()?;
            let dyn_alpha_ebo = gl.create_buffer()?;

            let use_vao = supports_vao(gl);
            let dummy_vao = if use_vao {
                gl.create_vertex_array().ok()
            } else {
                None
            };

            println!(
                "[soccer] GL 初始化成功: {} | VAO={use_vao} | 球场静态顶点={}",
                if is_es { "OpenGL ES 2.0" } else { "Desktop GL" },
                stadium_col.verts.len()
            );

            Ok(Self {
                tex_prog,
                tex_u_mvp: gl.get_uniform_location(tex_prog, "u_mvp"),
                tex_u_light_dir: gl.get_uniform_location(tex_prog, "u_light_dir"),
                tex_u_light_col: gl.get_uniform_location(tex_prog, "u_light_col"),
                tex_u_ambient: gl.get_uniform_location(tex_prog, "u_ambient"),
                tex_u_tex: gl.get_uniform_location(tex_prog, "u_tex"),
                tex_u_model3: gl.get_uniform_location(tex_prog, "u_model3"),
                tex_locs,
                col_prog,
                col_u_mvp: gl.get_uniform_location(col_prog, "u_mvp"),
                col_u_light_dir: gl.get_uniform_location(col_prog, "u_light_dir"),
                col_u_light_col: gl.get_uniform_location(col_prog, "u_light_col"),
                col_u_ambient: gl.get_uniform_location(col_prog, "u_ambient"),
                col_locs,
                alpha_prog,
                alpha_u_mvp: gl.get_uniform_location(alpha_prog, "u_mvp"),
                alpha_locs,
                pitch_vbo,
                pitch_ebo,
                pitch_count,
                pitch_tex,
                ad_vbo,
                ad_ebo,
                ad_count,
                ad_tex,
                ball_vbo,
                ball_ebo,
                ball_count,
                ball_tex,
                stadium_col_vbo,
                stadium_col_ebo,
                stadium_col_count,
                dyn_players_vbo,
                dyn_players_ebo,
                dyn_net_vbo,
                dyn_net_ebo,
                dyn_alpha_vbo,
                dyn_alpha_ebo,
                use_vao,
                dummy_vao,
            })
        }
    }

    pub fn paint(&self, gl: &glow::Context, info: &egui::PaintCallbackInfo, snap: &RenderSnapshot) {
        let vp = info.viewport_in_pixels();
        let (sky, light_dir, light_col, ambient) = match snap.tod {
            TimeOfDay::Day => (
                [0.36, 0.62, 0.90],
                [-0.38, 0.85, 0.36],
                [0.98, 0.95, 0.88],
                [0.44, 0.46, 0.50],
            ),
            TimeOfDay::Sunset => (
                [0.62, 0.36, 0.28],
                [-0.70, 0.34, 0.52],
                [1.00, 0.72, 0.48],
                [0.34, 0.28, 0.36],
            ),
            TimeOfDay::Night => (
                [0.03, 0.05, 0.12],
                [0.24, 0.90, 0.36],
                [0.94, 0.96, 1.00],
                [0.32, 0.36, 0.44],
            ),
        };
        let identity3: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        unsafe {
            gl.disable(glow::SCISSOR_TEST);
            gl.viewport(vp.left_px, vp.from_bottom_px, vp.width_px, vp.height_px);
            gl.depth_mask(true);
            gl.color_mask(true, true, true, true);
            gl.clear_color(sky[0], sky[1], sky[2], 1.0);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);

            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LEQUAL);
            gl.disable(glow::BLEND);
            gl.disable(glow::CULL_FACE);

            if self.use_vao {
                if let Some(vao) = self.dummy_vao {
                    gl.bind_vertex_array(Some(vao));
                }
            }

            // 1) 纹理着色器：草坪（含抗锯齿白线） + 广告牌 + 足球
            gl.use_program(Some(self.tex_prog));
            gl.uniform_3_f32(self.tex_u_light_dir.as_ref(), light_dir[0], light_dir[1], light_dir[2]);
            gl.uniform_3_f32(self.tex_u_light_col.as_ref(), light_col[0], light_col[1], light_col[2]);
            gl.uniform_3_f32(self.tex_u_ambient.as_ref(), ambient[0], ambient[1], ambient[2]);
            gl.uniform_1_i32(self.tex_u_tex.as_ref(), 0);
            gl.uniform_matrix_4_f32_slice(self.tex_u_mvp.as_ref(), false, &snap.vp);
            gl.uniform_matrix_3_f32_slice(self.tex_u_model3.as_ref(), false, &identity3);
            gl.active_texture(glow::TEXTURE0);

            self.draw_tex_batch(gl, self.pitch_vbo, self.pitch_ebo, self.pitch_count, self.pitch_tex);
            self.draw_tex_batch(gl, self.ad_vbo, self.ad_ebo, self.ad_count, self.ad_tex);

            // 旋转足球
            gl.uniform_matrix_4_f32_slice(self.tex_u_mvp.as_ref(), false, &snap.ball_mvp);
            gl.uniform_matrix_3_f32_slice(self.tex_u_model3.as_ref(), false, &snap.ball_model3);
            self.draw_tex_batch(gl, self.ball_vbo, self.ball_ebo, self.ball_count, self.ball_tex);

            for loc in self.tex_locs {
                gl.disable_vertex_attrib_array(loc);
            }

            // 2) 顶点色光照着色器：球门框架 + 22 名球员 + 角旗
            gl.use_program(Some(self.col_prog));
            gl.uniform_matrix_4_f32_slice(self.col_u_mvp.as_ref(), false, &snap.vp);
            gl.uniform_3_f32(self.col_u_light_dir.as_ref(), light_dir[0], light_dir[1], light_dir[2]);
            gl.uniform_3_f32(self.col_u_light_col.as_ref(), light_col[0], light_col[1], light_col[2]);
            gl.uniform_3_f32(self.col_u_ambient.as_ref(), ambient[0], ambient[1], ambient[2]);

            self.draw_col_batch(gl, self.stadium_col_vbo, self.stadium_col_ebo, self.stadium_col_count);

            if !snap.players_indices.is_empty() {
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.dyn_players_vbo));
                gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, as_bytes(&snap.players_verts), glow::STREAM_DRAW);
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.dyn_players_ebo));
                gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, as_bytes(&snap.players_indices), glow::STREAM_DRAW);
                self.draw_col_batch(gl, self.dyn_players_vbo, self.dyn_players_ebo, snap.players_indices.len() as i32);
            }

            for loc in self.col_locs {
                gl.disable_vertex_attrib_array(loc);
            }

            // 3) 半透明混合层：阴影圆盘、球网、指示环、光晕
            gl.enable(glow::BLEND);
            gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
            gl.depth_mask(false);
            gl.use_program(Some(self.alpha_prog));
            gl.uniform_matrix_4_f32_slice(self.alpha_u_mvp.as_ref(), false, &snap.vp);

            if !snap.alpha_indices.is_empty() {
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.dyn_alpha_vbo));
                gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, as_bytes(&snap.alpha_verts), glow::STREAM_DRAW);
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.dyn_alpha_ebo));
                gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, as_bytes(&snap.alpha_indices), glow::STREAM_DRAW);
                self.draw_alpha_batch(gl, self.dyn_alpha_vbo, self.dyn_alpha_ebo, snap.alpha_indices.len() as i32);
            }
            if !snap.net_indices.is_empty() {
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.dyn_net_vbo));
                gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, as_bytes(&snap.net_verts), glow::STREAM_DRAW);
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.dyn_net_ebo));
                gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, as_bytes(&snap.net_indices), glow::STREAM_DRAW);
                self.draw_alpha_batch(gl, self.dyn_net_vbo, self.dyn_net_ebo, snap.net_indices.len() as i32);
            }

            for loc in self.alpha_locs {
                gl.disable_vertex_attrib_array(loc);
            }

            // 严格恢复 GL 状态交还 egui_glow
            if self.use_vao {
                gl.bind_vertex_array(None);
            }
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.use_program(None);
            gl.disable(glow::CULL_FACE);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::BLEND);
            gl.depth_mask(true);
            let _ = snap.eye;
        }
    }

    unsafe fn draw_tex_batch(&self, gl: &glow::Context, vbo: glow::Buffer, ebo: glow::Buffer, count: i32, tex: glow::Texture) {
        let stride = std::mem::size_of::<TexVert>() as i32;
        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
        gl.enable_vertex_attrib_array(self.tex_locs[0]);
        gl.vertex_attrib_pointer_f32(self.tex_locs[0], 3, glow::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(self.tex_locs[1]);
        gl.vertex_attrib_pointer_f32(self.tex_locs[1], 3, glow::FLOAT, false, stride, 12);
        gl.enable_vertex_attrib_array(self.tex_locs[2]);
        gl.vertex_attrib_pointer_f32(self.tex_locs[2], 2, glow::FLOAT, false, stride, 24);
        gl.draw_elements(glow::TRIANGLES, count, glow::UNSIGNED_SHORT, 0);
    }

    unsafe fn draw_col_batch(&self, gl: &glow::Context, vbo: glow::Buffer, ebo: glow::Buffer, count: i32) {
        let stride = std::mem::size_of::<ColVert>() as i32;
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
        gl.enable_vertex_attrib_array(self.col_locs[0]);
        gl.vertex_attrib_pointer_f32(self.col_locs[0], 3, glow::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(self.col_locs[1]);
        gl.vertex_attrib_pointer_f32(self.col_locs[1], 3, glow::FLOAT, false, stride, 12);
        gl.enable_vertex_attrib_array(self.col_locs[2]);
        gl.vertex_attrib_pointer_f32(self.col_locs[2], 3, glow::FLOAT, false, stride, 24);
        gl.draw_elements(glow::TRIANGLES, count, glow::UNSIGNED_SHORT, 0);
    }

    unsafe fn draw_alpha_batch(&self, gl: &glow::Context, vbo: glow::Buffer, ebo: glow::Buffer, count: i32) {
        let stride = std::mem::size_of::<AlphaVert>() as i32;
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
        gl.enable_vertex_attrib_array(self.alpha_locs[0]);
        gl.vertex_attrib_pointer_f32(self.alpha_locs[0], 3, glow::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(self.alpha_locs[1]);
        gl.vertex_attrib_pointer_f32(self.alpha_locs[1], 4, glow::FLOAT, false, stride, 12);
        gl.draw_elements(glow::TRIANGLES, count, glow::UNSIGNED_SHORT, 0);
    }
}

// ============================================================================
// 16 段多关节 3D 前向运动学 (FK) 人物骨骼与生物力学动作
// ============================================================================

#[derive(Clone, Copy)]
struct Mat3 {
    // 行向量存 3 个正交基轴 (x_axis, y_axis, z_axis)，均为世界空间列向量
    c0: Vec3,
    c1: Vec3,
    c2: Vec3,
}

impl Mat3 {
    #[allow(dead_code)]
    const IDENTITY: Self = Self {
        c0: Vec3::X,
        c1: Vec3::Y,
        c2: Vec3::Z,
    };

    /// 绕 Y 轴偏航（局部 +X 对应 (cos yaw, 0, sin yaw)）。
    fn from_yaw(yaw: f32) -> Self {
        let (s, c) = yaw.sin_cos();
        Self {
            c0: Vec3::new(c, 0.0, s),
            c1: Vec3::Y,
            c2: Vec3::new(-s, 0.0, c),
        }
    }

    /// 绕局部 X 轴翻滚（侧扑倒地）。
    fn rot_x(a: f32) -> Self {
        let (s, c) = a.sin_cos();
        Self {
            c0: Vec3::X,
            c1: Vec3::new(0.0, c, s),
            c2: Vec3::new(0.0, -s, c),
        }
    }

    /// 绕局部 Y 轴扭转（肩/髋反扭转）。
    fn rot_y(a: f32) -> Self {
        let (s, c) = a.sin_cos();
        Self {
            c0: Vec3::new(c, 0.0, -s),
            c1: Vec3::Y,
            c2: Vec3::new(s, 0.0, c),
        }
    }

    /// 绕局部 Z 轴俯仰（正值 = 身体前倾 / 四肢前摆，负值 = 后仰 / 屈膝向后）。
    fn rot_z(a: f32) -> Self {
        let (s, c) = a.sin_cos();
        Self {
            c0: Vec3::new(c, s, 0.0),
            c1: Vec3::new(-s, c, 0.0),
            c2: Vec3::Z,
        }
    }

    #[inline]
    fn mul_vec(self, v: Vec3) -> Vec3 {
        self.c0.scale(v.x).add(self.c1.scale(v.y)).add(self.c2.scale(v.z))
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            c0: self.mul_vec(rhs.c0),
            c1: self.mul_vec(rhs.c1),
            c2: self.mul_vec(rhs.c2),
        }
    }
}

/// 沿骨骼方向绘制带 6 面准确法线的 3D 有向长方体（中心点 + 尺寸 + 旋转基）。
fn add_oriented_box(out: &mut MeshBuf<ColVert>, center: Vec3, size: Vec3, basis: Mat3, col: [f32; 3]) {
    let hx = size.x * 0.5;
    let hy = size.y * 0.5;
    let hz = size.z * 0.5;
    let pt = |x: f32, y: f32, z: f32| -> [f32; 3] {
        let w = center.add(basis.mul_vec(Vec3::new(x, y, z)));
        [w.x, w.y, w.z]
    };
    let n = |x: f32, y: f32, z: f32| -> [f32; 3] {
        let w = basis.mul_vec(Vec3::new(x, y, z));
        [w.x, w.y, w.z]
    };
    let p000 = pt(-hx, -hy, -hz);
    let p100 = pt(hx, -hy, -hz);
    let p101 = pt(hx, -hy, hz);
    let p001 = pt(-hx, -hy, hz);
    let p010 = pt(-hx, hy, -hz);
    let p110 = pt(hx, hy, -hz);
    let p111 = pt(hx, hy, hz);
    let p011 = pt(-hx, hy, hz);

    let v = |p: [f32; 3], nr: [f32; 3]| ColVert { pos: p, norm: nr, col };
    let nt = n(0.0, 1.0, 0.0);
    let nb = n(0.0, -1.0, 0.0);
    let nf = n(1.0, 0.0, 0.0);
    let nk = n(-1.0, 0.0, 0.0);
    let nl = n(0.0, 0.0, -1.0);
    let nr = n(0.0, 0.0, 1.0);

    out.push_quad(v(p010, nt), v(p110, nt), v(p111, nt), v(p011, nt));
    out.push_quad(v(p001, nb), v(p101, nb), v(p100, nb), v(p000, nb));
    out.push_quad(v(p100, nf), v(p101, nf), v(p111, nf), v(p110, nf));
    out.push_quad(v(p001, nk), v(p000, nk), v(p010, nk), v(p011, nk));
    out.push_quad(v(p000, nl), v(p100, nl), v(p110, nl), v(p010, nl));
    out.push_quad(v(p101, nr), v(p001, nr), v(p011, nr), v(p111, nr));
}

#[allow(clippy::too_many_arguments)]
fn append_player_mesh(
    out: &mut MeshBuf<ColVert>,
    pos: Vec3,
    facing: f32,
    kit: &Kit,
    skin: [f32; 3],
    hair: [f32; 3],
    action: PlayerAction,
    action_timer: f32,
    anim_phase: f32,
    anim_speed: f32,
    dive_dir: f32,
    lat_ratio: f32,
    lean_pitch: f32,
    lean_roll: f32,
    shot_windup_frac: f32,
    kick_style: KickStyle,
    trap_high: bool,
    trap_zone: u8,
    dribble_foot: i8,
    dribble_intensity: f32,
    dribble_kick_timer: f32,
    has_ball: bool,
    is_ref: bool,
    is_gk: bool,
) {
    let start_vert = out.verts.len();
    let run_f = (anim_speed / 6.0).clamp(0.0, 1.25);
    let s = anim_phase.sin();
    let c = anim_phase.cos();

    // 骨骼标准尺寸（总身高 ~1.82m，双段脊柱腰+胸 + 髋外展/外旋 + 肩水平旋转）
    const HIP_Y: f32 = 0.90;
    const HIP_HALF_Z: f32 = 0.125;
    const THIGH_LEN: f32 = 0.41;
    const SHIN_LEN: f32 = 0.41;
    const WAIST_LEN: f32 = 0.20;
    const CHEST_LEN: f32 = 0.30;
    const SHOULDER_HALF_Z: f32 = 0.27;
    const UPPER_ARM_LEN: f32 = 0.28;
    const FOREARM_LEN: f32 = 0.27;

    // 生物力学关节角（局部 X=前后, Y=竖直, Z=左右）
    // rot_z(正) 让向下(-Y)的肢体向前(+X)甩动；rot_z(负) 让向下(-Y)的肢体向后(-X)弯折
    // rot_z(正) 让向上(+Y)的躯干向后(-X)仰，rot_z(负) 让躯干向前(+X)倾
    // rot_x(正) 让向下(-Y)的肢体向右侧(+Z)外展；rot_y(正) 绕竖直轴外旋/转身
    #[allow(unused_assignments)]
    let (mut pelvis_y, mut body_pitch, mut body_roll, mut hip_yaw, mut spine_yaw, mut spine_pitch, mut spine_roll, mut head_pitch) =
        (HIP_Y, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    #[allow(unused_assignments)]
    let (mut hip_l, mut knee_l, mut ankle_l, mut hip_r, mut knee_r, mut ankle_r) =
        (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    #[allow(unused_assignments)]
    let (mut hip_l_roll, mut hip_r_roll, mut hip_l_yaw, mut hip_r_yaw) =
        (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    #[allow(unused_assignments)]
    let (mut sh_l_pitch, mut sh_l_roll, mut sh_l_yaw, mut elb_l, mut sh_r_pitch, mut sh_r_roll, mut sh_r_yaw, mut elb_r) =
        (0.0f32, 0.08f32, 0.0f32, 0.22f32, 0.0f32, -0.08f32, 0.0f32, 0.22f32);

    match action {
        PlayerAction::GkDiving => {
            // 修复客队门将 (facing = PI) 扑救方向反转；C型弧线脊柱、上下手错位伸展、剪刀腿贴草飞行
            let local_dive = if facing.cos() >= 0.0 {
                dive_dir
            } else {
                -dive_dir
            };
            let t = (1.0 - (action_timer / 0.68).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let (roll_mag, arm_l_p, arm_r_p, arm_spread, elb, py, hl, hr, kl, kr, c_curve) = if t < 0.22 {
                let u = t / 0.22;
                (
                    0.28 + u * 1.12,
                    1.15 + u * 1.72,
                    0.95 + u * 1.62,
                    0.34 - u * 0.20,
                    0.68 - u * 0.56,
                    0.76 - u * 0.26,
                    0.46 - u * 0.14,
                    -0.16 - u * 0.14,
                    0.72 - u * 0.42,
                    0.28 + u * 0.18,
                    0.12 + u * 0.20,
                )
            } else if t < 0.72 {
                let u = (t - 0.22) / 0.50;
                (
                    1.40,
                    2.98,
                    2.72,
                    0.12,
                    0.10,
                    0.50 + (u * PI).sin() * 0.22,
                    0.34,
                    -0.26,
                    0.26,
                    0.56,
                    0.32,
                )
            } else {
                let u = (t - 0.72) / 0.28;
                (
                    1.40 - u * 0.34,
                    2.98 - u * 1.55,
                    2.72 - u * 1.42,
                    0.12 + u * 0.16,
                    0.10 + u * 1.02,
                    0.50 - u * 0.10,
                    0.34 + u * 0.22,
                    -0.26 + u * 0.36,
                    0.26 + u * 0.72,
                    0.56 + u * 0.40,
                    0.32 - u * 0.12,
                )
            };
            pelvis_y = py;
            body_roll = local_dive * roll_mag;
            spine_roll = local_dive * c_curve;
            body_pitch = -0.14;
            spine_pitch = -0.12;
            head_pitch = 0.22;
            let lead_left = local_dive < 0.0;
            sh_l_pitch = if lead_left { arm_l_p } else { arm_r_p };
            sh_r_pitch = if lead_left { arm_r_p } else { arm_l_p };
            sh_l_roll = arm_spread + if lead_left { 0.06 } else { -0.04 };
            sh_r_roll = -arm_spread + if lead_left { 0.04 } else { -0.06 };
            sh_l_yaw = local_dive * 0.18;
            sh_r_yaw = -local_dive * 0.18;
            elb_l = if lead_left { elb } else { elb + 0.14 };
            elb_r = if lead_left { elb + 0.14 } else { elb };
            hip_l = hl;
            hip_r = hr;
            knee_l = kl;
            knee_r = kr;
            hip_l_roll = -0.10 - local_dive * 0.08;
            hip_r_roll = 0.10 - local_dive * 0.08;
            ankle_l = -0.22;
            ankle_r = -0.18;
        }
        PlayerAction::GkDiveRecover => {
            // 扑救倒地缓冲（双膝屈曲平躺于草皮之上，绝不穿地）→ 滚膝护球撑起 → 平滑站立过渡到 GkHolding
            let local_dive = if facing.cos() >= 0.0 {
                dive_dir
            } else {
                -dive_dir
            };
            let u = (1.0 - (action_timer / GK_DIVE_RECOVER_DUR).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let smooth = |x: f32| {
                let t = x.clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
            let roll_mag;
            if u < 0.34 {
                let t = smooth(u / 0.34);
                pelvis_y = lerp(0.35, 0.28, t);
                roll_mag = lerp(1.44, 1.38, t);
                body_pitch = lerp(-0.14, -0.18, t);
                spine_pitch = lerp(-0.10, -0.24, t);
                spine_roll = -local_dive * lerp(0.06, 0.22, t);
                head_pitch = lerp(0.08, 0.26, t);
                sh_l_pitch = lerp(1.65, 0.94, t);
                sh_r_pitch = lerp(1.65, 0.94, t);
                sh_l_roll = lerp(0.08, -0.20, t);
                sh_r_roll = lerp(-0.08, 0.20, t);
                sh_l_yaw = lerp(0.0, 0.24, t);
                sh_r_yaw = lerp(0.0, -0.24, t);
                elb_l = lerp(0.36, 1.42, t);
                elb_r = lerp(0.36, 1.42, t);
                hip_l = lerp(0.36, 0.72, t);
                hip_r = lerp(-0.18, 0.42, t);
                knee_l = lerp(0.36, 1.32, t);
                knee_r = lerp(0.56, 1.22, t);
                hip_l_roll = lerp(-0.08, -0.14, t);
                hip_r_roll = lerp(0.08, 0.16, t);
                ankle_l = lerp(-0.18, 0.10, t);
                ankle_r = lerp(-0.18, 0.08, t);
            } else if u < 0.68 {
                let t = smooth((u - 0.34) / 0.34);
                pelvis_y = lerp(0.28, 0.56, t);
                roll_mag = lerp(1.32, 0.28, t);
                body_pitch = lerp(-0.20, -0.68, t);
                spine_pitch = lerp(-0.26, -0.12, t);
                spine_roll = -local_dive * lerp(0.24, 0.05, t);
                head_pitch = lerp(0.28, 0.18, t);
                sh_l_pitch = lerp(0.96, 0.82, t);
                sh_r_pitch = lerp(0.96, 0.82, t);
                sh_l_roll = -0.20;
                sh_r_roll = 0.20;
                sh_l_yaw = 0.20;
                sh_r_yaw = -0.20;
                elb_l = 1.40;
                elb_r = 1.40;
                hip_l = lerp(0.68, 1.12, t);
                hip_r = lerp(0.38, 0.16, t);
                knee_l = lerp(1.28, 1.46, t);
                knee_r = lerp(1.18, 1.54, t);
                hip_l_roll = lerp(-0.14, -0.08, t);
                hip_r_roll = lerp(0.16, 0.08, t);
                ankle_l = lerp(0.10, 0.32, t);
                ankle_r = lerp(0.08, -0.40, t);
            } else {
                let t = smooth((u - 0.68) / 0.32);
                pelvis_y = lerp(0.56, HIP_Y - 0.03, t);
                roll_mag = lerp(0.28, 0.0, t);
                body_pitch = lerp(-0.68, -0.08, t);
                spine_pitch = lerp(-0.12, 0.0, t);
                spine_roll = -local_dive * lerp(0.05, 0.0, t);
                head_pitch = lerp(0.18, 0.0, t);
                sh_l_pitch = lerp(0.82, 0.56, t);
                sh_r_pitch = lerp(0.82, 0.56, t);
                sh_l_roll = -0.18;
                sh_r_roll = 0.18;
                sh_l_yaw = lerp(0.20, 0.14, t);
                sh_r_yaw = lerp(-0.20, -0.14, t);
                elb_l = 1.38;
                elb_r = 1.38;
                hip_l = lerp(1.12, 0.08, t);
                hip_r = lerp(0.16, 0.08, t);
                knee_l = lerp(1.46, 0.18, t);
                knee_r = lerp(1.54, 0.18, t);
                hip_l_roll = lerp(-0.08, -0.05, t);
                hip_r_roll = lerp(0.08, 0.05, t);
                ankle_l = lerp(0.32, 0.0, t);
                ankle_r = lerp(-0.40, 0.0, t);
            }
            body_roll = local_dive * roll_mag;
        }
        PlayerAction::Sliding => {
            pelvis_y = 0.34;
            body_pitch = 1.08; // 后仰贴地滑铲
            spine_pitch = -0.32;
            head_pitch = -0.45;
            hip_l = 1.28;
            knee_l = 0.08;
            ankle_l = -0.35;
            hip_r = 0.35;
            knee_r = 1.55;
            hip_r_roll = 0.18;
            sh_l_pitch = -0.65;
            sh_r_pitch = -0.35;
            sh_l_roll = 0.55;
            sh_r_roll = -0.55;
            elb_l = 0.45;
            elb_r = 0.72;
        }
        PlayerAction::Trapping => {
            // 三段式停球缓冲：2=胸部挺胸卸力 / 1=大腿提膝卸力 / 0=脚内侧外旋前迎后撤卸球
            let t = (1.0 - (action_timer / 0.32).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let cush = (1.0 - t).clamp(0.0, 1.0);
            let zone = if trap_zone > 0 {
                trap_zone
            } else if trap_high {
                2
            } else {
                0
            };
            if zone == 2 {
                // 胸部挺胸后仰缓冲
                pelvis_y = HIP_Y - 0.11 * cush;
                body_pitch = 0.28 * cush - 0.04;
                spine_pitch = 0.22 * cush;
                head_pitch = -0.22 * cush;
                hip_l = 0.36 * cush;
                knee_l = 0.64 * cush + 0.16;
                hip_r = 0.28 * cush;
                knee_r = 0.56 * cush + 0.16;
                hip_l_roll = -0.10 * cush;
                hip_r_roll = 0.10 * cush;
                sh_l_pitch = 0.22 * cush;
                sh_r_pitch = 0.22 * cush;
                sh_l_roll = 0.78 * cush + 0.16;
                sh_r_roll = -(0.78 * cush + 0.16);
                elb_l = 0.62;
                elb_r = 0.62;
            } else if zone == 1 {
                // 大腿高提缓冲停球
                pelvis_y = HIP_Y - 0.06 * cush;
                body_pitch = -0.06 + 0.14 * cush;
                spine_yaw = 0.22 * cush;
                hip_yaw = -0.12 * cush;
                head_pitch = 0.18 * cush;
                hip_l = 0.18 * cush;
                knee_l = 0.38 * cush + 0.14;
                hip_r = 1.24 * cush + 0.12;
                knee_r = 1.18 * cush + 0.22;
                hip_r_roll = 0.14 * cush;
                ankle_r = -0.12 * cush;
                sh_l_pitch = 0.56 * cush;
                sh_r_pitch = -0.28 * cush;
                sh_l_roll = 0.62 * cush + 0.14;
                sh_r_roll = -(0.56 * cush + 0.14);
                elb_l = 0.58;
                elb_r = 0.72;
            } else {
                // 地面脚内侧停球：支撑脚屈膝降重心，接球脚外旋打开迎球并后撤卸力
                pelvis_y = HIP_Y - 0.08 * cush;
                body_pitch = -0.10 + 0.08 * cush;
                hip_yaw = -0.20 * cush;
                spine_yaw = 0.26 * cush;
                head_pitch = 0.20 * cush;
                hip_l = 0.26 * cush;
                knee_l = 0.48 * cush + 0.16;
                hip_l_roll = -0.08 * cush;
                hip_r = 0.56 * cush + 0.08;
                knee_r = 0.48 * cush + 0.14;
                hip_r_yaw = 0.72 * cush;
                hip_r_roll = 0.24 * cush;
                ankle_r = -0.18 * cush;
                sh_l_pitch = 0.44 * cush;
                sh_r_pitch = -0.24 * cush;
                sh_l_roll = 0.52 * cush + 0.16;
                sh_r_roll = -(0.46 * cush + 0.16);
                elb_l = 0.56;
                elb_r = 0.68;
            }
        }
        PlayerAction::ShotWindup => {
            if shot_windup_frac < 0.76 {
                // 蓄力后摆拉弓：支撑脚踏实，击球腿大幅向后折叠蓄力，双臂展开维持扭转平衡
                let w = (shot_windup_frac / 0.76).clamp(0.0, 1.0);
                pelvis_y = HIP_Y - 0.06 * w;
                body_pitch = -0.10 - 0.08 * w;
                hip_yaw = -0.24 * w;
                spine_yaw = 0.52 * w;
                head_pitch = 0.16 * w;
                hip_l = 0.24 * w;
                knee_l = 0.36 * w;
                ankle_l = -0.12 * w;
                hip_r = -0.98 * w;
                knee_r = 1.52 * w;
                ankle_r = -0.40 * w;
                sh_l_pitch = 0.88 * w;
                sh_l_roll = 0.82 * w;
                elb_l = 0.42;
                sh_r_pitch = -0.52 * w;
                sh_r_roll = -0.32 * w;
                elb_r = 0.88;
                if run_f > 0.2 {
                    let rf = run_f.min(1.0);
                    body_pitch -= 0.08 * rf;
                    pelvis_y += c.abs() * 0.025 * rf;
                    hip_l += (1.0 - w * 0.65) * s * 0.42 * rf;
                }
            } else {
                // 爆发下压鞭腿至击球点
                let u = ((shot_windup_frac - 0.76) / 0.24).clamp(0.0, 1.0);
                pelvis_y = HIP_Y - 0.06 + 0.03 * u;
                body_pitch = -0.18 + 0.04 * u;
                hip_yaw = -0.24 + 0.34 * u;
                spine_yaw = 0.52 - 0.47 * u;
                head_pitch = 0.16;
                hip_l = 0.24 - 0.34 * u;
                knee_l = 0.36 - 0.10 * u;
                ankle_l = -0.12 + 0.20 * u;
                hip_r = -0.98 + 1.18 * u;
                knee_r = 1.52 - 1.24 * u;
                ankle_r = -0.40 + 0.08 * u;
                sh_l_pitch = 0.88 + 0.04 * u;
                sh_l_roll = 0.82 - 0.10 * u;
                elb_l = 0.42 + 0.10 * u;
                sh_r_pitch = -0.52 + 0.12 * u;
                sh_r_roll = -0.32;
                elb_r = 0.88 - 0.14 * u;
            }
        }
        PlayerAction::Kicking => {
            // 按 KickStyle 区分五种出脚姿态：短传/直塞脚内侧推传、长传斜身仰摆、射门爆发鞭腿、站立抢断低重心跨步
            match kick_style {
                KickStyle::Pass | KickStyle::Through => {
                    let t = (1.0 - (action_timer / 0.28).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let swing = (t * PI * 0.96).sin();
                    let extra = if kick_style == KickStyle::Through { 0.18 } else { 0.0 };
                    pelvis_y = HIP_Y - 0.05;
                    body_pitch = -0.12 - extra * 0.25 + swing * 0.08;
                    hip_yaw = -0.14 + swing * 0.18;
                    spine_yaw = 0.22 - swing * 0.30;
                    head_pitch = 0.18;
                    hip_l = 0.18 - swing * 0.12;
                    knee_l = 0.34;
                    hip_l_roll = -0.06;
                    hip_r = 0.12 + swing * (0.68 + extra);
                    knee_r = 0.28 - swing * 0.12;
                    hip_r_yaw = 0.68 * (0.4 + 0.6 * swing);
                    hip_r_roll = 0.22 * (0.3 + 0.7 * swing);
                    ankle_r = -0.16;
                    sh_l_pitch = 0.54;
                    sh_l_roll = 0.44;
                    elb_l = 0.56;
                    sh_r_pitch = -0.22 - swing * 0.18;
                    sh_r_roll = -0.30;
                    elb_r = 0.66;
                    if t > 0.56 && run_f > 0.2 {
                        let blend = ((t - 0.56) / 0.44).clamp(0.0, 1.0) * run_f.min(1.0);
                        let str_hl = s * 0.72;
                        let str_hr = -s * 0.72;
                        hip_l += (str_hl - hip_l) * blend;
                        hip_r += (str_hr - hip_r) * blend;
                        hip_r_yaw *= 1.0 - blend;
                        hip_r_roll *= 1.0 - blend;
                    }
                }
                KickStyle::LongPass => {
                    // 高球长传：斜身后仰、宽幅扫摆、高随摆跨胸、双臂大幅展开维持平衡
                    let t = (1.0 - (action_timer / 0.34).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let follow = (t * PI * 0.90).sin();
                    pelvis_y = HIP_Y - 0.04 + follow * 0.03;
                    body_pitch = 0.12 + follow * 0.22;
                    body_roll = -0.22 * follow;
                    spine_roll = -0.16 * follow;
                    hip_yaw = 0.18 + follow * 0.34;
                    spine_yaw = -0.06 - follow * 0.54;
                    head_pitch = -0.10;
                    hip_l = -0.16 - follow * 0.20;
                    knee_l = 0.30;
                    ankle_l = 0.10;
                    hip_r = 0.24 + follow * 1.12;
                    knee_r = (0.26 * (1.0 - follow) + 0.08).max(0.08);
                    hip_r_roll = 0.28 * follow;
                    hip_r_yaw = -0.24 * follow;
                    ankle_r = -0.34;
                    sh_l_pitch = 0.98;
                    sh_l_roll = 0.94;
                    elb_l = 0.44;
                    sh_r_pitch = -0.48 - follow * 0.26;
                    sh_r_roll = -0.52;
                    elb_r = 0.68;
                    if t > 0.62 && run_f > 0.2 {
                        let blend = ((t - 0.62) / 0.38).clamp(0.0, 1.0) * run_f.min(1.0);
                        hip_l += (s * 0.72 - hip_l) * blend;
                        hip_r += (-s * 0.72 - hip_r) * blend;
                        body_roll *= 1.0 - blend;
                        spine_roll *= 1.0 - blend;
                    }
                }
                KickStyle::Tackle => {
                    // 站立抢断：压低重心跨步出脚捅球
                    let t = (1.0 - (action_timer / 0.20).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let lunge = (t * PI * 0.92).sin();
                    pelvis_y = HIP_Y - 0.20 * lunge - 0.04;
                    body_pitch = -0.34 * lunge - 0.08;
                    hip_yaw = -0.18 * lunge;
                    spine_yaw = 0.24 * lunge;
                    head_pitch = 0.24 * lunge;
                    hip_l = -0.26 * lunge;
                    knee_l = 0.78 * lunge + 0.24;
                    hip_l_roll = -0.14 * lunge;
                    hip_r = 1.05 * lunge + 0.14;
                    knee_r = 0.22;
                    hip_r_roll = 0.12 * lunge;
                    ankle_r = -0.28;
                    sh_l_pitch = 0.62 * lunge;
                    sh_r_pitch = -0.38 * lunge;
                    sh_l_roll = 0.66;
                    sh_r_roll = -0.60;
                    elb_l = 0.62;
                    elb_r = 0.76;
                }
                KickStyle::Shot => {
                    // 爆发射门：高随摆与躯干反向释放
                    let t = (1.0 - (action_timer / 0.38).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let follow = (t * PI * 0.92).sin();
                    pelvis_y = HIP_Y - 0.03 + follow * 0.04;
                    body_pitch = -0.14 + follow * 0.30;
                    hip_yaw = 0.10 + follow * 0.28;
                    spine_yaw = 0.05 - follow * 0.48;
                    hip_l = -0.18 - follow * 0.14;
                    knee_l = 0.26;
                    ankle_l = 0.08;
                    hip_r = 0.22 + follow * 1.18;
                    knee_r = (0.28 * (1.0 - follow) + 0.06).max(0.06);
                    ankle_r = -0.32;
                    sh_l_pitch = 0.92;
                    sh_l_roll = 0.72;
                    elb_l = 0.52;
                    sh_r_pitch = -0.40 - follow * 0.25;
                    sh_r_roll = -0.36;
                    elb_r = 0.74;
                    let rf = run_f.min(1.0);
                    body_pitch -= 0.10 * rf;
                    if t > 0.52 && run_f > 0.2 {
                        let blend = ((t - 0.52) / 0.48).clamp(0.0, 1.0) * rf;
                        let str_hl = s * 0.72;
                        let str_hr = -s * 0.72;
                        let str_kl = ((-s).max(0.0) * 1.15 + 0.16).min(1.45);
                        let str_kr = (s.max(0.0) * 1.15 + 0.16).min(1.45);
                        hip_l += (str_hl - hip_l) * blend;
                        hip_r += (str_hr - hip_r) * blend;
                        knee_l += (str_kl - knee_l) * blend;
                        knee_r += (str_kr - knee_r) * blend;
                    }
                }
            }
        }
        PlayerAction::Jumping => {
            if is_gk {
                // 门将高空摘球起跳：双臂笔直高举过头，提膝护体
                pelvis_y = HIP_Y + 0.44;
                body_pitch = -0.14;
                spine_pitch = -0.10;
                hip_l = 0.75;
                knee_l = 1.25;
                hip_r = -0.12;
                knee_r = 0.35;
                sh_l_pitch = 2.82;
                sh_r_pitch = 2.82;
                sh_l_roll = 0.14;
                sh_r_roll = -0.14;
                elb_l = 0.16;
                elb_r = 0.16;
            } else {
                pelvis_y = HIP_Y + 0.44;
                body_pitch = -0.24;
                spine_pitch = -0.20;
                hip_l = 0.42;
                knee_l = 1.05;
                hip_r = -0.22;
                knee_r = 0.92;
                sh_l_pitch = 0.55;
                sh_r_pitch = 0.55;
                sh_l_roll = 0.62;
                sh_r_roll = -0.62;
                elb_l = 0.72;
                elb_r = 0.72;
            }
        }
        PlayerAction::Celebrating => {
            pelvis_y = HIP_Y + c.abs() * 0.10;
            body_pitch = 0.12;
            hip_l = s * 0.68;
            hip_r = -s * 0.68;
            knee_l = ((-s).max(0.0) * 1.25 + 0.18).min(1.55);
            knee_r = (s.max(0.0) * 1.25 + 0.18).min(1.55);
            sh_l_pitch = 2.15 + s * 0.25;
            sh_r_pitch = 2.15 - s * 0.25;
            sh_l_roll = 0.35;
            sh_r_roll = -0.35;
            elb_l = 0.38;
            elb_r = 0.38;
        }
        PlayerAction::GkPickup => {
            // 门将蹲地/单膝跪地双手兜球并平滑起身抱至胸前
            let u = (1.0 - (action_timer / 0.58).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let (crouch, scoop) = if u < 0.18 {
                let d = u / 0.18;
                (0.45 + 0.55 * (d * d * (3.0 - 2.0 * d)), 0.25 * d)
            } else if u < 0.44 {
                (1.0, 0.25 + 0.75 * ((u - 0.18) / 0.26))
            } else {
                let r = ((u - 0.44) / 0.56).clamp(0.0, 1.0);
                let sr = r * r * (3.0 - 2.0 * r);
                (1.0 - sr, 1.0)
            };
            pelvis_y = HIP_Y - 0.03 - 0.40 * crouch;
            body_pitch = -0.08 - 0.74 * crouch;
            head_pitch = 0.22 * crouch;
            hip_l = 0.08 + 1.10 * crouch;
            knee_l = 0.18 + 1.34 * crouch;
            ankle_l = 0.34 * crouch;
            hip_r = 0.08 + 0.04 * crouch;
            knee_r = 0.18 + 1.54 * crouch;
            ankle_r = -0.45 * crouch;
            sh_l_pitch = 0.56 + 0.32 * crouch;
            sh_r_pitch = 0.56 + 0.32 * crouch;
            sh_l_roll = -0.18 - 0.04 * crouch;
            sh_r_roll = 0.18 + 0.04 * crouch;
            let scoop_elb = 0.22 + 0.34 * scoop;
            elb_l = 1.38 * (1.0 - crouch) + scoop_elb * crouch;
            elb_r = 1.38 * (1.0 - crouch) + scoop_elb * crouch;
        }
        PlayerAction::GkHolding => {
            // 接球缓冲收胸 + 抱球迈步护球走动
            let absorb = (action_timer / 0.36).clamp(0.0, 1.0);
            let wf = (anim_speed / 2.2).clamp(0.0, 1.0);
            pelvis_y = HIP_Y - 0.03 - absorb * 0.07 + c.abs() * 0.035 * wf + s * 0.012 * (1.0 - wf);
            body_pitch = -0.08 - absorb * 0.08;
            hip_yaw = s * 0.08 * wf;
            spine_yaw = -s * 0.08 * wf;
            hip_l = 0.08 + s * 0.45 * wf;
            hip_r = 0.08 - s * 0.45 * wf;
            knee_l = 0.18 + absorb * 0.24 + (-s).max(0.0) * 0.65 * wf;
            knee_r = 0.18 + absorb * 0.24 + s.max(0.0) * 0.65 * wf;
            ankle_l = -hip_l * 0.2 + knee_l * 0.2;
            ankle_r = -hip_r * 0.2 + knee_r * 0.2;
            sh_l_pitch = 0.56 + absorb * 0.68;
            sh_r_pitch = 0.56 + absorb * 0.68;
            sh_l_roll = -0.18;
            sh_r_roll = 0.18;
            elb_l = 1.38 - absorb * 0.75;
            elb_r = 1.38 - absorb * 0.75;
        }
        PlayerAction::GkThrowing => {
            // 门将手抛球：蓄力转身引臂 → 向前甩臂出手 → 跨步随摆
            let t = (1.0 - (action_timer / 0.46).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            pelvis_y = HIP_Y - 0.05;
            body_pitch = -0.10 - t * 0.18;
            spine_yaw = 0.48 - t * 0.92;
            hip_l = 0.45 * t;
            knee_l = 0.42;
            hip_r = -0.35 * t;
            knee_r = 0.35;
            sh_r_pitch = -0.95 + t * 2.85;
            sh_r_roll = -0.35;
            elb_r = 0.65 - t * 0.42;
            sh_l_pitch = 0.75 - t * 0.85;
            sh_l_roll = 0.45;
            elb_l = 0.55;
        }
        PlayerAction::ThrowInHold => {
            // 界外球双手举球过头蓄势：错步站稳，躯干微后仰
            pelvis_y = HIP_Y - 0.03;
            body_pitch = 0.14;
            head_pitch = -0.06;
            hip_l = 0.28;
            knee_l = 0.36;
            hip_r = -0.22;
            knee_r = 0.26;
            sh_l_pitch = 2.62;
            sh_r_pitch = 2.62;
            sh_l_roll = -0.18;
            sh_r_roll = 0.18;
            elb_l = 0.72;
            elb_r = 0.72;
        }
        PlayerAction::ThrowInRelease => {
            // 界外球双手过顶鞭甩出手随摆
            let t = (1.0 - (action_timer / 0.36).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            pelvis_y = HIP_Y - 0.04;
            body_pitch = 0.20 - t * 0.48;
            hip_l = 0.36;
            knee_l = 0.48;
            hip_r = -0.32 - t * 0.15;
            knee_r = 0.30 + t * 0.22;
            sh_l_pitch = 2.80 - t * 1.95;
            sh_r_pitch = 2.80 - t * 1.95;
            sh_l_roll = -0.18;
            sh_r_roll = 0.18;
            elb_l = 0.65 - t * 0.40;
            elb_r = 0.65 - t * 0.40;
        }
        PlayerAction::Stumbled => {
            pelvis_y = HIP_Y - 0.16;
            body_pitch = -0.58;
            hip_l = 0.55;
            knee_l = 0.72;
            hip_r = -0.35;
            knee_r = 0.68;
            sh_l_pitch = 0.95;
            sh_r_pitch = 0.45;
            sh_l_roll = 0.48;
            sh_r_roll = -0.48;
            elb_l = 0.42;
            elb_r = 0.62;
        }
        PlayerAction::Feint => {
            pelvis_y = HIP_Y - 0.06;
            body_pitch = -0.22;
            hip_yaw = s * 0.24;
            hip_l = 0.35 + s * 0.25;
            knee_l = 0.55;
            hip_r = 0.35 - s * 0.25;
            knee_r = 0.55;
            sh_l_pitch = -0.25;
            sh_r_pitch = 0.35;
            sh_l_roll = 0.42;
            sh_r_roll = -0.42;
            elb_l = 0.85;
            elb_r = 0.85;
        }
        _ => {
            if is_gk && run_f < 0.06 {
                // 门将警觉半蹲待机姿态：宽距开站、深屈膝、双掌前迎张开准备扑救
                pelvis_y = HIP_Y - 0.12 + s.abs() * 0.048;
                body_pitch = -0.26;
                head_pitch = 0.20;
                hip_l = 0.36 + s * 0.06;
                hip_r = 0.36 - s * 0.06;
                hip_l_roll = -0.17;
                hip_r_roll = 0.17;
                knee_l = 0.60 + s * 0.08;
                knee_r = 0.60 - s * 0.08;
                ankle_l = -0.26;
                ankle_r = -0.26;
                sh_l_pitch = 0.66 + s * 0.14;
                sh_r_pitch = 0.66 - s * 0.14;
                sh_l_roll = 0.38;
                sh_r_roll = -0.38;
                sh_l_yaw = 0.22;
                sh_r_yaw = -0.22;
                elb_l = 1.08 + c * 0.12;
                elb_r = 1.08 - c * 0.12;
            } else if is_gk && lat_ratio.abs() > 0.45 {
                // 门将侧滑步横移守门：压低重心、宽步屈膝、双手高抬护角
                let sf = (anim_speed / 4.2).clamp(0.25, 1.15);
                pelvis_y = HIP_Y - 0.13 + c.abs() * 0.055 * sf;
                body_pitch = -0.26;
                body_roll = -lat_ratio.signum() * 0.12 * sf + lean_roll * 0.55;
                head_pitch = 0.18;
                hip_yaw = s * 0.14 * sf;
                spine_yaw = -s * 0.10 * sf;
                hip_l = 0.36 + s * 0.42 * sf;
                hip_r = 0.36 - s * 0.42 * sf;
                hip_l_roll = -0.18 - s * 0.08 * sf;
                hip_r_roll = 0.18 - s * 0.08 * sf;
                knee_l = 0.60 + (-s).max(0.0) * 0.62 * sf;
                knee_r = 0.60 + s.max(0.0) * 0.62 * sf;
                ankle_l = -0.20;
                ankle_r = -0.20;
                sh_l_pitch = 0.80 - s * 0.18 * sf;
                sh_r_pitch = 0.80 + s * 0.18 * sf;
                sh_l_roll = 0.40;
                sh_r_roll = -0.40;
                sh_l_yaw = 0.22;
                sh_r_yaw = -0.22;
                elb_l = 1.10;
                elb_r = 1.10;
            } else if run_f < 0.08 {
                // 站立待机：微屈膝放松 + 轻微呼吸起伏
                pelvis_y = HIP_Y - 0.015 + s * 0.012;
                body_pitch = -0.05;
                hip_l = 0.08;
                hip_r = 0.08;
                knee_l = 0.16;
                knee_r = 0.16;
                ankle_l = -0.08;
                ankle_r = -0.08;
                sh_l_pitch = 0.06;
                sh_r_pitch = -0.06;
                sh_l_roll = 0.14;
                sh_r_roll = -0.14;
                elb_l = 0.32;
                elb_r = 0.32;
            } else {
                // 三档步态：走路(walk) / 慢跑(jog) / 冲刺(sprint)，按速度平滑混合；
                // 加速蹬地时（惯性前倾 lean_pitch<0）切入加速跑驱动姿态，三档不再一个姿势。
                let sm = |e0: f32, e1: f32, x: f32| {
                    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                let speed_walk = 1.0 - sm(2.0, 3.2, anim_speed);
                let speed_sprint = sm(5.0, 7.2, anim_speed);
                let accel_f = (-lean_pitch).clamp(0.0, 0.24) / 0.24;
                let drive = sm(0.35, 0.85, accel_f);
                let walk_t = speed_walk * (1.0 - drive);
                let sprint_t = (speed_sprint + 0.45 * drive * (1.0 - speed_sprint)).clamp(0.0, 1.0);
                let jog_t = (1.0 - walk_t - sprint_t).clamp(0.0, 1.0);

                // 风格参数：走路直立小步小幅摆臂；慢跑中等前倾屈肘；冲刺大前倾高抬腿大摆臂
                let swing = 0.30 * walk_t + 0.64 * jog_t + 1.12 * sprint_t;
                let knee_base = 0.10 * walk_t + 0.16 * jog_t + 0.20 * sprint_t;
                let knee_lift = 0.40 * walk_t + 0.92 * jog_t + 1.32 * sprint_t;
                let knee_swing = 0.10 * walk_t + 0.24 * jog_t + 0.30 * sprint_t;
                let knee_cap = 1.20 * walk_t + 1.65 * jog_t + 1.75 * sprint_t;
                let ankle_k = 0.20 * walk_t + 0.28 * jog_t + 0.36 * sprint_t;
                let pelvis_base = -0.02 * walk_t - 0.035 * jog_t - 0.05 * sprint_t;
                let bob = 0.015 * walk_t + 0.055 * jog_t + 0.085 * sprint_t;
                let hip_yaw_a = 0.04 * walk_t + 0.12 * jog_t + 0.22 * sprint_t;
                let spine_yaw_a = 0.06 * walk_t + 0.20 * jog_t + 0.34 * sprint_t;
                let body_lean = 0.03 * walk_t + 0.12 * jog_t + 0.34 * sprint_t;
                let head_base = 0.01 * walk_t + 0.10 * jog_t + 0.22 * sprint_t;
                let arm_sw = 0.16 * walk_t + 0.55 * jog_t + 0.95 * sprint_t;
                let arm_elb_base = 0.18 * walk_t + 0.70 * jog_t + 1.15 * sprint_t;
                let arm_elb_swing = 0.05 * walk_t + 0.50 * jog_t + 0.70 * sprint_t;
                let arm_roll = 0.05 * walk_t + 0.11 * jog_t + 0.20 * sprint_t;

                pelvis_y = HIP_Y + pelvis_base + c.abs() * bob;
                body_pitch = -body_lean; // 走路近直立 → 慢跑微倾 → 冲刺大幅前倾
                hip_yaw = s * hip_yaw_a;
                spine_yaw = -s * spine_yaw_a; // 躯干与髋部反向扭转
                spine_pitch = -0.08 * sprint_t - 0.05 * drive; // 冲刺/加速时压肩含胸
                head_pitch = head_base + 0.12 * drive; // 抬头看球

                // 髋关节前后摆动 + 膝关节非对称后折（走路微屈小步，冲刺高抬腿后踢）
                hip_l = s * swing;
                hip_r = -s * swing;
                let rec_l = (-s).max(0.0);
                let rec_r = s.max(0.0);
                let knee_lift_drive = knee_lift + 0.22 * drive;
                knee_l = (knee_base + rec_l * knee_lift_drive + knee_swing * c.max(0.0)).min(knee_cap);
                knee_r = (knee_base + rec_r * knee_lift_drive + knee_swing * (-c).max(0.0)).min(knee_cap);
                ankle_l = -hip_l * 0.25 + knee_l * ankle_k;
                ankle_r = -hip_r * 0.25 + knee_r * ankle_k;

                // 手臂：走路近直臂小幅摆动 → 慢跑屈肘 → 冲刺 90°+ 屈肘猛摆（加速时幅度更大）
                let arm_drive = 1.0 + 0.15 * drive;
                sh_l_pitch = if is_gk { 0.45 - s * arm_sw * 0.65 } else { -s * arm_sw * arm_drive };
                sh_r_pitch = if is_gk { 0.45 + s * arm_sw * 0.65 } else { s * arm_sw * arm_drive };
                sh_l_roll = if is_gk { 0.28 } else { arm_roll + 0.05 * drive };
                sh_r_roll = if is_gk { -0.28 } else { -(arm_roll + 0.05 * drive) };
                elb_l = if is_gk {
                    0.96
                } else {
                    arm_elb_base + 0.10 * drive + (-s).max(0.0) * arm_elb_swing
                };
                elb_r = if is_gk {
                    0.96
                } else {
                    arm_elb_base + 0.10 * drive + s.max(0.0) * arm_elb_swing
                };

                // 惯性前倾(加速蹬地)/急停后仰/转弯向心压弯叠加
                body_pitch += lean_pitch - 0.08 * drive;
                body_roll += lean_roll;
                if lean_pitch > 0.08 && run_f > 0.12 {
                    let brake_f = ((lean_pitch - 0.08) / 0.22).clamp(0.0, 1.0);
                    pelvis_y -= 0.065 * brake_f;
                    knee_l += 0.24 * brake_f;
                    knee_r += 0.24 * brake_f;
                    sh_l_roll += 0.18 * brake_f;
                    sh_r_roll -= 0.18 * brake_f;
                }
                if !is_gk && has_ball {
                    // 控球带球：中低速沉重心近控护球，高速带球加大前倾推动爆发力
                    let fast_drib = sm(5.2, 7.2, anim_speed);
                    pelvis_y -= 0.045 * (1.0 - fast_drib) + 0.025 * fast_drib;
                    body_pitch -= 0.06 * (1.0 - fast_drib) + 0.11 * fast_drib;
                    head_pitch += 0.10 * (1.0 - fast_drib) + 0.05 * fast_drib;
                    knee_l += 0.14 * (1.0 - fast_drib);
                    knee_r += 0.14 * (1.0 - fast_drib);
                    sh_l_roll += 0.16 + 0.06 * fast_drib;
                    sh_r_roll -= 0.16 + 0.06 * fast_drib;
                }
                if !is_gk && dribble_kick_timer > 0.0 {
                    // 离散带球脚背轻挑/拨球踢击动作：按 dribble_foot 左右交替、按 dribble_intensity 缩放幅度
                    let inten = dribble_intensity.clamp(0.32, 1.0);
                    let denom = if inten > 0.8 { 0.20 } else { 0.16 };
                    let kt = (1.0 - (dribble_kick_timer / denom).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let flick = (kt * PI).sin() * inten;
                    let push_hip = 0.62 + 0.34 * inten;
                    if dribble_foot < 0 {
                        hip_l = hip_l * (1.0 - 0.68 * flick) + push_hip * flick;
                        knee_l = knee_l * (1.0 - 0.60 * flick) + 0.30 * flick;
                        ankle_l = ankle_l * (1.0 - 0.52 * flick) - 0.28 * flick;
                        hip_l_roll -= 0.10 * flick;
                        hip_l_yaw -= 0.18 * flick * (1.0 - 0.4 * inten);
                        spine_yaw += 0.20 * flick;
                    } else {
                        hip_r = hip_r * (1.0 - 0.68 * flick) + push_hip * flick;
                        knee_r = knee_r * (1.0 - 0.60 * flick) + 0.30 * flick;
                        ankle_r = ankle_r * (1.0 - 0.52 * flick) - 0.28 * flick;
                        hip_r_roll += 0.10 * flick;
                        hip_r_yaw += 0.18 * flick * (1.0 - 0.4 * inten);
                        spine_yaw -= 0.20 * flick;
                    }
                }
            }
        }
    }

    let shirt_main = kit.primary;
    let shirt_acc = match kit.pattern {
        KitPattern::Solid => kit.primary,
        _ => kit.secondary,
    };
    let shorts = kit.shorts;
    let socks = kit.socks;
    let boot = [0.09, 0.09, 0.11];
    let sleeve_col = if matches!(kit.pattern, KitPattern::Sleeves) {
        shirt_acc
    } else {
        shirt_main
    };

    // --- 根节点（骨盆）变换 ---
    let root_pos = Vec3::new(pos.x, (pos.y + pelvis_y).max(0.24), pos.z);
    let root_rot = Mat3::from_yaw(facing)
        .mul(Mat3::rot_x(body_roll))
        .mul(Mat3::rot_y(hip_yaw));

    // 1. 骨盆/球裤
    add_oriented_box(out, root_pos, Vec3::new(0.25, 0.22, 0.40), root_rot, shorts);

    // --- 双段脊柱（腰部 45% + 胸腔 55%）：消除直板躯干，呈现自然弓背/侧弯/扭转 ---
    let total_spine_pitch = body_pitch + spine_pitch;
    let waist_rot = root_rot
        .mul(Mat3::rot_y(spine_yaw * 0.45))
        .mul(Mat3::rot_x(spine_roll * 0.45))
        .mul(Mat3::rot_z(total_spine_pitch * 0.45));
    let waist_center = root_pos.add(waist_rot.mul_vec(Vec3::new(0.0, 0.08 + WAIST_LEN * 0.5, 0.0)));
    add_oriented_box(out, waist_center, Vec3::new(0.24, WAIST_LEN + 0.03, 0.39), waist_rot, shirt_main);

    let waist_top = root_pos.add(waist_rot.mul_vec(Vec3::new(0.0, 0.08 + WAIST_LEN, 0.0)));
    let spine_rot = waist_rot
        .mul(Mat3::rot_y(spine_yaw * 0.55))
        .mul(Mat3::rot_x(spine_roll * 0.55))
        .mul(Mat3::rot_z(total_spine_pitch * 0.55));
    let chest_center = waist_top.add(spine_rot.mul_vec(Vec3::new(0.0, CHEST_LEN * 0.5, 0.0)));
    // 2. 胸腔球衣
    add_oriented_box(out, chest_center, Vec3::new(0.27, CHEST_LEN + 0.02, 0.45), spine_rot, shirt_main);
    // 3. 球衣装饰条纹/胸带
    if kit.pattern != KitPattern::Solid || is_ref {
        let band_c = chest_center.add(spine_rot.mul_vec(Vec3::new(0.0, 0.03, 0.0)));
        add_oriented_box(out, band_c, Vec3::new(0.285, 0.14, 0.465), spine_rot, shirt_acc);
    }

    // --- 颈部/头部/发型 ---
    let neck_pos = waist_top.add(spine_rot.mul_vec(Vec3::new(0.0, CHEST_LEN + 0.02, 0.0)));
    let head_rot = spine_rot.mul(Mat3::rot_z(head_pitch));
    let head_center = neck_pos.add(head_rot.mul_vec(Vec3::new(0.0, 0.15, 0.0)));
    // 4. 头部
    add_oriented_box(out, head_center, Vec3::new(0.23, 0.25, 0.22), head_rot, skin);
    // 5. 发型
    let hair_center = head_center.add(head_rot.mul_vec(Vec3::new(-0.015, 0.10, 0.0)));
    add_oriented_box(out, hair_center, Vec3::new(0.245, 0.11, 0.24), head_rot, hair);

    // --- 双臂（肩 yaw/roll/pitch -> 上臂袖子 -> 肘 -> 前臂皮肤） ---
    for &(side, sp, sr, sy, elb) in &[
        (-1.0f32, sh_l_pitch, sh_l_roll, sh_l_yaw, elb_l),
        (1.0f32, sh_r_pitch, sh_r_roll, sh_r_yaw, elb_r),
    ] {
        let sh_pos = waist_top.add(spine_rot.mul_vec(Vec3::new(0.0, CHEST_LEN - 0.06, side * SHOULDER_HALF_Z)));
        let uarm_rot = spine_rot
            .mul(Mat3::rot_y(sy))
            .mul(Mat3::rot_x(sr))
            .mul(Mat3::rot_z(sp));
        let uarm_c = sh_pos.add(uarm_rot.mul_vec(Vec3::new(0.0, -UPPER_ARM_LEN * 0.5, 0.0)));
        // 6/7. 上臂袖子
        add_oriented_box(out, uarm_c, Vec3::new(0.135, UPPER_ARM_LEN, 0.135), uarm_rot, sleeve_col);

        let elb_pos = sh_pos.add(uarm_rot.mul_vec(Vec3::new(0.0, -UPPER_ARM_LEN, 0.0)));
        let farm_rot = uarm_rot.mul(Mat3::rot_z(elb));
        let farm_c = elb_pos.add(farm_rot.mul_vec(Vec3::new(0.0, -FOREARM_LEN * 0.5, 0.0)));
        // 8/9. 前臂与手
        add_oriented_box(out, farm_c, Vec3::new(0.108, FOREARM_LEN, 0.108), farm_rot, skin);
        // 门将白色手套
        if is_gk {
            let glove_c = elb_pos.add(farm_rot.mul_vec(Vec3::new(0.0, -FOREARM_LEN - 0.03, 0.0)));
            add_oriented_box(out, glove_c, Vec3::new(0.132, 0.12, 0.132), farm_rot, [0.95, 0.97, 0.99]);
        }
    }

    // --- 双腿（髋 yaw/roll/pitch -> 短裤大腿 -> 大腿皮肤/膝盖 -> 小腿球袜 -> 踝 -> 球鞋） ---
    for &(side, hip_a, h_roll, h_yaw, knee_a, ank_a) in &[
        (-1.0f32, hip_l, hip_l_roll, hip_l_yaw, knee_l, ankle_l),
        (1.0f32, hip_r, hip_r_roll, hip_r_yaw, knee_r, ankle_r),
    ] {
        let hip_pos = root_pos.add(root_rot.mul_vec(Vec3::new(0.0, -0.04, side * HIP_HALF_Z)));
        let thigh_rot = root_rot
            .mul(Mat3::rot_y(h_yaw))
            .mul(Mat3::rot_x(h_roll))
            .mul(Mat3::rot_z(hip_a));
        // 10/11. 上大腿（短裤裤管）
        let shorts_c = hip_pos.add(thigh_rot.mul_vec(Vec3::new(0.0, -THIGH_LEN * 0.28, 0.0)));
        add_oriented_box(out, shorts_c, Vec3::new(0.19, THIGH_LEN * 0.58, 0.19), thigh_rot, shorts);
        // 12/13. 下大腿与膝盖（皮肤）
        let knee_seg_c = hip_pos.add(thigh_rot.mul_vec(Vec3::new(0.0, -THIGH_LEN * 0.78, 0.0)));
        add_oriented_box(out, knee_seg_c, Vec3::new(0.155, THIGH_LEN * 0.48, 0.155), thigh_rot, skin);

        let knee_pos = hip_pos.add(thigh_rot.mul_vec(Vec3::new(0.0, -THIGH_LEN, 0.0)));
        // knee_a >= 0 向后屈膝 => rot_z(-knee_a)
        let shin_rot = thigh_rot.mul(Mat3::rot_z(-knee_a));
        // 14/15. 小腿球袜
        let shin_c = knee_pos.add(shin_rot.mul_vec(Vec3::new(0.0, -SHIN_LEN * 0.5, 0.0)));
        add_oriented_box(out, shin_c, Vec3::new(0.135, SHIN_LEN, 0.135), shin_rot, socks);

        let ankle_pos = knee_pos.add(shin_rot.mul_vec(Vec3::new(0.0, -SHIN_LEN, 0.0)));
        let foot_rot = shin_rot.mul(Mat3::rot_z(ank_a));
        // 16/17. 球鞋（鞋尖向前伸出）
        let foot_c = ankle_pos.add(foot_rot.mul_vec(Vec3::new(0.075, -0.045, 0.0)));
        add_oriented_box(out, foot_c, Vec3::new(0.26, 0.105, 0.13), foot_rot, boot);
    }

    // 精确顶点级地面防穿模解算：确保任何倒地/扑救/滑铲/出脚姿势最低点绝不嵌入草皮 (y >= 0)
    let mut min_y = f32::MAX;
    for v in &out.verts[start_vert..] {
        if v.pos[1] < min_y {
            min_y = v.pos[1];
        }
    }
    if min_y < 0.0 && min_y.is_finite() {
        let lift = -min_y;
        for v in &mut out.verts[start_vert..] {
            v.pos[1] += lift;
        }
    }
}

fn add_box_col(out: &mut MeshBuf<ColVert>, center: Vec3, size: Vec3, yaw: f32, col: [f32; 3]) {
    let hx = size.x * 0.5;
    let hy = size.y * 0.5;
    let hz = size.z * 0.5;
    let (sy, cy) = yaw.sin_cos();
    let rot = |x: f32, y: f32, z: f32| -> [f32; 3] {
        [center.x + x * cy - z * sy, center.y + y, center.z + x * sy + z * cy]
    };
    let rotn = |x: f32, y: f32, z: f32| -> [f32; 3] {
        [x * cy - z * sy, y, x * sy + z * cy]
    };

    let p000 = rot(-hx, -hy, -hz);
    let p100 = rot(hx, -hy, -hz);
    let p101 = rot(hx, -hy, hz);
    let p001 = rot(-hx, -hy, hz);
    let p010 = rot(-hx, hy, -hz);
    let p110 = rot(hx, hy, -hz);
    let p111 = rot(hx, hy, hz);
    let p011 = rot(-hx, hy, hz);

    let v = |p: [f32; 3], n: [f32; 3]| ColVert { pos: p, norm: n, col };
    let n_top = [0.0, 1.0, 0.0];
    let n_front = rotn(1.0, 0.0, 0.0);
    let n_back = rotn(-1.0, 0.0, 0.0);
    let n_left = rotn(0.0, 0.0, -1.0);
    let n_right = rotn(0.0, 0.0, 1.0);

    // 顶面 + 四侧面（底面紧贴地面无需绘制以省顶点）
    out.push_quad(v(p010, n_top), v(p110, n_top), v(p111, n_top), v(p011, n_top));
    out.push_quad(v(p100, n_front), v(p101, n_front), v(p111, n_front), v(p110, n_front));
    out.push_quad(v(p001, n_back), v(p000, n_back), v(p010, n_back), v(p011, n_back));
    out.push_quad(v(p000, n_left), v(p100, n_left), v(p110, n_left), v(p010, n_left));
    out.push_quad(v(p101, n_right), v(p001, n_right), v(p011, n_right), v(p111, n_right));
}

fn append_goal_net(out: &mut MeshBuf<AlphaVert>, side: f32, ripple_pos: Vec3, ripple_amp: f32, ripple_t: f32) {
    let gx = side * PITCH_HALF_X;
    let bx = side * (PITCH_HALF_X + GOAL_DEPTH);
    let net_col = [0.94, 0.96, 0.98, 0.42];
    let seg_z = 12;
    let seg_y = 6;
    let displace = |x: f32, y: f32, z: f32| -> [f32; 3] {
        if ripple_amp < 0.005 {
            return [x, y, z];
        }
        let d = ((x - ripple_pos.x).powi(2) + (y - ripple_pos.y).powi(2) + (z - ripple_pos.z).powi(2)).sqrt();
        let wave = (d * 2.2 - ripple_t * 16.0).sin() * (-d * 0.42).exp() * ripple_amp;
        [x + side * wave * 0.55, y + wave * 0.14, z]
    };

    // 后网网格线（细条）
    let thick = 0.032;
    for iz in 0..=seg_z {
        let z = -GOAL_HALF_Z + (iz as f32 / seg_z as f32) * GOAL_HALF_Z * 2.0;
        let p0 = displace(bx, 0.0, z - thick);
        let p1 = displace(bx, 0.0, z + thick);
        let p2 = displace(bx, GOAL_HEIGHT, z + thick);
        let p3 = displace(bx, GOAL_HEIGHT, z - thick);
        out.push_quad(
            AlphaVert { pos: p0, col: net_col },
            AlphaVert { pos: p1, col: net_col },
            AlphaVert { pos: p2, col: net_col },
            AlphaVert { pos: p3, col: net_col },
        );
    }
    for iy in 0..=seg_y {
        let y = (iy as f32 / seg_y as f32) * GOAL_HEIGHT;
        let p0 = displace(bx, y - thick, -GOAL_HALF_Z);
        let p1 = displace(bx, y - thick, GOAL_HALF_Z);
        let p2 = displace(bx, y + thick, GOAL_HALF_Z);
        let p3 = displace(bx, y + thick, -GOAL_HALF_Z);
        out.push_quad(
            AlphaVert { pos: p0, col: net_col },
            AlphaVert { pos: p1, col: net_col },
            AlphaVert { pos: p2, col: net_col },
            AlphaVert { pos: p3, col: net_col },
        );
    }
    // 两侧网 + 顶网半透明底面
    let sheen = [0.92, 0.96, 1.0, 0.13];
    out.push_quad(
        AlphaVert { pos: [gx, 0.0, -GOAL_HALF_Z], col: sheen },
        AlphaVert { pos: [bx, 0.0, -GOAL_HALF_Z], col: sheen },
        AlphaVert { pos: [bx, GOAL_HEIGHT, -GOAL_HALF_Z], col: sheen },
        AlphaVert { pos: [gx, GOAL_HEIGHT, -GOAL_HALF_Z], col: sheen },
    );
    out.push_quad(
        AlphaVert { pos: [gx, 0.0, GOAL_HALF_Z], col: sheen },
        AlphaVert { pos: [bx, 0.0, GOAL_HALF_Z], col: sheen },
        AlphaVert { pos: [bx, GOAL_HEIGHT, GOAL_HALF_Z], col: sheen },
        AlphaVert { pos: [gx, GOAL_HEIGHT, GOAL_HALF_Z], col: sheen },
    );
    out.push_quad(
        AlphaVert { pos: [gx, GOAL_HEIGHT, -GOAL_HALF_Z], col: sheen },
        AlphaVert { pos: [bx, GOAL_HEIGHT, -GOAL_HALF_Z], col: sheen },
        AlphaVert { pos: [bx, GOAL_HEIGHT, GOAL_HALF_Z], col: sheen },
        AlphaVert { pos: [gx, GOAL_HEIGHT, GOAL_HALF_Z], col: sheen },
    );
}

fn add_shadow_disc(out: &mut MeshBuf<AlphaVert>, cx: f32, cz: f32, r: f32, alpha: f32) {
    let segs = 10;
    let base = out.verts.len() as u16;
    out.verts.push(AlphaVert {
        pos: [cx, 0.02, cz],
        col: [0.02, 0.05, 0.02, alpha],
    });
    for i in 0..=segs {
        let a = i as f32 / segs as f32 * TAU;
        out.verts.push(AlphaVert {
            pos: [cx + a.cos() * r, 0.02, cz + a.sin() * r * 0.85],
            col: [0.02, 0.05, 0.02, 0.0],
        });
    }
    for i in 1..=segs {
        out.indices.extend_from_slice(&[base, base + i as u16, base + (i + 1) as u16]);
    }
}

fn add_ring(out: &mut MeshBuf<AlphaVert>, cx: f32, cz: f32, r_in: f32, r_out: f32, col: [f32; 4], segs: usize) {
    let base = out.verts.len() as u16;
    for i in 0..=segs {
        let a = i as f32 / segs as f32 * TAU;
        let (sa, ca) = a.sin_cos();
        out.verts.push(AlphaVert {
            pos: [cx + ca * r_in, 0.04, cz + sa * r_in],
            col,
        });
        out.verts.push(AlphaVert {
            pos: [cx + ca * r_out, 0.04, cz + sa * r_out],
            col,
        });
    }
    for i in 0..segs {
        let k = base + (i * 2) as u16;
        out.indices.extend_from_slice(&[k, k + 1, k + 3, k, k + 3, k + 2]);
    }
}


// ============================================================================
// 静态体育场几何
// ============================================================================

fn build_stadium_meshes() -> (MeshBuf<TexVert>, MeshBuf<TexVert>, MeshBuf<ColVert>) {
    // 1) 草坪 (含四周缓冲草皮)
    let mut pitch = MeshBuf::new();
    let ox = PITCH_HALF_X + 6.5;
    let oz = PITCH_HALF_Z + 5.5;
    pitch.push_quad(
        TexVert { pos: [-ox, 0.0, -oz], norm: [0.0, 1.0, 0.0], uv: [0.0, 0.0] },
        TexVert { pos: [ox, 0.0, -oz], norm: [0.0, 1.0, 0.0], uv: [1.0, 0.0] },
        TexVert { pos: [ox, 0.0, oz], norm: [0.0, 1.0, 0.0], uv: [1.0, 1.0] },
        TexVert { pos: [-ox, 0.0, oz], norm: [0.0, 1.0, 0.0], uv: [0.0, 1.0] },
    );

    // 2) 场边赞助商广告牌
    let mut ads = MeshBuf::new();
    let ax = ox + 0.8;
    let az = oz + 0.8;
    let ah = 1.25;
    let add_ad = |m: &mut MeshBuf<TexVert>, p0: [f32; 3], p1: [f32; 3], n: [f32; 3], rep: f32| {
        m.push_quad(
            TexVert { pos: p0, norm: n, uv: [0.0, 1.0] },
            TexVert { pos: p1, norm: n, uv: [rep, 1.0] },
            TexVert { pos: [p1[0], ah, p1[2]], norm: n, uv: [rep, 0.0] },
            TexVert { pos: [p0[0], ah, p0[2]], norm: n, uv: [0.0, 0.0] },
        );
    };
    add_ad(&mut ads, [-ax, 0.0, -az], [ax, 0.0, -az], [0.0, 0.2, 1.0], 3.0);
    add_ad(&mut ads, [ax, 0.0, az], [-ax, 0.0, az], [0.0, 0.2, -1.0], 3.0);
    add_ad(&mut ads, [-ax, 0.0, az], [-ax, 0.0, -az], [1.0, 0.2, 0.0], 2.0);
    add_ad(&mut ads, [ax, 0.0, -az], [ax, 0.0, az], [-1.0, 0.2, 0.0], 2.0);

    // 3) 静态纯色几何：场外地面 + 双球门框架（看台/雨棚/泛光灯塔已移除）
    let mut scol = MeshBuf::new();
    let track_col = [0.22, 0.24, 0.28];
    let n_up = [0.0, 1.0, 0.0];
    let gx_ground = ox + 28.0;
    let gz_ground = oz + 28.0;
    scol.push_quad(
        ColVert { pos: [-gx_ground, -0.08, -gz_ground], norm: n_up, col: track_col },
        ColVert { pos: [gx_ground, -0.08, -gz_ground], norm: n_up, col: track_col },
        ColVert { pos: [gx_ground, -0.08, gz_ground], norm: n_up, col: track_col },
        ColVert { pos: [-gx_ground, -0.08, gz_ground], norm: n_up, col: track_col },
    );

    // 两侧球门白色金属框架
    let white = [0.96, 0.97, 0.98];
    for side in [-1.0f32, 1.0f32] {
        let gx = side * PITCH_HALF_X;
        let bx = side * (PITCH_HALF_X + GOAL_DEPTH);
        // 左右门柱
        add_box_col(&mut scol, Vec3::new(gx, GOAL_HEIGHT * 0.5, -GOAL_HALF_Z), Vec3::new(0.16, GOAL_HEIGHT, 0.16), 0.0, white);
        add_box_col(&mut scol, Vec3::new(gx, GOAL_HEIGHT * 0.5, GOAL_HALF_Z), Vec3::new(0.16, GOAL_HEIGHT, 0.16), 0.0, white);
        // 横梁
        add_box_col(&mut scol, Vec3::new(gx, GOAL_HEIGHT, 0.0), Vec3::new(0.16, 0.16, GOAL_HALF_Z * 2.0 + 0.16), 0.0, white);
        // 后支架
        add_box_col(&mut scol, Vec3::new(bx, GOAL_HEIGHT * 0.5, -GOAL_HALF_Z), Vec3::new(0.10, GOAL_HEIGHT, 0.10), 0.0, white);
        add_box_col(&mut scol, Vec3::new(bx, GOAL_HEIGHT * 0.5, GOAL_HALF_Z), Vec3::new(0.10, GOAL_HEIGHT, 0.10), 0.0, white);
        add_box_col(&mut scol, Vec3::new((gx + bx) * 0.5, GOAL_HEIGHT, -GOAL_HALF_Z), Vec3::new(GOAL_DEPTH, 0.09, 0.09), 0.0, white);
        add_box_col(&mut scol, Vec3::new((gx + bx) * 0.5, GOAL_HEIGHT, GOAL_HALF_Z), Vec3::new(GOAL_DEPTH, 0.09, 0.09), 0.0, white);
        add_box_col(&mut scol, Vec3::new(bx, 0.06, 0.0), Vec3::new(0.10, 0.10, GOAL_HALF_Z * 2.0), 0.0, white);
    }

    (pitch, ads, scol)
}

fn build_sphere_mesh(lon_seg: usize, lat_seg: usize) -> MeshBuf<TexVert> {
    let mut mesh = MeshBuf::new();
    for iy in 0..=lat_seg {
        let v = iy as f32 / lat_seg as f32;
        let lat = (0.5 - v) * PI;
        let (slat, clat) = lat.sin_cos();
        for ix in 0..=lon_seg {
            let u = ix as f32 / lon_seg as f32;
            let lon = (u - 0.5) * TAU;
            let (slon, clon) = lon.sin_cos();
            let x = clat * clon;
            let y = slat;
            let z = clat * slon;
            mesh.verts.push(TexVert {
                pos: [x, y, z],
                norm: [x, y, z],
                uv: [u, v],
            });
        }
    }
    let ring = lon_seg + 1;
    for iy in 0..lat_seg {
        for ix in 0..lon_seg {
            let a = (iy * ring + ix) as u16;
            let b = ((iy + 1) * ring + ix) as u16;
            mesh.indices.extend_from_slice(&[a, a + 1, b, b, a + 1, b + 1]);
        }
    }
    mesh
}

// ============================================================================
// 程序化纹理生成
// ============================================================================

/// 球场白线到像素中心的带符号距离（米；负数=在线内）。
///
/// 利用球场的双轴对称性折叠到第一象限 `(ax=|wx|, az=|wz|)`，把边线/底线/中线/中圈、
/// 大禁区/小禁区/点球点/罚球弧与四角角球弧合并成一个解析 SDF：
/// 纹理生成时据此按像素足迹做覆盖率抗锯齿（`coverage = clamp(0.5 - d/px, 0, 1)`），
/// 再配合 mipmap + 三线性过滤，从根源消除逐像素阈值写白线的阶梯锯齿。
fn pitch_line_sdf(wx: f32, wz: f32, lw: f32) -> f32 {
    let ax = wx.abs();
    let az = wz.abs();
    let hx = PITCH_HALF_X;
    let hz = PITCH_HALF_Z;
    let mut d = 1.0e6f32;

    // 边线 x=±hx 与底线 z=±hz（含角部圆角外扩）
    if az <= hz + lw {
        d = d.min((ax - hx).abs() - lw);
    }
    if ax <= hx + lw {
        d = d.min((az - hz).abs() - lw);
    }
    // 中线 x=0
    if az <= hz + lw {
        d = d.min(ax - lw);
    }
    // 中圈（半径 9.15m）与中点实心圆点
    let rc = (ax * ax + az * az).sqrt();
    if rc < 9.15 + lw + 0.5 {
        d = d.min((rc - 9.15).abs() - lw);
    }
    if rc < 0.38 + 0.4 {
        d = d.min(rc - 0.38);
    }

    // 大禁区（前沿 x=±(hx-PENALTY_BOX_X)，两侧线 z=±PENALTY_BOX_HALF_Z 直至底线）
    let pbx = hx - PENALTY_BOX_X;
    let pbz = PENALTY_BOX_HALF_Z;
    if ax >= pbx - lw && ax <= hx + lw && az <= pbz + lw {
        d = d.min((ax - pbx).abs() - lw);
        if ax >= pbx - lw {
            d = d.min((az - pbz).abs() - lw);
        }
    }
    // 小禁区（球门区）
    let gbx = hx - GOAL_BOX_X;
    let gbz = GOAL_BOX_HALF_Z;
    if ax >= gbx - lw && ax <= hx + lw && az <= gbz + lw {
        d = d.min((ax - gbx).abs() - lw);
        if ax >= gbx - lw {
            d = d.min((az - gbz).abs() - lw);
        }
    }
    // 点球点与罚球弧（弧只在禁区外 ax < pbx 的部分）
    let psx = PENALTY_SPOT_X;
    let dx_ps = ax - psx;
    if dx_ps.abs() <= 9.15 + lw && az <= 9.15 + lw {
        let rps = (dx_ps * dx_ps + az * az).sqrt();
        if ax < pbx {
            d = d.min((rps - 9.15).abs() - lw);
        }
        if rps < 0.30 + 0.4 {
            d = d.min(rps - 0.30);
        }
    }
    // 四角角球弧（半径 1.2m，仅场内四分之一圆）
    if ax <= hx && az <= hz && ax >= hx - 1.2 - lw && az >= hz - 1.2 - lw {
        let cdx = ax - hx;
        let cdz = az - hz;
        let crc = (cdx * cdx + cdz * cdz).sqrt();
        d = d.min((crc - 1.2).abs() - lw);
    }
    d
}

/// 球场白线半宽（米）：原 0.17m 的 1/4（线宽 8.5cm）。
const PITCH_LINE_HALF_W: f32 = 0.17 * 0.25;

fn make_pitch_texture(w: usize, h: usize) -> Vec<u8> {
    let mut data = vec![0u8; w * h * 4];
    let ox = PITCH_HALF_X + 6.5;
    let oz = PITCH_HALF_Z + 5.5;
    let mut rng = Rng::new(0x2002_F007);
    // 白线半宽（米）与纹理像素平均世界足迹（用于亚像素解析抗锯齿）
    let lw = PITCH_LINE_HALF_W;
    let px = (2.0 * ox / w as f32 + 2.0 * oz / h as f32) * 0.5;

    for y in 0..h {
        let wz = ((y as f32 + 0.5) / h as f32 * 2.0 - 1.0) * oz;
        for x in 0..w {
            let wx = ((x as f32 + 0.5) / w as f32 * 2.0 - 1.0) * ox;

            // 草坪修剪宽条纹 + 细腻颗粒噪点
            let stripe_x = ((wx + 60.0) / 5.25).floor() as i32;
            let stripe = if stripe_x % 2 == 0 { 1.0f32 } else { 0.0f32 };
            let noise = (rng.f32() - 0.5) * 0.045;
            let mut r = 0.09 + stripe * 0.032 + noise;
            let mut g = 0.37 + stripe * 0.095 + noise * 1.1;
            let mut b = 0.11 + stripe * 0.025 + noise * 0.7;

            // 门前略微磨损的土黄草色
            let d_gm = ((wx.abs() - (PITCH_HALF_X - 2.0)).powi(2) + wz.powi(2)).sqrt();
            if d_gm < 6.0 && wx.abs() < PITCH_HALF_X + 0.5 {
                let wear = ((6.0 - d_gm) / 6.0).powi(2) * 0.25;
                r = r * (1.0 - wear) + 0.34 * wear;
                g = g * (1.0 - wear) + 0.36 * wear;
                b = b * (1.0 - wear) + 0.16 * wear;
            }

            // 场外草皮略深（先压暗草皮，再叠加白线，白线不受压暗影响）
            if wx.abs() > PITCH_HALF_X + 1.0 || wz.abs() > PITCH_HALF_Z + 1.0 {
                r *= 0.80;
                g *= 0.82;
                b *= 0.80;
            }

            // 解析抗锯齿白线：按带符号距离的像素覆盖率混合（边缘平滑过渡，无阶梯硬边）
            let sdf = pitch_line_sdf(wx, wz, lw);
            let cov = if sdf < px * 0.5 {
                (0.5 - sdf / px).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if cov > 0.0 {
                r = r * (1.0 - cov) + 0.94 * cov;
                g = g * (1.0 - cov) + 0.95 * cov;
                b = b * (1.0 - cov) + 0.93 * cov;
            }

            let idx = (y * w + x) * 4;
            data[idx] = (r.clamp(0.0, 1.0) * 255.0) as u8;
            data[idx + 1] = (g.clamp(0.0, 1.0) * 255.0) as u8;
            data[idx + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
            data[idx + 3] = 255;
        }
    }
    data
}

fn make_adboard_texture(w: usize, h: usize) -> Vec<u8> {
    let mut data = vec![0u8; w * h * 4];
    let panels: [([u8; 3], [u8; 3]); 5] = [
        ([18, 46, 118], [250, 212, 48]),
        ([178, 22, 34], [250, 250, 252]),
        ([20, 92, 48], [244, 248, 232]),
        ([232, 162, 18], [18, 24, 38]),
        ([28, 34, 48], [76, 182, 255]),
    ];
    for y in 0..h {
        for x in 0..w {
            let pid = (x * panels.len()) / w;
            let (bg, fg) = panels[pid.min(panels.len() - 1)];
            let px = x % (w / panels.len());
            let pw = w / panels.len();
            let border = y < 8 || y > h - 9 || px < 5 || px > pw - 6;
            let stripe = (y > h / 2 - 14 && y < h / 2 + 14) && ((px / 18) % 2 == 0) && px > 18 && px < pw - 18;
            let c = if border || stripe { fg } else { bg };
            let idx = (y * w + x) * 4;
            data[idx] = c[0];
            data[idx + 1] = c[1];
            data[idx + 2] = c[2];
            data[idx + 3] = 255;
        }
    }
    data
}

fn make_ball_texture(w: usize, h: usize) -> Vec<u8> {
    let mut data = vec![0u8; w * h * 4];
    let phi = (1.0 + 5.0f32.sqrt()) * 0.5;
    let raw: [[f32; 3]; 12] = [
        [0.0, 1.0, phi], [0.0, -1.0, phi], [0.0, 1.0, -phi], [0.0, -1.0, -phi],
        [1.0, phi, 0.0], [-1.0, phi, 0.0], [1.0, -phi, 0.0], [-1.0, -phi, 0.0],
        [phi, 0.0, 1.0], [-phi, 0.0, 1.0], [phi, 0.0, -1.0], [-phi, 0.0, -1.0],
    ];
    let pents: Vec<[f32; 3]> = raw
        .iter()
        .map(|d| {
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            [d[0] / l, d[1] / l, d[2] / l]
        })
        .collect();

    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let lat = (0.5 - v) * PI;
        let (slat, clat) = lat.sin_cos();
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let lon = (u - 0.5) * TAU;
            let (slon, clon) = lon.sin_cos();
            let dir = [clat * clon, slat, clat * slon];
            let max_d = pents
                .iter()
                .map(|p| dir[0] * p[0] + dir[1] * p[1] + dir[2] * p[2])
                .fold(-1.0f32, f32::max);
            let is_black = max_d > 0.86;
            let c = if is_black { 24u8 } else { 242u8 };
            let idx = (y * w + x) * 4;
            data[idx] = c;
            data[idx + 1] = c;
            data[idx + 2] = if is_black { 28 } else { 246 };
            data[idx + 3] = 255;
        }
    }
    data
}

// ============================================================================
// GL 辅助函数
// ============================================================================

fn as_bytes<T>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

unsafe fn upload_static_mesh<V>(
    gl: &glow::Context,
    verts: &[V],
    indices: &[u16],
) -> Result<(glow::Buffer, glow::Buffer, i32), String> {
    let vbo = gl.create_buffer()?;
    gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
    gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, as_bytes(verts), glow::STATIC_DRAW);
    let ebo = gl.create_buffer()?;
    gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
    gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, as_bytes(indices), glow::STATIC_DRAW);
    gl.bind_buffer(glow::ARRAY_BUFFER, None);
    gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
    Ok((vbo, ebo, indices.len() as i32))
}

unsafe fn upload_tex(
    gl: &glow::Context,
    pixels: &[u8],
    w: usize,
    h: usize,
    wrap_s: u32,
    wrap_t: u32,
    mipmap: bool,
) -> Result<glow::Texture, String> {
    let tex = gl.create_texture()?;
    gl.bind_texture(glow::TEXTURE_2D, Some(tex));
    let min_filter = if mipmap {
        glow::LINEAR_MIPMAP_LINEAR
    } else {
        glow::LINEAR
    };
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, min_filter as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, wrap_s as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, wrap_t as i32);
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
    if mipmap {
        gl.generate_mipmap(glow::TEXTURE_2D);
        // 斜视角下各向异性过滤可进一步保住白线锐度（Mali-450 等不支持时自动跳过）
        let has_aniso = gl
            .supported_extensions()
            .iter()
            .any(|e| e.contains("texture_filter_anisotropic"));
        if has_aniso {
            let max_aniso = gl.get_parameter_f32(glow::MAX_TEXTURE_MAX_ANISOTROPY_EXT).max(1.0);
            gl.tex_parameter_f32(glow::TEXTURE_2D, glow::TEXTURE_MAX_ANISOTROPY_EXT, max_aniso.min(8.0));
        }
    }
    gl.bind_texture(glow::TEXTURE_2D, None);
    Ok(tex)
}

unsafe fn compile_program(gl: &glow::Context, vert: &str, frag: &str) -> Result<glow::Program, String> {
    let vs = gl.create_shader(glow::VERTEX_SHADER)?;
    gl.shader_source(vs, vert);
    gl.compile_shader(vs);
    if !gl.get_shader_compile_status(vs) {
        let log = gl.get_shader_info_log(vs);
        gl.delete_shader(vs);
        return Err(format!("vs compile failed: {log}"));
    }
    let fs = gl.create_shader(glow::FRAGMENT_SHADER)?;
    gl.shader_source(fs, frag);
    gl.compile_shader(fs);
    if !gl.get_shader_compile_status(fs) {
        let log = gl.get_shader_info_log(fs);
        gl.delete_shader(vs);
        gl.delete_shader(fs);
        return Err(format!("fs compile failed: {log}"));
    }
    let prog = gl.create_program()?;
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
        return Err(format!("link failed: {log}"));
    }
    Ok(prog)
}

fn supports_vao(gl: &glow::Context) -> bool {
    let version = unsafe { gl.get_parameter_string(glow::VERSION) };
    if version.contains("OpenGL ES") {
        if version.contains("2.0") {
            let exts = gl.supported_extensions();
            exts.iter().any(|e| e == "GL_OES_vertex_array_object" || e == "OES_vertex_array_object")
        } else {
            true
        }
    } else if version.starts_with('2') {
        let exts = gl.supported_extensions();
        exts.iter().any(|e| e == "GL_ARB_vertex_array_object" || e == "ARB_vertex_array_object")
    } else {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_white_lines_are_analytically_antialiased() {
        let lw = PITCH_LINE_HALF_W;
        // SDF 几何保持：中线/边线/禁区线/点球点与罚球弧在线内为负、空地远离
        assert!(pitch_line_sdf(0.0, 12.0, lw) < -0.03, "中线内部应在线内 SDF<0");
        assert!(pitch_line_sdf(PITCH_HALF_X, 0.0, lw) < -0.03, "边线内部应在线内");
        assert!(
            pitch_line_sdf(PITCH_HALF_X - PENALTY_BOX_X, 5.0, lw) < -0.03,
            "大禁区前沿应在线内"
        );
        assert!(
            pitch_line_sdf(PENALTY_SPOT_X, 0.0, lw) < -0.2,
            "点球点实心点应在线内"
        );
        let arc_x = PENALTY_SPOT_X - 9.15;
        assert!(
            (pitch_line_sdf(arc_x, 0.0, lw) + lw).abs() < 1e-3,
            "罚球弧中心线 SDF 应等于 -lw"
        );
        assert!(pitch_line_sdf(10.0, 10.0, lw) > 5.0, "空地应远离所有白线");

        // 2048² 贴图（与实际 PITCH_TEX_SIZE 一致）沿中线与边线扫描
        let w = 2048usize;
        let tex = make_pitch_texture(w, w);
        let ox = PITCH_HALF_X + 6.5;
        let oz = PITCH_HALF_Z + 5.5;
        let wz_target = 12.0f32;
        let y = (((wz_target + oz) / (2.0 * oz) * w as f32) as usize).clamp(0, w - 1);
        let mut white_px = 0;
        let mut blend_px = 0;
        for x in 0..w {
            let wx = ((x as f32 + 0.5) / w as f32 * 2.0 - 1.0) * ox;
            if wx.abs() > 0.7 {
                continue;
            }
            let idx = (y * w + x) * 4;
            let (r, g, b) = (tex[idx] as i32, tex[idx + 1] as i32, tex[idx + 2] as i32);
            if r > 180 && g > 195 && b > 180 {
                white_px += 1;
            }
            if b > 75 && b < 225 && r > 90 && g > 100 {
                blend_px += 1;
            }
        }
        assert!(
            (1..=3).contains(&white_px),
            "1/4 细中线线芯应为 1..=3 像素: white={white_px}"
        );
        assert!(
            blend_px >= 1,
            "白线边缘应有抗锯齿过渡像素（非二值硬边）: blend={blend_px} white={white_px}"
        );

        let wx_side = 10.0f32;
        let sx = (((wx_side + ox) / (2.0 * ox) * w as f32) as usize).clamp(0, w - 1);
        let mut side_white_px = 0;
        let mut side_blend_px = 0;
        for sy in 0..w {
            let wz = ((sy as f32 + 0.5) / w as f32 * 2.0 - 1.0) * oz;
            if (wz - PITCH_HALF_Z).abs() > 0.7 {
                continue;
            }
            let idx = (sy * w + sx) * 4;
            let (r, g, b) = (tex[idx] as i32, tex[idx + 1] as i32, tex[idx + 2] as i32);
            if r > 220 && g > 220 && b > 215 {
                side_white_px += 1;
            } else if b > 75 && b < 220 && r > 90 && g > 100 {
                side_blend_px += 1;
            }
        }
        assert!(
            side_white_px >= 1,
            "边线线芯应有亮白像素: side_white={side_white_px}"
        );
        assert!(
            side_blend_px >= 1,
            "边线边缘应有抗锯齿过渡像素: side_blend={side_blend_px} side_white={side_white_px}"
        );
    }
    #[test]
    fn walk_jog_sprint_and_accel_produce_distinct_poses() {
        let kit = Kit {
            primary: [0.8, 0.1, 0.1],
            secondary: [1.0, 1.0, 1.0],
            shorts: [0.1, 0.1, 0.2],
            socks: [0.8, 0.1, 0.1],
            pattern: KitPattern::Solid,
        };
        let pose = |speed: f32, lean_pitch: f32| -> (f32, f32, f32, f32, f32) {
            let mut m = MeshBuf::<ColVert>::new();
            append_player_mesh(
                &mut m,
                Vec3::ZERO,
                0.0,
                &kit,
                [0.8, 0.6, 0.5],
                [0.1, 0.08, 0.06],
                PlayerAction::Normal,
                0.0,
                0.9,
                speed,
                0.0,
                0.0,
                lean_pitch,
                0.0,
                0.0,
                KickStyle::Pass,
                false,
                0,
                1,
                0.0,
                0.0,
                false,
                false,
                false,
            );
            let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
            let (mut min_z, mut max_z) = (f32::MAX, f32::MIN);
            let mut sum_x = 0.0f32;
            for v in &m.verts {
                min_x = min_x.min(v.pos[0]);
                max_x = max_x.max(v.pos[0]);
                min_z = min_z.min(v.pos[2]);
                max_z = max_z.max(v.pos[2]);
                sum_x += v.pos[0];
            }
            (
                max_x,
                max_x - min_x,
                sum_x / m.verts.len() as f32,
                max_z - min_z,
                min_x,
            )
        };
        let walk = pose(1.4, 0.0);
        let jog = pose(4.2, 0.0);
        let sprint = pose(7.6, 0.0);
        let accel = pose(4.2, -0.24);
        // 前伸量（max_x）与重心（avg_x）：冲刺明显比走路/慢跑前倾
        assert!(
            sprint.0 > walk.0 + 0.10,
            "冲刺前倾/摆臂应明显比走路前伸: sprint={sprint:?} walk={walk:?}"
        );
        assert!(
            sprint.1 > walk.1 + 0.20,
            "冲刺步幅前后跨度应明显大于走路: sprint={sprint:?} walk={walk:?}"
        );
        // 慢跑与走路、冲刺都不同
        assert!(
            jog.0 > walk.0 + 0.03 && jog.0 < sprint.0 - 0.03,
            "慢跑姿态应介于走路与冲刺之间: walk={walk:?} jog={jog:?} sprint={sprint:?}"
        );
        // 加速跑（同速度下前倾加速）比匀速慢跑更前倾
        assert!(
            accel.0 > jog.0 + 0.08,
            "加速跑应比匀速慢跑明显前倾: accel={accel:?} jog={jog:?}"
        );
    }

    #[test]
    fn all_player_actions_and_gk_ground_poses_never_clip_below_turf() {
        let kit = Kit {
            primary: [0.1, 0.4, 0.9],
            secondary: [1.0, 1.0, 1.0],
            shorts: [0.1, 0.1, 0.2],
            socks: [0.1, 0.4, 0.9],
            pattern: KitPattern::Solid,
        };
        let build = |action: PlayerAction,
                     timer: f32,
                     facing: f32,
                     dive_dir: f32,
                     kick_style: KickStyle,
                     trap_zone: u8,
                     dribble_foot: i8,
                     dribble_intensity: f32,
                     dribble_kick_timer: f32,
                     has_ball: bool,
                     is_gk: bool|
         -> MeshBuf<ColVert> {
            let mut m = MeshBuf::<ColVert>::new();
            append_player_mesh(
                &mut m,
                Vec3::ZERO,
                facing,
                &kit,
                [0.8, 0.6, 0.5],
                [0.1, 0.08, 0.06],
                action,
                timer,
                0.65,
                if has_ball { 6.4 } else { 4.2 },
                dive_dir,
                0.6,
                0.0,
                0.0,
                0.45,
                kick_style,
                trap_zone == 2,
                trap_zone,
                dribble_foot,
                dribble_intensity,
                dribble_kick_timer,
                has_ball,
                false,
                is_gk,
            );
            m
        };
        let min_y_of = |m: &MeshBuf<ColVert>| -> f32 {
            m.verts.iter().map(|v| v.pos[1]).fold(f32::MAX, f32::min)
        };
        let diff_of = |a: &MeshBuf<ColVert>, b: &MeshBuf<ColVert>| -> f32 {
            assert_eq!(a.verts.len(), b.verts.len());
            let mut d = 0.0f32;
            for (va, vb) in a.verts.iter().zip(b.verts.iter()) {
                d += (va.pos[0] - vb.pos[0]).abs()
                    + (va.pos[1] - vb.pos[1]).abs()
                    + (va.pos[2] - vb.pos[2]).abs();
            }
            d / a.verts.len() as f32
        };

        // 1) 扫描全部门将扑救/起身时间片、双侧朝向与主要动作，最低点不得穿入草皮
        for &facing in &[0.0f32, PI] {
            for &dive_dir in &[-1.0f32, 1.0f32] {
                for step in 0..10 {
                    let t_dive = 0.68 * (step as f32 / 9.0);
                    let m_dive = build(
                        PlayerAction::GkDiving,
                        t_dive,
                        facing,
                        dive_dir,
                        KickStyle::Pass,
                        0,
                        1,
                        0.0,
                        0.0,
                        false,
                        true,
                    );
                    let my = min_y_of(&m_dive);
                    assert!(
                        my >= -0.002,
                        "GkDiving 穿地: facing={facing} dive={dive_dir} t={t_dive} min_y={my}"
                    );

                    let t_rec = GK_DIVE_RECOVER_DUR * (step as f32 / 9.0);
                    let m_rec = build(
                        PlayerAction::GkDiveRecover,
                        t_rec,
                        facing,
                        dive_dir,
                        KickStyle::Pass,
                        0,
                        1,
                        0.0,
                        0.0,
                        true,
                        true,
                    );
                    let ry = min_y_of(&m_rec);
                    assert!(
                        ry >= -0.002,
                        "GkDiveRecover 穿地: facing={facing} dive={dive_dir} t={t_rec} min_y={ry}"
                    );
                }
            }
            for &act in &[
                PlayerAction::Normal,
                PlayerAction::Trapping,
                PlayerAction::ShotWindup,
                PlayerAction::Kicking,
                PlayerAction::Sliding,
                PlayerAction::Stumbled,
                PlayerAction::Jumping,
                PlayerAction::GkPickup,
                PlayerAction::GkHolding,
                PlayerAction::GkThrowing,
                PlayerAction::ThrowInHold,
                PlayerAction::ThrowInRelease,
                PlayerAction::Feint,
            ] {
                let m = build(act, 0.22, facing, 1.0, KickStyle::Shot, 0, 1, 0.0, 0.0, false, act == PlayerAction::GkPickup || act == PlayerAction::GkHolding || act == PlayerAction::GkThrowing);
                let my = min_y_of(&m);
                assert!(my >= -0.002, "{act:?} 穿地: facing={facing} min_y={my}");
            }
        }

        // 2) 短传 / 长传 / 射门 / 抢断 具有明显不同的几何姿态
        let m_pass = build(PlayerAction::Kicking, 0.16, 0.0, 0.0, KickStyle::Pass, 0, 1, 0.0, 0.0, false, false);
        let m_long = build(PlayerAction::Kicking, 0.21, 0.0, 0.0, KickStyle::LongPass, 0, 1, 0.0, 0.0, false, false);
        let m_shot = build(PlayerAction::Kicking, 0.19, 0.0, 0.0, KickStyle::Shot, 0, 1, 0.0, 0.0, false, false);
        let m_tack = build(PlayerAction::Kicking, 0.12, 0.0, 0.0, KickStyle::Tackle, 0, 1, 0.0, 0.0, false, false);
        assert!(diff_of(&m_pass, &m_long) > 0.05, "短传与长传姿态应明显区分");
        assert!(diff_of(&m_pass, &m_shot) > 0.05, "短传与射门姿态应明显区分");
        assert!(diff_of(&m_long, &m_shot) > 0.03, "长传与射门姿态应明显区分");
        assert!(diff_of(&m_pass, &m_tack) > 0.05, "短传与站立抢断姿态应明显区分");

        // 3) 停球三段部位 (脚内侧 / 大腿 / 胸部) 姿态明显不同
        let m_t0 = build(PlayerAction::Trapping, 0.10, 0.0, 0.0, KickStyle::Pass, 0, 1, 0.0, 0.0, true, false);
        let m_t1 = build(PlayerAction::Trapping, 0.10, 0.0, 0.0, KickStyle::Pass, 1, 1, 0.0, 0.0, true, false);
        let m_t2 = build(PlayerAction::Trapping, 0.10, 0.0, 0.0, KickStyle::Pass, 2, 1, 0.0, 0.0, true, false);
        assert!(diff_of(&m_t0, &m_t1) > 0.05, "脚内侧与大腿停球姿态应明显区分");
        assert!(diff_of(&m_t1, &m_t2) > 0.05, "大腿与胸部停球姿态应明显区分");
        assert!(diff_of(&m_t0, &m_t2) > 0.05, "脚内侧与胸部停球姿态应明显区分");

        // 4) 左右脚交替带球与慢控/高速冲刺幅度可区分
        let m_dl = build(PlayerAction::Normal, 0.0, 0.0, 0.0, KickStyle::Pass, 0, -1, 0.95, 0.10, true, false);
        let m_dr = build(PlayerAction::Normal, 0.0, 0.0, 0.0, KickStyle::Pass, 0, 1, 0.95, 0.10, true, false);
        assert!(diff_of(&m_dl, &m_dr) > 0.04, "左右脚带球触球姿态应明显区分");
    }

}

