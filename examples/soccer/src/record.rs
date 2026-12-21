//! 本地比赛录像：把每帧完整画面（3D 场景 + egui HUD）编码为 MJPEG AVI 落盘。
//!
//! 流程：
//! 1. `SoccerApp` 每帧按目标帧率向 eframe/egui 请求整窗截图
//!    （`Context::request_screenshot`，glow 后端在帧末读回默认帧缓冲，含 HUD 与 REC 角标）；
//! 2. 截图回调把 RGBA 像素经有界通道交给独立编码线程（不卡游戏主线程；
//!    编码跟不上时直接丢帧并计数，不阻塞、不积压）；
//! 3. 编码线程用 `image` 的纯 Rust JPEG 编码器逐帧压缩（超宽画面先等比缩放到
//!    `max_width`），再按 RIFF AVI 1.0 写成单视频流（`MJPG`）容器并追加 `idx1` 索引。
//!
//! 不依赖 ffmpeg / OpenH264，桌面与 RK3528（纯 Rust、无 C++ 依赖）都可直接出文件；
//! 产物 `.avi` 可被 VLC / ffmpeg / 多数播放器直接播放，需要 H.264 MP4 时可再用
//! `ffmpeg -i rec.avi -c:v libx264 -pix_fmt yuv420p out.mp4` 转码。

use eframe::egui::{self, ColorImage};
use image::codecs::jpeg::JpegEncoder;
use image::{ExtendedColorType, RgbaImage};
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_RECORD_FPS: u32 = 30;
pub const DEFAULT_RECORD_MAX_WIDTH: u32 = 960;
pub const RECORD_JPEG_QUALITY: u8 = 76;
/// 发送队列容量（帧）：编码慢于采集时直接丢新帧，避免内存膨胀与延迟。
const FRAME_QUEUE: usize = 6;

/// 录像参数。
#[derive(Clone, Debug)]
pub struct RecordOptions {
    pub path: PathBuf,
    pub fps: u32,
    /// 最大输出宽度（像素，0 = 原始窗口分辨率）；高度按比例缩放。
    pub max_width: u32,
    pub quality: u8,
}

impl RecordOptions {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            fps: DEFAULT_RECORD_FPS,
            max_width: DEFAULT_RECORD_MAX_WIDTH,
            quality: RECORD_JPEG_QUALITY,
        }
    }
}

/// 录像完成摘要。
#[derive(Clone, Debug)]
pub struct RecordSummary {
    pub path: PathBuf,
    pub frames: u32,
    pub dropped: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub bytes: u64,
    pub seconds: f64,
}

impl RecordSummary {
    pub fn human(&self) -> String {
        format!(
            "{} | {}x{} @{}fps | {} 帧（丢 {} 帧）| {} | 用时 {:.1}s",
            self.path.display(),
            self.width,
            self.height,
            self.fps,
            self.frames,
            self.dropped,
            human_bytes(self.bytes),
            self.seconds
        )
    }
}

pub fn human_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

/// 默认录像输出路径：`KIDBOX_SOCCER_RECORD_DIR` > `$HOME/kidbox_data/soccer/records`
/// > `%USERPROFILE%/kidbox_data/soccer/records` > `./soccer_records`，文件名按时间戳生成。
pub fn default_record_path() -> PathBuf {
    let dir = if let Some(d) = std::env::var_os("KIDBOX_SOCCER_RECORD_DIR").filter(|s| !s.is_empty()) {
        PathBuf::from(d)
    } else if let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) {
        PathBuf::from(home).join("kidbox_data").join("soccer").join("records")
    } else if let Some(home) = std::env::var_os("USERPROFILE").filter(|s| !s.is_empty()) {
        PathBuf::from(home).join("kidbox_data").join("soccer").join("records")
    } else {
        PathBuf::from("./soccer_records")
    };
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    dir.join(format!("soccer_{secs}.avi"))
}

struct RawFrame {
    width: usize,
    height: usize,
    rgba: Vec<u8>,
    /// 采集时刻（相对录像开始的秒数）：编码线程据此把画面铺到固定帧率时间线上，
    /// 慢机器渲染帧率低于目标视频帧率时补重复帧，保证成片时长与真实时间一致。
    t: f64,
}

/// 录像控制器（挂在 `SoccerApp` 上）：按帧率请求截图，后台线程编码写盘。
pub struct Recorder {
    path: PathBuf,
    interval: Duration,
    next_due: Instant,
    started: Instant,
    /// 共享发送端：截图回调只在真正执行时短暂取用它；`stop()` 先把它置空，
    /// 这样即使有一帧截图在途（回调闭包尚未执行），通道也会立即断开，
    /// 编码线程能收尾写 `idx1`，不会出现 `stop()` join 与主线程互相等待的死锁。
    tx: Arc<Mutex<Option<SyncSender<RawFrame>>>>,
    dropped: Arc<AtomicU32>,
    requested: u32,
    join: Option<JoinHandle<Result<RecordSummary, String>>>,
}

impl Recorder {
    /// 启动录像（真正文件在收到首帧后创建；目录自动创建）。
    pub fn start(opts: RecordOptions) -> Result<Self, String> {
        if opts.fps == 0 || opts.fps > 120 {
            return Err(format!("录像帧率无效: {}", opts.fps));
        }
        if let Some(parent) = opts.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("创建录像目录失败 {}: {e}", parent.display()))?;
            }
        }
        let (tx, rx) = mpsc::sync_channel::<RawFrame>(FRAME_QUEUE);
        let worker_opts = opts.clone();
        let join = std::thread::Builder::new()
            .name("soccer-record".to_string())
            .spawn(move || record_worker(rx, worker_opts))
            .map_err(|e| format!("创建录像线程失败: {e}"))?;
        Ok(Self {
            path: opts.path,
            interval: Duration::from_secs_f64(1.0 / opts.fps as f64),
            next_due: Instant::now(),
            started: Instant::now(),
            tx: Arc::new(Mutex::new(Some(tx))),
            dropped: Arc::new(AtomicU32::new(0)),
            requested: 0,
            join: Some(join),
        })
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn requested_frames(&self) -> u32 {
        self.requested
    }

    /// 每帧末尾调用：到点就请求一次整窗截图（截图回调里把像素塞进发送队列）。
    ///
    /// 不设“单张在途”闸门：egui/eframe 把截图命令排到下一帧绘制后统一回调，
    /// 若等回调回来才发下一张，低帧率机器上会每两帧才能采一张（22fps 渲染只录到 11fps）。
    /// 这里按目标间隔持续发请求；回调只在执行时才短暂持有通道发送端（见 `stop()`）。
    pub fn poll(&mut self, ctx: &egui::Context) {
        if self.tx.lock().map(|g| g.is_none()).unwrap_or(true) {
            return;
        }
        let now = Instant::now();
        if now < self.next_due {
            return;
        }
        let dropped = Arc::clone(&self.dropped);
        let tx = Arc::clone(&self.tx);
        let started = self.started;
        ctx.request_screenshot(move |image: Arc<ColorImage>| {
            let t = started.elapsed().as_secs_f64();
            let width = image.width();
            let height = image.height();
            // Color32 就是 4 字节 [r,g,b,a]；截图不透明（alpha=255），整块 memcpy 即可，
            // 省掉百万次逐像素 to_srgba_unmultiplied() 调用（30fps 采集时开销明显）。
            let pixels = image.pixels();
            let rgba = unsafe {
                std::slice::from_raw_parts(pixels.as_ptr() as *const u8, pixels.len() * 4)
            }
            .to_vec();
            let frame = RawFrame {
                width,
                height,
                rgba,
                t,
            };
            // 回调执行时才取发送端：若此时录像已停止（发送端已置空）直接丢帧，
            // 不持有任何长生命周期的 Sender 克隆。
            let guard = tx.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(sender) = guard.as_ref() {
                match sender.try_send(frame) {
                    Ok(()) => {}
                    Err(TrySendError::Full(_)) => {
                        dropped.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(TrySendError::Disconnected(_)) => {}
                }
            }
        });
        self.requested = self.requested.saturating_add(1);
        self.next_due += self.interval;
        if self.next_due < now {
            // 卡顿/暂停后不追帧，从现在重新计时
            self.next_due = now + self.interval;
        }
    }

    /// 停止录像并等待编码线程写完 AVI 索引；返回摘要（无有效帧则返回 `None` 并清理空文件）。
    pub fn stop(&mut self) -> Option<RecordSummary> {
        // 先释放共享发送端：即便还有一帧截图在途，回调也不再持有 Sender 克隆，
        // 通道立即断开，编码线程收尾写 idx1，join 不会卡住主线程。
        {
            let mut guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
            *guard = None;
        }
        let join = self.join.take()?;
        match join.join() {
            Ok(Ok(mut sum)) => {
                sum.dropped = self.dropped.load(Ordering::Relaxed);
                Some(sum)
            }
            Ok(Err(e)) => {
                eprintln!("[soccer] 录像失败: {e}");
                let _ = std::fs::remove_file(&self.path);
                None
            }
            Err(_) => {
                eprintln!("[soccer] 录像线程异常退出");
                let _ = std::fs::remove_file(&self.path);
                None
            }
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        if let Some(sum) = self.stop() {
            eprintln!("[soccer] 录像已保存: {}", sum.human());
        }
    }
}

fn record_worker(rx: Receiver<RawFrame>, opts: RecordOptions) -> Result<RecordSummary, String> {
    let started = Instant::now();
    let mut writer: Option<AviMjpegWriter> = None;
    let mut out_w = 0u32;
    let mut out_h = 0u32;
    // 成片固定为 opts.fps 的时间线：第 N 帧覆盖 [N/fps, (N+1)/fps) 秒。
    // 采集帧率低于目标 fps 时用重复帧补齐（单帧最多铺 1 秒，防长时间卡顿拖爆时长）；
    // 采集快于目标 fps 时跳过多余的帧。
    let mut first_t: Option<f64> = None;

    while let Ok(frame) = rx.recv() {
        if frame.width == 0 || frame.height == 0 {
            continue;
        }
        let mut img = RgbaImage::from_raw(frame.width as u32, frame.height as u32, frame.rgba)
            .ok_or_else(|| "截图像素与尺寸不匹配".to_string())?;
        if opts.max_width > 0 && img.width() > opts.max_width {
            let ratio = opts.max_width as f32 / img.width() as f32;
            let nh = ((img.height() as f32 * ratio).round() as u32).max(2);
            // `thumbnail` 是整数快速重采样（约比 Triangle 快 2.5 倍），30fps 采集不再丢帧
            img = image::imageops::thumbnail(&img, opts.max_width, nh);
        }
        let (w, h) = (img.width(), img.height());
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for p in img.pixels() {
            rgb.push(p[0]);
            rgb.push(p[1]);
            rgb.push(p[2]);
        }
        let mut jpg = Vec::with_capacity(96 * 1024);
        JpegEncoder::new_with_quality(&mut jpg, opts.quality)
            .encode(&rgb, w, h, ExtendedColorType::Rgb8)
            .map_err(|e| format!("JPEG 编码失败: {e}"))?;

        if writer.is_none() {
            let file = File::create(&opts.path)
                .map_err(|e| format!("创建录像文件失败 {}: {e}", opts.path.display()))?;
            writer = Some(
                AviMjpegWriter::new(file, w, h, opts.fps)
                    .map_err(|e| format!("写入 AVI 头失败: {e}"))?,
            );
            out_w = w;
            out_h = h;
        }
        let wr = writer.as_mut().expect("writer initialized above");
        let t0 = *first_t.get_or_insert(frame.t);
        if frame.t < t0 {
            continue;
        }
        let target = ((frame.t - t0) * opts.fps as f64).round() as u64 + 1;
        let written = wr.frames as u64;
        let need = target.saturating_sub(written).min(opts.fps as u64);
        if need == 0 {
            // 采集快于视频时间线：这一帧跳过，不写重复
            continue;
        }
        for _ in 0..need {
            wr.write_frame(&jpg)
                .map_err(|e| format!("写入录像帧失败: {e}"))?;
        }
    }

    let Some(mut wr) = writer else {
        return Err("没有收到任何可录制画面帧".to_string());
    };
    let bytes = wr
        .finish()
        .map_err(|e| format!("写入 AVI 索引失败: {e}"))?;
    let frames = wr.frames;
    Ok(RecordSummary {
        path: opts.path,
        frames,
        dropped: 0,
        width: out_w,
        height: out_h,
        fps: opts.fps,
        bytes,
        seconds: started.elapsed().as_secs_f64(),
    })
}

// ---------------------------------------------------------------------------
// MJPEG AVI（RIFF AVI 1.0）容器写入
// ---------------------------------------------------------------------------

fn w4(w: &mut impl Write, tag: &[u8; 4]) -> std::io::Result<()> {
    w.write_all(tag)
}
fn wu32(w: &mut impl Write, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn wu16(w: &mut impl Write, v: u16) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

struct AviMjpegWriter {
    f: BufWriter<File>,
    width: u32,
    height: u32,
    frames: u32,
    max_frame: u32,
    riff_size_pos: u64,
    movi_size_pos: u64,
    /// 'movi' fourcc 的绝对偏移（idx1 偏移基准）
    movi_fourcc_pos: u64,
    total_frames_pos: u64,
    stream_length_pos: u64,
    stream_buf_pos: u64,
    avih_buf_pos: u64,
    index: Vec<(u32, u32)>,
}

impl AviMjpegWriter {
    fn new(file: File, width: u32, height: u32, fps: u32) -> std::io::Result<Self> {
        let mut f = BufWriter::with_capacity(256 * 1024, file);
        let fps = fps.max(1);
        let w = width;
        let h = height;

        // ---- RIFF / AVI ----
        w4(&mut f, b"RIFF")?;
        let riff_size_pos = f.stream_position()?;
        wu32(&mut f, 0)?;
        w4(&mut f, b"AVI ")?;

        // ---- LIST hdrl ----
        w4(&mut f, b"LIST")?;
        wu32(&mut f, 192)?; // 'hdrl'(4) + avih(64) + LIST strl(124)
        w4(&mut f, b"hdrl")?;

        // avih (56 bytes)
        w4(&mut f, b"avih")?;
        wu32(&mut f, 56)?;
        wu32(&mut f, 1_000_000 / fps)?; // dwMicroSecPerFrame
        wu32(&mut f, w.saturating_mul(h).saturating_mul(3).saturating_mul(fps))?; // 估算码率
        wu32(&mut f, 0)?; // dwPaddingGranularity
        wu32(&mut f, 0x10)?; // AVIF_HASINDEX
        let total_frames_pos = f.stream_position()?;
        wu32(&mut f, 0)?; // dwTotalFrames（收尾回填）
        wu32(&mut f, 0)?; // dwInitialFrames
        wu32(&mut f, 1)?; // dwStreams
        let avih_buf_pos = f.stream_position()?;
        wu32(&mut f, 0)?; // dwSuggestedBufferSize（收尾回填）
        wu32(&mut f, w)?; // dwWidth
        wu32(&mut f, h)?; // dwHeight
        for _ in 0..4 {
            wu32(&mut f, 0)?; // dwReserved[4]
        }

        // ---- LIST strl ----
        w4(&mut f, b"LIST")?;
        wu32(&mut f, 116)?; // 'strl'(4) + strh(64) + strf(48)
        w4(&mut f, b"strl")?;

        // strh (56 bytes)
        w4(&mut f, b"strh")?;
        wu32(&mut f, 56)?;
        w4(&mut f, b"vids")?;
        w4(&mut f, b"MJPG")?;
        wu32(&mut f, 0)?; // dwFlags
        wu16(&mut f, 0)?; // wPriority
        wu16(&mut f, 0)?; // wLanguage
        wu32(&mut f, 0)?; // dwInitialFrames
        wu32(&mut f, 1)?; // dwScale
        wu32(&mut f, fps)?; // dwRate
        wu32(&mut f, 0)?; // dwStart
        let stream_length_pos = f.stream_position()?;
        wu32(&mut f, 0)?; // dwLength（收尾回填）
        let stream_buf_pos = f.stream_position()?;
        wu32(&mut f, 0)?; // dwSuggestedBufferSize（收尾回填）
        wu32(&mut f, 0xFFFF_FFFF)?; // dwQuality = -1
        wu32(&mut f, 0)?; // dwSampleSize
        wu16(&mut f, 0)?; // rcFrame.left
        wu16(&mut f, 0)?; // rcFrame.top
        wu16(&mut f, w.min(u16::MAX as u32) as u16)?; // rcFrame.right
        wu16(&mut f, h.min(u16::MAX as u32) as u16)?; // rcFrame.bottom

        // strf (BITMAPINFOHEADER, 40 bytes)
        w4(&mut f, b"strf")?;
        wu32(&mut f, 40)?;
        wu32(&mut f, 40)?; // biSize
        wu32(&mut f, w)?; // biWidth
        wu32(&mut f, h)?; // biHeight
        wu16(&mut f, 1)?; // biPlanes
        wu16(&mut f, 24)?; // biBitCount
        w4(&mut f, b"MJPG")?; // biCompression
        wu32(&mut f, w.saturating_mul(h).saturating_mul(3))?; // biSizeImage
        wu32(&mut f, 0)?; // biXPelsPerMeter
        wu32(&mut f, 0)?; // biYPelsPerMeter
        wu32(&mut f, 0)?; // biClrUsed
        wu32(&mut f, 0)?; // biClrImportant

        // ---- LIST movi ----
        w4(&mut f, b"LIST")?;
        let movi_size_pos = f.stream_position()?;
        wu32(&mut f, 0)?; // 收尾回填
        let movi_fourcc_pos = f.stream_position()?;
        w4(&mut f, b"movi")?;

        Ok(Self {
            f,
            width: w,
            height: h,
            frames: 0,
            max_frame: 0,
            riff_size_pos,
            movi_size_pos,
            movi_fourcc_pos,
            total_frames_pos,
            stream_length_pos,
            stream_buf_pos,
            avih_buf_pos,
            index: Vec::new(),
        })
    }

    fn write_frame(&mut self, jpg: &[u8]) -> std::io::Result<()> {
        let pos = self.f.stream_position()?;
        let offset = (pos - self.movi_fourcc_pos) as u32;
        w4(&mut self.f, b"00dc")?;
        wu32(&mut self.f, jpg.len() as u32)?;
        self.f.write_all(jpg)?;
        if jpg.len() % 2 == 1 {
            self.f.write_all(&[0u8])?; // RIFF 奇数块补齐
        }
        self.index.push((offset, jpg.len() as u32));
        self.frames = self.frames.saturating_add(1);
        self.max_frame = self.max_frame.max(jpg.len() as u32);
        Ok(())
    }

    /// 写 idx1 索引并回填 RIFF / movi / 帧数 / 建议缓冲大小，返回文件总字节数。
    fn finish(&mut self) -> std::io::Result<u64> {
        let movi_end = self.f.stream_position()?;
        let movi_list_size = (movi_end - (self.movi_size_pos + 4)) as u32;

        // idx1
        w4(&mut self.f, b"idx1")?;
        wu32(&mut self.f, (self.index.len() * 16) as u32)?;
        for &(offset, size) in &self.index {
            w4(&mut self.f, b"00dc")?;
            wu32(&mut self.f, 0x10)?; // AVIIF_KEYFRAME
            wu32(&mut self.f, offset)?; // 相对 'movi' fourcc 的偏移（首块 = 4）
            wu32(&mut self.f, size)?;
        }
        let end = self.f.stream_position()?;
        let riff_size = (end - 8) as u32;
        let suggested = self.max_frame.max(self.width * self.height).max(1);

        self.f.seek(SeekFrom::Start(self.riff_size_pos))?;
        wu32(&mut self.f, riff_size)?;
        self.f.seek(SeekFrom::Start(self.movi_size_pos))?;
        wu32(&mut self.f, movi_list_size)?;
        self.f.seek(SeekFrom::Start(self.total_frames_pos))?;
        wu32(&mut self.f, self.frames)?;
        self.f.seek(SeekFrom::Start(self.stream_length_pos))?;
        wu32(&mut self.f, self.frames)?;
        self.f.seek(SeekFrom::Start(self.stream_buf_pos))?;
        wu32(&mut self.f, suggested)?;
        self.f.seek(SeekFrom::Start(self.avih_buf_pos))?;
        wu32(&mut self.f, suggested)?;
        self.f.seek(SeekFrom::Start(end))?;
        self.f.flush()?;
        Ok(end)
    }
}

impl Drop for AviMjpegWriter {
    fn drop(&mut self) {
        // 若未走 finish 就析构（错误路径），尽量把缓冲刷到磁盘
        let _ = self.f.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn parse_avi_and_check(path: &Path, expect_frames: u32) {
        let data = std::fs::read(path).expect("read avi");
        assert_eq!(&data[0..4], b"RIFF");
        assert_eq!(&data[8..12], b"AVI ");
        let riff_size = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        assert_eq!(riff_size + 8, data.len(), "RIFF 长度应等于文件长度 - 8");

        let movi_pos = data
            .windows(4)
            .position(|w| w == b"movi")
            .expect("应包含 movi 列表");
        let movi_list_start = movi_pos - 8;
        assert_eq!(&data[movi_list_start..movi_list_start + 4], b"LIST");
        let movi_size =
            u32::from_le_bytes(data[movi_list_start + 4..movi_list_start + 8].try_into().unwrap())
                as usize;
        // 首个数据块就在 movi fourcc 之后
        let first = movi_pos + 4;
        assert_eq!(&data[first..first + 4], b"00dc");
        let first_len = u32::from_le_bytes(data[first + 4..first + 8].try_into().unwrap()) as usize;
        assert_eq!(&data[first + 8..first + 9], &[0xFF], "JPEG 应以 SOI(0xFF) 开头");
        assert_eq!(&data[first + 8 + first_len - 2..first + 8 + first_len], &[0xFF, 0xD9], "JPEG 应以 EOI 结束");

        let idx_pos = movi_list_start + 8 + movi_size;
        assert_eq!(&data[idx_pos..idx_pos + 4], b"idx1");
        let idx_size = u32::from_le_bytes(data[idx_pos + 4..idx_pos + 8].try_into().unwrap()) as usize;
        assert_eq!(idx_size, expect_frames as usize * 16, "idx1 应有每帧一条索引");
        // 首条索引 offset 相对 movi fourcc 为 4，正好指向第一个 00dc 块
        let off0 = u32::from_le_bytes(data[idx_pos + 16..idx_pos + 20].try_into().unwrap()) as usize;
        assert_eq!(off0, 4);
        assert_eq!(idx_pos + 8 + idx_size, data.len(), "idx1 应位于文件末尾");
    }

    #[test]
    fn avi_writer_emits_valid_mjpeg_container() {
        let dir = std::env::temp_dir().join(format!("kidbox_soccer_rec_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("unit.avi");
        let _ = std::fs::remove_file(&path);

        // 用纯色 RGBA 帧走完整编码线程（经通道 → JPEG → AVI）
        let (tx, rx) = mpsc::sync_channel::<RawFrame>(4);
        let opts = RecordOptions {
            path: path.clone(),
            fps: 10,
            max_width: 64,
            quality: 70,
        };
        let handle = std::thread::spawn(move || record_worker(rx, opts));
        for i in 0..3u8 {
            let (w, h) = (80usize, 40usize);
            let mut rgba = Vec::with_capacity(w * h * 4);
            for _ in 0..w * h {
                rgba.extend_from_slice(&[40 + i * 60, 120, 200 - i * 40, 255]);
            }
            tx.send(RawFrame {
                width: w,
                height: h,
                rgba,
                t: i as f64 / 10.0,
            })
            .unwrap();
        }
        drop(tx);
        let sum = handle.join().unwrap().expect("录像线程应成功");
        assert_eq!(sum.frames, 3);
        assert_eq!((sum.width, sum.height), (64, 32), "超宽应等比缩到 max_width");
        parse_avi_and_check(&path, 3);

        // 编码线程没收到帧应报错且不留下空文件
        let (tx2, rx2) = mpsc::sync_channel::<RawFrame>(1);
        drop(tx2);
        let empty_path = dir.join("empty.avi");
        let opts2 = RecordOptions::new(&empty_path);
        assert!(record_worker(rx2, opts2).is_err());
        assert!(!empty_path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stop_does_not_deadlock_with_screenshot_callback_still_in_flight() {
        // 回归：截图请求在途时 stop()（--record-seconds 到点 / 关窗 on_exit）应能立即收尾写索引。
        // 旧实现把 Sender 克隆进回调闭包，若该回调在窗口关闭时不再执行，join 会永久阻塞。
        let dir = std::env::temp_dir().join(format!("kidbox_soccer_rec_inflight_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("inflight.avi");
        let _ = std::fs::remove_file(&path);
        let opts = RecordOptions {
            path: path.clone(),
            fps: 10,
            max_width: 64,
            quality: 70,
        };
        let mut rec = Recorder::start(opts).expect("启动录像");
        // 模拟一帧在途截图：闭包已创建、持有共享句柄，但尚未执行
        let in_flight = Arc::clone(&rec.tx);
        let t0 = Instant::now();
        let sum = rec.stop();
        assert!(t0.elapsed().as_secs_f32() < 3.0, "stop() 不应被在途截图回调阻塞");
        if let Some(sum) = sum {
            // 无有效帧时 worker 报错并清理；若首帧尚未生成则 stop 返回 None
            assert!(sum.frames == 0 || path.exists());
        }
        // 在途回调迟到执行：发送端已置空，安全丢弃
        let guard = in_flight.lock().unwrap_or_else(|e| e.into_inner());
        assert!(guard.is_none(), "停止后共享发送端应已释放");
        drop(guard);
        let _ = std::fs::remove_dir_all(&dir);
    }

}
