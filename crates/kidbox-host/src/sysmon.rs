//! 系统信息采样：CPU / 内存 / 存储 / 运行时间等（设置页「系统信息」用）。
//!
//! 采样按需启动：只有进入「系统信息」分类后才初始化 sysinfo 并周期刷新，
//! 不影响 Home / WiFi / 蓝牙页面的内存与 CPU 占用。

use std::path::Path;
use std::time::{Duration, Instant};
use sysinfo::{Disks, System};

/// CPU 使用率 / 内存刷新间隔（sysinfo 按两次采样差值计算 CPU 占用）。
const CPU_REFRESH: Duration = Duration::from_secs(1);
/// 磁盘容量变化慢，降低刷新频率；切换分类时仍会立即刷新一次。
const DISK_REFRESH: Duration = Duration::from_secs(5);

/// 一帧页面渲染所需的系统信息快照。
#[derive(Clone, Debug, Default)]
pub struct SysSnapshot {
    /// sysinfo 初始化是否成功（失败时显示提示而不是全 0 假数据）。
    pub available: bool,
    pub note: Option<String>,
    pub hostname: String,
    pub os_name: String,
    pub kernel: String,
    pub arch: String,
    pub cpu_brand: String,
    pub cpu_cores: usize,
    pub cpu_freq_mhz: u64,
    pub cpu_usage: f32,
    pub mem_total: u64,
    pub mem_used: u64,
    pub disk_total: u64,
    pub disk_used: u64,
    pub disk_mount: String,
    pub uptime_secs: u64,
}

/// 系统信息监视器（持有 sysinfo 状态，跨刷新保留 CPU 采样基线）。
pub struct SysMonitor {
    sys: Option<System>,
    snapshot: SysSnapshot,
    loaded: bool,
    last_cpu_refresh: Instant,
    last_disk_refresh: Instant,
}

impl SysMonitor {
    pub fn new() -> Self {
        Self {
            sys: None,
            snapshot: SysSnapshot::default(),
            loaded: false,
            last_cpu_refresh: Instant::now(),
            last_disk_refresh: Instant::now(),
        }
    }

    pub fn snapshot(&self) -> &SysSnapshot {
        &self.snapshot
    }

    /// 首次进入「系统信息」分类时初始化静态信息并采集第一帧数据。
    pub fn ensure_loaded(&mut self) {
        if self.loaded {
            return;
        }
        self.loaded = true;
        let mut sys = match System::new() {
            Ok(s) => s,
            Err(e) => {
                self.snapshot.available = false;
                self.snapshot.note = Some(format!("读取系统信息失败：{e}"));
                eprintln!("[sysmon] 初始化失败: {e}");
                return;
            }
        };
        sys.refresh_cpu_all();
        sys.refresh_memory();

        self.snapshot.available = true;
        self.snapshot.note = None;
        self.snapshot.hostname = System::host_name()
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "KidBox".to_string());
        self.snapshot.os_name = System::long_os_version()
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                System::os_version()
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                System::name()
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| "未知系统".to_string());
        self.snapshot.kernel = System::kernel_version()
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_default();
        self.snapshot.arch = System::cpu_arch();

        let cpus = sys.cpus();
        self.snapshot.cpu_cores = cpus.len();
        self.snapshot.cpu_brand = cpus
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "处理器".to_string());
        self.snapshot.cpu_freq_mhz = cpus.first().map(|c| c.frequency()).unwrap_or(0);
        self.snapshot.mem_total = sys.total_memory();
        self.snapshot.mem_used = sys.used_memory();
        self.snapshot.uptime_secs = System::uptime().unwrap_or(0);
        // 先建立 CPU 时间基线，首次周期刷新后开始输出真实使用率
        sys.refresh_cpu_usage();
        self.sys = Some(sys);

        self.last_cpu_refresh = Instant::now();
        self.last_disk_refresh = Instant::now();
        self.refresh_disks();
    }

    /// 进入分类时立即刷新一次（存储容量可能已变化）。
    pub fn refresh_now(&mut self) {
        self.ensure_loaded();
        if self.sys.is_none() {
            return;
        }
        self.last_cpu_refresh = Instant::now();
        if let Some(sys) = self.sys.as_mut() {
            sys.refresh_cpu_usage();
            sys.refresh_memory();
            self.snapshot.cpu_usage = sys.global_cpu_usage().clamp(0.0, 100.0);
            self.snapshot.mem_total = sys.total_memory();
            self.snapshot.mem_used = sys.used_memory();
        }
        self.snapshot.uptime_secs = System::uptime().unwrap_or(self.snapshot.uptime_secs);
        self.refresh_disks();
    }

    /// 周期刷新（由设置页 poll 驱动；只在当前分类为「系统信息」时调用）。
    pub fn poll(&mut self) {
        let Some(sys) = self.sys.as_mut() else {
            return;
        };
        let now = Instant::now();
        if now.duration_since(self.last_cpu_refresh) >= CPU_REFRESH {
            self.last_cpu_refresh = now;
            sys.refresh_cpu_usage();
            sys.refresh_memory();
            self.snapshot.cpu_usage = sys.global_cpu_usage().clamp(0.0, 100.0);
            self.snapshot.mem_total = sys.total_memory();
            self.snapshot.mem_used = sys.used_memory();
            self.snapshot.uptime_secs = System::uptime().unwrap_or(self.snapshot.uptime_secs);
        }
        if now.duration_since(self.last_disk_refresh) >= DISK_REFRESH {
            self.last_disk_refresh = now;
            self.refresh_disks();
        }
    }

    fn refresh_disks(&mut self) {
        match Disks::new_with_refreshed_list() {
            Ok(disks) => {
                if let Some(d) = pick_storage(&disks) {
                    let total = d.total_space();
                    let avail = d.available_space().min(total);
                    self.snapshot.disk_total = total;
                    self.snapshot.disk_used = total.saturating_sub(avail);
                    self.snapshot.disk_mount = d.mount_point().to_string_lossy().to_string();
                }
            }
            Err(e) => eprintln!("[sysmon] 读取存储信息失败: {e}"),
        }
    }
}

/// 选择要展示的存储分区：优先当前程序所在磁盘（含挂载点最长匹配），
/// 否则 Unix 根分区 `/`，最后退回到容量最大的磁盘。
fn pick_storage(disks: &Disks) -> Option<&sysinfo::Disk> {
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(d) = disks
            .iter()
            .filter(|d| d.total_space() > 0 && !d.mount_point().as_os_str().is_empty())
            .filter(|d| cwd.starts_with(d.mount_point()))
            .max_by_key(|d| d.mount_point().as_os_str().len())
        {
            return Some(d);
        }
    }
    if let Some(d) = disks
        .iter()
        .find(|d| d.mount_point() == Path::new("/") && d.total_space() > 0)
    {
        return Some(d);
    }
    disks
        .iter()
        .filter(|d| d.total_space() > 0)
        .max_by_key(|d| d.total_space())
}

/// 使用率（0..=100），总量为 0 时返回 0 避免除零。
pub fn usage_percent(used: u64, total: u64) -> f32 {
    if total == 0 {
        0.0
    } else {
        ((used as f64 / total as f64) * 100.0).clamp(0.0, 100.0) as f32
    }
}

/// 字节数格式化为易读单位（1024 进制，1 位小数；>=100 时取整）。
pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut value = bytes as f64;
    let mut unit = 0usize;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if value >= 100.0 {
        format!("{value:.0} {}", UNITS[unit])
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

/// 秒数格式化为运行时间（不到 1 分钟 / N 分钟 / N 小时 M 分钟 / N 天 M 小时）。
pub fn format_uptime(secs: u64) -> String {
    if secs < 60 {
        "不到 1 分钟".to_string()
    } else if secs < 3600 {
        format!("{} 分钟", secs / 60)
    } else if secs < 86_400 {
        let hours = secs / 3600;
        let mins = (secs % 3600) / 60;
        if mins > 0 {
            format!("{hours} 小时 {mins} 分钟")
        } else {
            format!("{hours} 小时")
        }
    } else {
        let days = secs / 86_400;
        let hours = (secs % 86_400) / 3600;
        if hours > 0 {
            format!("{days} 天 {hours} 小时")
        } else {
            format!("{days} 天")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_formatting_uses_binary_units() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1024), "1.0 KB");
        assert_eq!(format_bytes(1536), "1.5 KB");
        assert_eq!(format_bytes(1024 * 1024), "1.0 MB");
        assert_eq!(format_bytes(1024 * 1024 * 1024), "1.0 GB");
        assert_eq!(format_bytes(1024 * 1024 * 1024 * 1024), "1.0 TB");
        // 大于等于 100 时不再显示小数，避免卡片文字过长
        assert_eq!(format_bytes(150 * 1024 * 1024), "150 MB");
    }

    #[test]
    fn usage_percent_handles_zero_and_clamps() {
        assert_eq!(usage_percent(0, 0), 0.0);
        assert_eq!(usage_percent(1, 2), 50.0);
        assert_eq!(usage_percent(5, 4), 100.0);
        assert_eq!(usage_percent(3, 4), 75.0);
    }

    #[test]
    fn uptime_formatting_covers_units() {
        assert_eq!(format_uptime(0), "不到 1 分钟");
        assert_eq!(format_uptime(59), "不到 1 分钟");
        assert_eq!(format_uptime(60), "1 分钟");
        assert_eq!(format_uptime(3600), "1 小时");
        assert_eq!(format_uptime(3660), "1 小时 1 分钟");
        assert_eq!(format_uptime(90_000), "1 天 1 小时");
        assert_eq!(format_uptime(86_400), "1 天");
    }
}
