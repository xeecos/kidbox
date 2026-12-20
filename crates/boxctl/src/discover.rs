//! 局域网 mDNS 发现：扫描 `_kidbox._tcp.local.` 主机。
//!
//! `kidbox-host` 启动时用 mdns-sd 注册：
//! - 服务类型：`_kidbox._tcp.local.`
//! - TXT：`device`（设备显示名）、`version`、`port`、`api`、`os`
//! 本模块在独立阻塞线程里运行 mdns-sd 浏览，收集指定时长内解析到的主机。

use anyhow::{Context, Result};
use mdns_sd::{ServiceDaemon, ServiceEvent};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

/// 与 kidbox-host 约定的 mDNS 服务类型。
pub const SERVICE_TYPE: &str = "_kidbox._tcp.local.";
/// 主机默认端口（`--host` 只写 IP 时自动补全）。
pub const DEFAULT_PORT: u16 = 8765;
/// 默认扫描时长。
pub const DEFAULT_SCAN_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredHost {
    /// 设备显示名（TXT `device` 或实例名）。
    pub name: String,
    /// mDNS 主机名（如 `kidbox.local.`）。
    pub hostname: String,
    /// 选中的 IPv4 地址。
    pub ip: String,
    /// HTTP/WS 端口。
    pub port: u16,
}

impl DiscoveredHost {
    /// `ip:port` 形式，可直接传给 `Client::new`。
    pub fn addr(&self) -> String {
        format!("{}:{}", self.ip, self.port)
    }
}

/// 扫描局域网内的 KidBox 主机（异步包装：mdns-sd 浏览在阻塞线程执行）。
pub async fn discover(timeout: Duration) -> Result<Vec<DiscoveredHost>> {
    tokio::task::spawn_blocking(move || discover_blocking(timeout))
        .await
        .context("mDNS 发现任务异常退出")?
}

fn discover_blocking(timeout: Duration) -> Result<Vec<DiscoveredHost>> {
    let timeout = if timeout.is_zero() {
        DEFAULT_SCAN_TIMEOUT
    } else {
        timeout
    };
    let daemon = ServiceDaemon::new().context("创建 mDNS 守护进程失败")?;
    let receiver = daemon
        .browse(SERVICE_TYPE)
        .with_context(|| format!("启动 mDNS 浏览失败: {SERVICE_TYPE}"))?;

    let started = Instant::now();
    let mut found: BTreeMap<String, DiscoveredHost> = BTreeMap::new();

    while started.elapsed() < timeout {
        let remaining = timeout.saturating_sub(started.elapsed());
        // 分段等待，保证超时及时返回（flume Receiver::recv_timeout）
        let wait = remaining.min(Duration::from_millis(120));
        match receiver.recv_timeout(wait) {
            Ok(ServiceEvent::ServiceResolved(info)) => {
                // 优先 IPv4；没有 IPv4 时（纯 IPv6 网络）跳过并提示
                let Some(ip) = info.get_addresses_v4().into_iter().next() else {
                    eprintln!(
                        "[scan] 跳过仅 IPv6 的主机: {}",
                        info.get_fullname()
                    );
                    continue;
                };
                let fullname = info.get_fullname().to_string();
                let name = info
                    .get_property_val_str("device")
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| instance_from_fullname(&fullname));
                let host = DiscoveredHost {
                    name,
                    hostname: info.get_hostname().to_string(),
                    ip: ip.to_string(),
                    port: info.get_port(),
                };
                // 同一 fullname 可能多次解析（TTL 更新/多地址），按 fullname 去重并覆盖为最新
                found.insert(fullname, host);
            }
            Ok(ServiceEvent::ServiceRemoved(_, fullname)) => {
                found.remove(&fullname);
            }
            Ok(_) => {}
            Err(_) => {}
        }
    }

    let _ = daemon.shutdown();
    let mut hosts: Vec<DiscoveredHost> = found.into_values().collect();
    hosts.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.ip.cmp(&b.ip)).then(a.port.cmp(&b.port)));
    Ok(hosts)
}

/// 从 fullname（`设备名._kidbox._tcp.local.`）粗略提取实例名（TXT 缺失时的兜底）。
fn instance_from_fullname(fullname: &str) -> String {
    fullname
        .split("._kidbox.")
        .next()
        .map(|s| s.replace("\\.", ".").replace("\\\\", "\\"))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "KidBox".to_string())
}

/// 规范化 `--host` 输入：
/// - 去掉 `http://` / `https://` 前缀与末尾 `/`
/// - 只写 IP（不含端口）时补全默认端口 `:8765`
/// - 已带端口则原样保留（支持 `host:port` 与 `[::1]:port` 简单形式）
pub fn normalize_host(input: &str) -> Result<String> {
    let mut s = input.trim();
    if s.is_empty() {
        anyhow::bail!("--host 不能为空");
    }
    for prefix in ["http://", "https://", "ws://", "wss://"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
            break;
        }
    }
    let s = s.trim_end_matches('/');
    if s.is_empty() {
        anyhow::bail!("--host 缺少主机地址");
    }
    if s.contains(':') {
        Ok(s.to_string())
    } else {
        Ok(format!("{s}:{DEFAULT_PORT}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_host_forms() {
        assert_eq!(normalize_host("192.168.31.164").unwrap(), "192.168.31.164:8765");
        assert_eq!(normalize_host("192.168.31.164:9000").unwrap(), "192.168.31.164:9000");
        assert_eq!(normalize_host("http://127.0.0.1:8765/").unwrap(), "127.0.0.1:8765");
        assert_eq!(normalize_host(" ws://box.local/ ").unwrap(), "box.local:8765");
        assert!(normalize_host("  ").is_err());
    }

    #[test]
    fn instance_name_from_fullname() {
        assert_eq!(
            instance_from_fullname("小盒子._kidbox._tcp.local."),
            "小盒子"
        );
        assert_eq!(
            instance_from_fullname("Kid\\.Box._kidbox._tcp.local."),
            "Kid.Box"
        );
    }
}
