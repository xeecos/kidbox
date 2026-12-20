//! 命令行配置解析。
//!
//! 不依赖 clap：命令行参数很少，手写解析能让 Windows / macOS / Linux 三端
//! 行为完全一致，也避免额外编译时间。
//!
//! 支持：
//!   --data-dir <DIR>        默认 `./kidbox_data`
//!   --port <PORT>           默认 `8765`
//!   --device-name <NAME>    默认取主机名，取不到时 `KidBox`
//!   --font <FILE>           外部中文字体路径（egui 默认字体不含中文）
//!   --gles2                 强制 OpenGL ES 2.0 着色器（Mali-450 兜底，也可用环境变量
//!                           `KIDBOX_GLES2=1`）
//!   -h, --help              打印帮助

use std::path::PathBuf;

pub const DEFAULT_DATA_DIR: &str = "./kidbox_data";
pub const DEFAULT_PORT: u16 = 8765;
pub const DEFAULT_DEVICE_NAME: &str = "KidBox";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    /// 数据目录，内含 `apps/`（已安装应用）和 `tmp/`（解压暂存）。
    pub data_dir: PathBuf,
    /// HTTP / WebSocket / mDNS 服务端口。
    pub port: u16,
    /// 设备名，用于 mDNS 广播、HTTP `/api/info` 与界面标题。
    pub device_name: String,
    /// 外部中文字体文件路径（可选）。
    pub font: Option<PathBuf>,
    /// 强制使用 OpenGL ES 2.0（GLES2）着色器。
    pub gles2: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            data_dir: PathBuf::from(DEFAULT_DATA_DIR),
            port: DEFAULT_PORT,
            device_name: default_device_name(),
            font: None,
            gles2: env_gles2(),
        }
    }
}

/// 解析结果：正常启动配置，或帮助文本。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseOutcome {
    Run(Config),
    Help(String),
}

impl Config {
    /// 从参数迭代器解析（**不包含** argv[0]）。出错返回可直接展示给用户的中文错误。
    pub fn parse_from<I, S>(args: I) -> Result<ParseOutcome, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut cfg = Config::default();
        let mut it = args.into_iter().map(|s| s.as_ref().to_string()).peekable();

        while let Some(arg) = it.next() {
            // 支持 `--key=value` 写法
            let (key, inline_val) = match arg.split_once('=') {
                Some((k, v)) if k.starts_with('-') => (k.to_string(), Some(v.to_string())),
                _ => (arg.clone(), None),
            };

            match key.as_str() {
                "-h" | "--help" => return Ok(ParseOutcome::Help(help_text())),
                "--gles2" => {
                    if let Some(v) = inline_val {
                        cfg.gles2 = parse_boolish(&v)?;
                    } else {
                        cfg.gles2 = true;
                    }
                }
                "--data-dir" => {
                    let v = take_value(&mut it, inline_val, "--data-dir")?;
                    if v.trim().is_empty() {
                        return Err("--data-dir 不能为空".to_string());
                    }
                    cfg.data_dir = PathBuf::from(v);
                }
                "--port" => {
                    let v = take_value(&mut it, inline_val, "--port")?;
                    let port: u16 = v
                        .parse()
                        .map_err(|_| format!("--port 不是合法端口号（1-65535）: {v:?}"))?;
                    if port == 0 {
                        return Err("--port 不能为 0".to_string());
                    }
                    cfg.port = port;
                }
                "--device-name" => {
                    let v = take_value(&mut it, inline_val, "--device-name")?;
                    let v = v.trim().to_string();
                    if v.is_empty() {
                        return Err("--device-name 不能为空".to_string());
                    }
                    if v.len() > 63 {
                        return Err("--device-name 过长（最多 63 字节）".to_string());
                    }
                    cfg.device_name = v;
                }
                "--font" => {
                    let v = take_value(&mut it, inline_val, "--font")?;
                    if v.trim().is_empty() {
                        return Err("--font 不能为空".to_string());
                    }
                    cfg.font = Some(PathBuf::from(v));
                }
                other => {
                    return Err(format!(
                        "未知参数: {other}\n使用 --help 查看可用参数"
                    ));
                }
            }
        }

        Ok(ParseOutcome::Run(cfg))
    }

    /// 从真实进程参数解析（自动跳过 argv[0] 和 `KIDBOX_GLES2` 环境变量）。
    pub fn parse_env() -> Result<ParseOutcome, String> {
        Self::parse_from(std::env::args().skip(1))
    }

    /// 数据目录下的 `apps/` 子目录。
    #[allow(dead_code)] // 供阶段 3 UI 使用
    pub fn apps_dir(&self) -> PathBuf {
        self.data_dir.join("apps")
    }
}

fn take_value<I>(
    it: &mut std::iter::Peekable<I>,
    inline: Option<String>,
    flag: &str,
) -> Result<String, String>
where
    I: Iterator<Item = String>,
{
    if let Some(v) = inline {
        return Ok(v);
    }
    match it.next() {
        Some(v) if !v.starts_with("--") => Ok(v),
        Some(v) => Err(format!("{flag} 缺少参数值（下一个参数是 {v:?}）")),
        None => Err(format!("{flag} 缺少参数值")),
    }
}

fn parse_boolish(v: &str) -> Result<bool, String> {
    match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!("--gles2 需要布尔值，收到: {other:?}")),
    }
}

fn env_gles2() -> bool {
    match std::env::var("KIDBOX_GLES2") {
        Ok(v) => parse_boolish(&v).unwrap_or(false),
        Err(_) => false,
    }
}

fn default_device_name() -> String {
    let raw = std::env::var("KIDBOX_DEVICE_NAME")
        .ok()
        .or_else(|| std::env::var("HOSTNAME").ok())
        .or_else(|| std::env::var("COMPUTERNAME").ok())
        .unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        DEFAULT_DEVICE_NAME.to_string()
    } else {
        // 截断到 mDNS/界面友好的长度
        trimmed.chars().take(32).collect()
    }
}

pub fn help_text() -> String {
    format!(
        "KidBox 主机端 (kidbox-host) {ver}\n\
         \n\
         用法: kidbox-host [选项]\n\
         \n\
         选项:\n\
         \x20 --data-dir <DIR>       数据目录（默认 {data_dir}，内含 apps/ 与 tmp/）\n\
         \x20 --port <PORT>          HTTP/WebSocket/mDNS 端口（默认 {port}）\n\
         \x20 --device-name <NAME>   设备显示名（默认取主机名，最多 63 字节）\n\
         \x20 --font <FILE>          外部中文字体文件（.ttf/.otf）\n\
         \x20 --gles2                强制 OpenGL ES 2.0 着色器（Mali-450 兜底）\n\
         \x20 -h, --help             显示本帮助\n\
         \n\
         环境变量:\n\
         \x20 KIDBOX_GLES2=1         等价于 --gles2\n\
         \x20 KIDBOX_DEVICE_NAME     等价于 --device-name（Linux 下默认还读 HOSTNAME）\n",
        ver = env!("CARGO_PKG_VERSION"),
        data_dir = DEFAULT_DATA_DIR,
        port = DEFAULT_PORT,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_defaults() {
        let out = Config::parse_from(Vec::<String>::new()).unwrap();
        match out {
            ParseOutcome::Run(c) => {
                assert_eq!(c.data_dir, PathBuf::from(DEFAULT_DATA_DIR));
                assert_eq!(c.port, DEFAULT_PORT);
                assert!(!c.gles2);
            }
            _ => panic!("应返回 Run"),
        }
    }

    #[test]
    fn parse_all_options() {
        let args = [
            "--data-dir",
            "/tmp/kb",
            "--port=9000",
            "--device-name",
            "教室盒子",
            "--font",
            "/tmp/font.ttf",
            "--gles2",
        ];
        let ParseOutcome::Run(c) = Config::parse_from(args).unwrap() else {
            panic!("应返回 Run");
        };
        assert_eq!(c.data_dir, PathBuf::from("/tmp/kb"));
        assert_eq!(c.port, 9000);
        assert_eq!(c.device_name, "教室盒子");
        assert_eq!(c.font, Some(PathBuf::from("/tmp/font.ttf")));
        assert!(c.gles2);
    }

    #[test]
    fn reject_bad_port_and_unknown_arg() {
        assert!(Config::parse_from(["--port", "0"]).is_err());
        assert!(Config::parse_from(["--port", "abc"]).is_err());
        assert!(Config::parse_from(["--nope"]).is_err());
        assert!(matches!(
            Config::parse_from(["--help"]).unwrap(),
            ParseOutcome::Help(_)
        ));
    }
}
