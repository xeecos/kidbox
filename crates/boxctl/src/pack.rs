//! 开发端打包：目录 → 内存 `.tar.gz`，以及 Cargo Runner 二进制 → 内存 `.tar.gz`。
//!
//! 目录打包规则：
//! - 校验 `<dir>/manifest.toml`（name / runtime / entry 必须合法，entry/icon 必须存在）
//! - 自动排除 `.git`、`target`、`__pycache__`、`node_modules` 等垃圾目录与 `.pyc` 等缓存文件
//! - 所有条目放入 `<app_id>/...` 顶层目录，与 kidbox-host 的安装解析规则完全匹配
//! - 保留 Unix 文件权限位（native 入口的可执行位不丢）

use anyhow::{bail, Context, Result};
use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

/// 打包结果（全部在内存中）。
#[derive(Debug, Clone)]
pub struct PackedApp {
    pub app_id: String,
    pub name: String,
    pub version: String,
    pub runtime: String,
    /// 归档内文件数量（含 manifest.toml）。
    pub file_count: usize,
    /// 未压缩原始字节数。
    pub raw_bytes: u64,
    /// `.tar.gz` 压缩后的字节。
    pub archive: Vec<u8>,
}

/// Cargo 项目元信息（runner 模式自动生成 manifest 用）。
#[derive(Debug, Clone)]
pub struct ProjectMeta {
    pub name: String,
    pub version: String,
}

/// 自动排除的垃圾目录/文件名。
const EXCLUDED_NAMES: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".vscode",
    ".DS_Store",
    "Thumbs.db",
    "target",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "dist",
];

fn is_excluded(name: &str) -> bool {
    if EXCLUDED_NAMES.contains(&name) {
        return true;
    }
    // Python 缓存 / egg-info
    name.ends_with(".pyc")
        || name.ends_with(".pyo")
        || name.ends_with(".egg-info")
        || name.ends_with(".swp")
}

/// 人类可读大小。
pub fn human_size(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b < KIB {
        format!("{bytes} B")
    } else if b < KIB * KIB {
        format!("{:.1} KiB", b / KIB)
    } else if b < KIB * KIB * KIB {
        format!("{:.2} MiB", b / (KIB * KIB))
    } else {
        format!("{:.2} GiB", b / (KIB * KIB * KIB))
    }
}

/// 校验并规范化应用 ID（与 kidbox-host 规则一致）。
pub fn validate_id(id: &str) -> Result<()> {
    if id.is_empty() {
        bail!("应用 ID 不能为空");
    }
    if id.len() > 64 {
        bail!("应用 ID 过长（最多 64 字符）: {id}");
    }
    if id == "." || id == ".." {
        bail!("非法应用 ID: {id}");
    }
    if !id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        bail!("应用 ID 只能包含 ASCII 字母、数字、'-'、'_': {id:?}");
    }
    Ok(())
}

/// 把任意名字（目录名 / Cargo 包名）清洗为合法 ID；无法清洗时返回 None。
pub fn sanitize_id(raw: &str) -> Option<String> {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    let short: String = trimmed.chars().take(64).collect();
    if short.is_empty() || validate_id(&short).is_err() {
        None
    } else {
        Some(short)
    }
}

/// 校验相对路径：拒绝空串、绝对路径、`..`、NUL、盘符/冒号注入。
fn check_rel_path(rel: &str) -> Result<PathBuf> {
    if rel.trim().is_empty() {
        bail!("路径为空");
    }
    if rel.contains('\0') {
        bail!("路径包含 NUL 字符: {rel:?}");
    }
    let normalized = rel.replace('\\', "/");
    if normalized.starts_with('/') {
        bail!("不允许绝对路径: {rel}");
    }
    let mut out = PathBuf::new();
    for seg in normalized.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            bail!("路径不能包含 '..': {rel}");
        }
        if seg.contains(':') {
            bail!("路径包含非法字符 ':': {rel}");
        }
        out.push(seg);
    }
    if out.as_os_str().is_empty() {
        bail!("路径为空: {rel}");
    }
    for comp in out.components() {
        if !matches!(comp, Component::Normal(_)) {
            bail!("非法路径: {rel}");
        }
    }
    Ok(out)
}

struct ValidatedManifest {
    id: String,
    name: String,
    version: String,
    runtime: String,
}

/// 读取并校验 `<dir>/manifest.toml`。
fn validate_manifest(dir: &Path) -> Result<ValidatedManifest> {
    let manifest_path = dir.join("manifest.toml");
    if !manifest_path.is_file() {
        bail!(
            "未找到 manifest.toml: {}（请确认目录是 KidBox 应用项目）",
            manifest_path.display()
        );
    }
    let text = fs::read_to_string(&manifest_path)
        .with_context(|| format!("读取失败: {}", manifest_path.display()))?;
    let value: toml::Value = toml::from_str(&text)
        .with_context(|| format!("解析 manifest.toml 失败: {}", manifest_path.display()))?;
    let table = value
        .as_table()
        .ok_or_else(|| anyhow::anyhow!("manifest.toml 顶层必须是 TOML 表"))?;

    let name = table
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("manifest.toml 缺少非空 name 字段"))?
        .to_string();
    let runtime = table
        .get("runtime")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .ok_or_else(|| anyhow::anyhow!("manifest.toml 缺少 runtime 字段（native/python/lua）"))?;
    if !matches!(runtime.as_str(), "native" | "python" | "lua") {
        bail!("manifest.toml 的 runtime 非法: {runtime}（仅支持 native/python/lua）");
    }

    let entry_raw = table
        .get("entry")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("manifest.toml 缺少 entry 字段"))?;
    let entry_rel = check_rel_path(entry_raw)
        .with_context(|| format!("manifest.toml 的 entry 非法: {entry_raw:?}"))?;
    if !dir.join(&entry_rel).is_file() {
        bail!("manifest.toml 的 entry 指向的文件不存在: {}", entry_raw);
    }

    // 可选 icon
    if let Some(icon) = table
        .get("icon")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let icon_rel = check_rel_path(icon)
            .with_context(|| format!("manifest.toml 的 icon 非法: {icon:?}"))?;
        if !dir.join(&icon_rel).is_file() {
            bail!("manifest.toml 的 icon 指向的文件不存在: {icon}");
        }
    }

    let id = match table
        .get("id")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(id) => {
            validate_id(id)?;
            id.to_string()
        }
        None => {
            let folder = dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("app");
            sanitize_id(folder).ok_or_else(|| {
                anyhow::anyhow!(
                    "目录名 {folder:?} 无法推导出合法应用 ID，请在 manifest.toml 中填写 id（仅 ASCII 字母/数字/-/_）"
                )
            })?
        }
    };

    let version = table
        .get("version")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("0.1.0")
        .to_string();

    Ok(ValidatedManifest {
        id,
        name,
        version,
        runtime,
    })
}

/// 打包目录（校验 manifest、过滤垃圾目录、保留权限位）。
pub fn pack_dir(dir: &Path) -> Result<PackedApp> {
    if !dir.is_dir() {
        bail!("目录不存在: {}", dir.display());
    }
    let manifest = validate_manifest(dir)?;

    let mut rel_files: Vec<PathBuf> = Vec::new();
    collect_files(dir, Path::new(""), &mut rel_files)
        .with_context(|| format!("遍历目录失败: {}", dir.display()))?;
    rel_files.sort();

    if rel_files.is_empty() {
        bail!("目录中没有任何可打包文件: {}", dir.display());
    }

    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    let mut raw_bytes: u64 = 0;
    {
        let mut builder = tar::Builder::new(&mut encoder);
        for rel in &rel_files {
            let abs = dir.join(rel);
            let data = fs::read(&abs).with_context(|| format!("读取文件失败: {}", abs.display()))?;
            raw_bytes += data.len() as u64;
            let mode = file_mode(&fs::metadata(&abs).ok());
            let rel_str = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            let archive_path = format!("{}/{}", manifest.id, rel_str);
            add_entry(&mut builder, &archive_path, &data, mode)?;
        }
        builder.finish().context("完成 tar 归档失败")?;
    }
    let archive = encoder.finish().context("gzip 压缩失败")?;
    Ok(PackedApp {
        app_id: manifest.id,
        name: manifest.name,
        version: manifest.version,
        runtime: manifest.runtime,
        file_count: rel_files.len(),
        raw_bytes,
        archive,
    })
}

/// 递归收集普通文件（剥离符号链接与垃圾目录）。
fn collect_files(root: &Path, rel_dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let abs_dir = root.join(rel_dir);
    let mut entries: Vec<_> = fs::read_dir(&abs_dir)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_excluded(&name) {
            continue;
        }
        let ft = entry.file_type()?;
        let rel = if rel_dir.as_os_str().is_empty() {
            PathBuf::from(&name)
        } else {
            rel_dir.join(&name)
        };
        if ft.is_symlink() {
            eprintln!("[pack] 跳过符号链接: {}", rel.display());
            continue;
        }
        if ft.is_dir() {
            collect_files(root, &rel, out)?;
        } else if ft.is_file() {
            out.push(rel);
        } else {
            eprintln!("[pack] 跳过特殊文件: {}", rel.display());
        }
    }
    Ok(())
}

/// 读取最近的 Cargo.toml 的 `[package]` 元信息；找不到时回退二进制文件名。
pub fn read_project_meta(bin: &Path) -> ProjectMeta {
    let mut dir = std::env::current_dir().ok();
    while let Some(d) = dir {
        let cargo = d.join("Cargo.toml");
        if cargo.is_file() {
            if let Ok(text) = fs::read_to_string(&cargo) {
                if let Ok(v) = toml::from_str::<toml::Value>(&text) {
                    if let Some(name) = v
                        .get("package")
                        .and_then(|p| p.get("name"))
                        .and_then(|s| s.as_str())
                        .filter(|s| !s.trim().is_empty())
                    {
                        let version = v
                            .get("package")
                            .and_then(|p| p.get("version"))
                            .and_then(|s| s.as_str())
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or("0.1.0");
                        return ProjectMeta {
                            name: name.trim().to_string(),
                            version: version.trim().to_string(),
                        };
                    }
                }
            }
        }
        dir = d.parent().map(|p| p.to_path_buf());
    }
    let fallback = bin
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("kidbox-app")
        .to_string();
    ProjectMeta {
        name: fallback,
        version: "0.1.0".to_string(),
    }
}

/// 把 Cargo 编出的 ARM64 二进制在内存中封装为合法 KidBox 应用包：
/// `<id>/manifest.toml`（runtime=native，entry=bin/app）+ `<id>/bin/app`（0755）。
pub fn pack_binary(bin: &Path, project: &ProjectMeta, display_name: Option<&str>) -> Result<PackedApp> {
    if !bin.is_file() {
        bail!(
            "二进制文件不存在: {}（cargo run 是否真的编译成功？）",
            bin.display()
        );
    }
    let data = fs::read(bin).with_context(|| format!("读取二进制失败: {}", bin.display()))?;
    if data.is_empty() {
        bail!("二进制文件为空: {}", bin.display());
    }

    // 友好提示：不是 AArch64 ELF 时仍尝试打包（例如脚本），但给出警告
    if data.len() >= 20 && &data[0..4] == b"\x7fELF" {
        let machine = u16::from_le_bytes([data[18], data[19]]);
        if machine != 183 {
            eprintln!(
                "[pack] 警告: {} 不是 AArch64 ELF（e_machine={machine}），电视棒可能无法直接运行",
                bin.display()
            );
        }
    } else {
        eprintln!(
            "[pack] 警告: {} 不是 ELF 可执行文件，将按 native 入口直接执行",
            bin.display()
        );
    }

    let app_id = sanitize_id(&project.name).ok_or_else(|| {
        anyhow::anyhow!(
            "Cargo 包名 {:?} 无法转为合法应用 ID（仅支持 ASCII 字母/数字/-/_），请在 Cargo.toml 改名",
            project.name
        )
    })?;
    let name = display_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&project.name);

    let manifest = format!(
        "id = {}\nname = {}\nversion = {}\ndescription = \"boxctl run-bin 自动打包的 Cargo 二进制\"\nauthor = \"KidBox Cargo Runner\"\nruntime = \"native\"\nentry = \"bin/app\"\n",
        toml_quote(&app_id),
        toml_quote(name),
        toml_quote(&project.version),
    )
    .into_bytes();

    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    {
        let mut builder = tar::Builder::new(&mut encoder);
        add_entry(
            &mut builder,
            &format!("{app_id}/manifest.toml"),
            &manifest,
            0o644,
        )?;
        add_entry(&mut builder, &format!("{app_id}/bin/app"), &data, 0o755)?;
        builder.finish().context("完成 tar 归档失败")?;
    }
    let archive = encoder.finish().context("gzip 压缩失败")?;

    Ok(PackedApp {
        app_id,
        name: name.to_string(),
        version: project.version.clone(),
        runtime: "native".to_string(),
        file_count: 2,
        raw_bytes: (manifest.len() + data.len()) as u64,
        archive,
    })
}

fn add_entry<W: Write>(
    builder: &mut tar::Builder<W>,
    archive_path: &str,
    data: &[u8],
    mode: u32,
) -> Result<()> {
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Regular);
    header.set_size(data.len() as u64);
    header.set_mode(mode);
    header.set_mtime(0);
    header.set_uid(0);
    header.set_gid(0);
    header.set_cksum();
    builder
        .append_data(&mut header, archive_path, data)
        .with_context(|| format!("写入归档条目失败: {archive_path}"))?;
    Ok(())
}

fn file_mode(meta: &Option<fs::Metadata>) -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.as_ref()
            .map(|m| m.permissions().mode() & 0o777)
            .filter(|m| *m != 0)
            .unwrap_or(0o644)
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        0o644
    }
}

fn toml_quote(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04X}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// 打包 gzip 归档里的条目名集合（测试辅助）。
#[cfg(test)]
use std::collections::BTreeSet;

#[cfg(test)]
fn list_gz_entries(archive: &[u8]) -> BTreeSet<String> {
    let gz = flate2::read::GzDecoder::new(archive);
    let mut tar = tar::Archive::new(gz);
    tar.entries()
        .unwrap()
        .map(|e| e.unwrap().path().unwrap().to_string_lossy().into_owned())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "boxctl-pack-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn pack_dir_filters_junk() {
        let dir = temp_dir("hello");
        fs::write(
            dir.join("manifest.toml"),
            "id = \"hello\"\nname = \"你好\"\nruntime = \"python\"\nentry = \"main.py\"\n",
        )
        .unwrap();
        fs::write(dir.join("main.py"), "print('hi')\n").unwrap();
        fs::create_dir_all(dir.join("sub")).unwrap();
        fs::write(dir.join("sub/data.txt"), "data").unwrap();
        for junk in [".git/HEAD", "target/debug/x", "__pycache__/a.pyc", "node_modules/m/i.js", ".DS_Store"] {
            let p = dir.join(junk);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, "junk").unwrap();
        }

        let packed = pack_dir(&dir).unwrap();
        assert_eq!(packed.app_id, "hello");
        assert_eq!(packed.name, "你好");
        assert_eq!(packed.runtime, "python");
        let names = list_gz_entries(&packed.archive);
        assert!(names.contains("hello/manifest.toml"), "{names:?}");
        assert!(names.contains("hello/main.py"), "{names:?}");
        assert!(names.contains("hello/sub/data.txt"), "{names:?}");
        for n in &names {
            assert!(!n.contains(".git"), "{n}");
            assert!(!n.contains("target"), "{n}");
            assert!(!n.contains("__pycache__"), "{n}");
            assert!(!n.contains("node_modules"), "{n}");
            assert!(!n.contains(".DS_Store"), "{n}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_dir_rejects_bad_manifest() {
        let dir = temp_dir("bad");
        fs::write(
            dir.join("manifest.toml"),
            "id = \"bad\"\nname = \"Bad\"\nruntime = \"python\"\nentry = \"../escape.py\"\n",
        )
        .unwrap();
        assert!(pack_dir(&dir).is_err());
        fs::write(
            dir.join("manifest.toml"),
            "id = \"bad\"\nname = \"Bad\"\nruntime = \"ruby\"\nentry = \"main.py\"\n",
        )
        .unwrap();
        fs::write(dir.join("main.py"), "").unwrap();
        assert!(pack_dir(&dir).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_binary_generates_valid_manifest() {
        let dir = temp_dir("bin");
        let bin = dir.join("my-game");
        fs::write(&bin, b"not-real-elf-but-ok-for-test").unwrap();
        let meta = ProjectMeta {
            name: "my-game".into(),
            version: "0.3.1".into(),
        };
        let packed = pack_binary(&bin, &meta, None).unwrap();
        assert_eq!(packed.app_id, "my-game");
        assert_eq!(packed.runtime, "native");
        let names = list_gz_entries(&packed.archive);
        assert!(names.contains("my-game/manifest.toml"));
        assert!(names.contains("my-game/bin/app"));

        // 解压后 manifest 能被 host 同规则解析，且 entry 存在
        let gz = flate2::read::GzDecoder::new(packed.archive.as_slice());
        let mut tar = tar::Archive::new(gz);
        let out = dir.join("out");
        fs::create_dir_all(&out).unwrap();
        tar.unpack(&out).unwrap();
        let manifest_text = fs::read_to_string(out.join("my-game/manifest.toml")).unwrap();
        let v: toml::Value = toml::from_str(&manifest_text).unwrap();
        assert_eq!(v["id"].as_str(), Some("my-game"));
        assert_eq!(v["runtime"].as_str(), Some("native"));
        assert_eq!(v["entry"].as_str(), Some("bin/app"));
        assert_eq!(v["version"].as_str(), Some("0.3.1"));
        assert!(out.join("my-game/bin/app").is_file());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(out.join("my-game/bin/app"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o755, "二进制应保留可执行权限");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn id_sanitize() {
        assert_eq!(sanitize_id("hello-py").as_deref(), Some("hello-py"));
        assert_eq!(sanitize_id("My App 2!").as_deref(), Some("My-App-2"));
        assert_eq!(sanitize_id("中文目录"), None);
        assert!(validate_id("a/b").is_err());
    }
}
