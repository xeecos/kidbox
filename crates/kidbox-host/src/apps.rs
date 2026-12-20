//! 应用仓库管理：扫描、校验、读取封面、安全解压安装与卸载。
//!
//! 目录约定：
//! ```text
//! <data_dir>/
//!   apps/
//!     <app_id>/
//!       manifest.toml
//!       <entry>            # native 可执行文件 / python 脚本 / lua 脚本
//!       icon.png           # 可选封面
//!   tmp/                   # 解压与备份暂存（与 apps/ 同一文件系统，保证 rename 原子性）
//! ```
//!
//! 安全约束：所有来自 manifest 或压缩包的路径都必须通过 [`validate_rel_path`]，
//! 任何包含 `..`、绝对路径、符号链接/硬链接的条目都会被拒绝。

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// 解压后允许的最大总字节数（防 zip bomb）。
const MAX_UNCOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;
/// 压缩包内允许的最大条目数。
const MAX_ARCHIVE_ENTRIES: usize = 5000;
/// manifest.toml 大小上限。
const MAX_MANIFEST_BYTES: u64 = 256 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RuntimeKind {
    /// 直接执行的本地可执行文件（Unix 上自动补 `+x`）。
    Native,
    /// 通过 `python3 <entry>` 运行。
    Python,
    /// 通过 `lua <entry>` 运行。
    Lua,
}

impl std::fmt::Display for RuntimeKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RuntimeKind::Native => "native",
            RuntimeKind::Python => "python",
            RuntimeKind::Lua => "lua",
        })
    }
}

fn default_version() -> String {
    "0.1.0".to_string()
}

/// `<app>/manifest.toml` 的结构。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppManifest {
    /// 应用唯一 ID；安装时若缺省则取压缩包内唯一顶层目录名。
    #[serde(default)]
    pub id: Option<String>,
    /// 展示名。
    pub name: String,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub author: String,
    /// 运行方式。
    pub runtime: RuntimeKind,
    /// 入口文件，相对应用目录的路径（如 `bin/app`、`main.py`、`main.lua`）。
    pub entry: String,
    /// 可选封面图片，相对应用目录的路径。
    #[serde(default)]
    pub icon: Option<String>,
}

/// 对外（HTTP API / 界面）展示的应用信息。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AppInfo {
    pub id: String,
    pub name: String,
    pub version: String,
    pub runtime: RuntimeKind,
    pub description: String,
    pub author: String,
    pub entry: String,
    pub icon: Option<String>,
}

/// 封面图片字节 + MIME 类型。
#[derive(Debug, Clone)]
pub struct CoverImage {
    pub bytes: Vec<u8>,
    pub content_type: &'static str,
}

/// 应用仓库，线程安全（所有方法只读 `&self`，可包在 `Arc` 中跨线程共享）。
#[derive(Debug)]
pub struct AppRepository {
    data_dir: PathBuf,
    apps_dir: PathBuf,
    tmp_dir: PathBuf,
}

impl AppRepository {
    pub fn new(data_dir: impl Into<PathBuf>) -> Result<Self> {
        let data_dir = data_dir.into();
        let apps_dir = data_dir.join("apps");
        let tmp_dir = data_dir.join("tmp");
        fs::create_dir_all(&apps_dir)
            .with_context(|| format!("无法创建应用目录: {}", apps_dir.display()))?;
        fs::create_dir_all(&tmp_dir)
            .with_context(|| format!("无法创建临时目录: {}", tmp_dir.display()))?;
        Ok(Self {
            data_dir,
            apps_dir,
            tmp_dir,
        })
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    #[allow(dead_code)] // 供阶段 3 / 测试使用
    pub fn apps_dir(&self) -> &Path {
        &self.apps_dir
    }

    /// 校验应用 ID：1..=64 个字符，仅允许 ASCII 字母、数字、`-`、`_`。
    /// 拒绝 `.`、`..`、路径分隔符和其他可能造成目录穿越的字符。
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

    /// 扫描 `<data_dir>/apps/` 下所有带合法 `manifest.toml` 的应用。
    /// 单个应用损坏不会影响其他应用（打印警告后跳过）。
    pub fn list_apps(&self) -> Result<Vec<AppInfo>> {
        let mut apps = Vec::new();
        let entries = match fs::read_dir(&self.apps_dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(apps),
            Err(e) => {
                return Err(e).with_context(|| format!("读取应用目录失败: {}", self.apps_dir.display()))
            }
        };

        for entry in entries {
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("[apps] 读取目录项失败: {e}");
                    continue;
                }
            };
            let file_type = match entry.file_type() {
                Ok(t) => t,
                Err(_) => continue,
            };
            if !file_type.is_dir() {
                continue; // 忽略普通文件（比如 .DS_Store）与符号链接
            }
            let dir_name = entry.file_name();
            let Some(folder_id) = dir_name.to_str() else {
                continue;
            };
            if folder_id.starts_with('.') {
                continue; // 隐藏目录/暂存目录
            }
            let dir = entry.path();
            match self.read_app_info(&dir, folder_id) {
                Ok(info) => apps.push(info),
                Err(e) => {
                    eprintln!("[apps] 跳过无效应用 {folder_id}: {e:#}");
                }
            }
        }

        apps.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()).then_with(|| a.id.cmp(&b.id)));
        Ok(apps)
    }

    /// 读取单个应用信息。
    pub fn get_app(&self, id: &str) -> Result<AppInfo> {
        let dir = self.app_dir(id)?;
        if !dir.is_dir() {
            bail!("应用不存在: {id}");
        }
        self.read_app_info(&dir, id)
    }

    /// 解析应用运行所需的 (信息, 应用目录, 入口文件绝对路径)。
    pub fn resolve_app(&self, id: &str) -> Result<(AppInfo, PathBuf, PathBuf)> {
        let info = self.get_app(id)?;
        let dir = self.app_dir(id)?;
        let entry_abs = safe_join(&dir, &info.entry)
            .with_context(|| format!("应用 {id} 的入口路径非法: {}", info.entry))?;
        if !entry_abs.is_file() {
            bail!("应用 {id} 的入口文件不存在: {}", entry_abs.display());
        }
        Ok((info, dir, entry_abs))
    }

    /// 读取封面图片字节；未配置封面或文件不存在返回 `Ok(None)`。
    pub fn read_cover(&self, id: &str) -> Result<Option<CoverImage>> {
        let dir = self.app_dir(id)?;
        if !dir.is_dir() {
            bail!("应用不存在: {id}");
        }
        let manifest = self.read_manifest(&dir)?;
        let Some(icon_rel) = manifest.icon.as_deref() else {
            return Ok(None);
        };
        let icon_abs = safe_join(&dir, icon_rel)?;
        if !icon_abs.is_file() {
            return Ok(None);
        }
        let bytes = fs::read(&icon_abs)
            .with_context(|| format!("读取封面失败: {}", icon_abs.display()))?;
        let content_type = mime_for_icon(icon_rel);
        Ok(Some(CoverImage { bytes, content_type }))
    }

    /// 卸载应用：删除 `<data_dir>/apps/<id>`。应用不存在返回错误。
    pub fn remove_app(&self, id: &str) -> Result<()> {
        Self::validate_id(id)?;
        let dir = self.apps_dir.join(id);
        let meta = match fs::symlink_metadata(&dir) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                bail!("应用不存在: {id}")
            }
            Err(e) => return Err(e).with_context(|| format!("读取应用目录失败: {}", dir.display())),
        };
        if meta.file_type().is_symlink() || meta.is_file() {
            fs::remove_file(&dir).with_context(|| format!("删除失败: {}", dir.display()))?;
        } else {
            fs::remove_dir_all(&dir).with_context(|| format!("删除失败: {}", dir.display()))?;
        }
        Ok(())
    }

    /// 从 `.tar.gz` 字节流安全解压并原子替换安装。
    ///
    /// 支持两种归档布局：
    /// - `manifest.toml` 直接位于压缩包根目录；
    /// - 压缩包内只有一个顶层目录，`manifest.toml` 位于该目录内（常见于 `tar czf x.tar.gz myapp/`）。
    pub fn install_from_tar_gz(&self, bytes: &[u8]) -> Result<AppInfo> {
        if bytes.is_empty() {
            bail!("上传内容为空");
        }
        let stamp = unique_stamp();
        let work_dir = self.tmp_dir.join(format!("install-{stamp}"));
        // 确保干净的工作目录
        if work_dir.exists() {
            let _ = remove_path(&work_dir);
        }
        fs::create_dir_all(&work_dir)
            .with_context(|| format!("创建暂存目录失败: {}", work_dir.display()))?;

        let result = (|| -> Result<AppInfo> {
            let extract_dir = work_dir.join("extract");
            fs::create_dir_all(&extract_dir)?;
            extract_tar_gz_safely(bytes, &extract_dir)?;

            // 定位 manifest.toml 所在根目录
            let root = if extract_dir.join("manifest.toml").is_file() {
                extract_dir.clone()
            } else {
                let mut dirs: Vec<PathBuf> = Vec::new();
                for entry in fs::read_dir(&extract_dir)? {
                    let entry = entry?;
                    if entry.file_type()?.is_dir() && entry.path().join("manifest.toml").is_file() {
                        dirs.push(entry.path());
                    }
                }
                match dirs.len() {
                    1 => dirs.remove(0),
                    0 => bail!("压缩包内未找到 manifest.toml（应位于根目录或唯一顶层目录内）"),
                    _ => bail!("压缩包有多个包含 manifest.toml 的顶层目录，无法确定要安装的应用"),
                }
            };

            let manifest = self.read_manifest(&root)?;
            // 决定应用 ID：manifest.id 优先，否则取唯一顶层目录名
            let id = match manifest.id.as_deref() {
                Some(s) => {
                    Self::validate_id(s)?;
                    s.to_string()
                }
                None => {
                    let folder = root
                        .file_name()
                        .and_then(|n| n.to_str())
                        .ok_or_else(|| anyhow::anyhow!("manifest.toml 缺少 id 字段，且无法从目录名推导"))?;
                    if root == extract_dir {
                        bail!("manifest.toml 缺少 id 字段（压缩包根目录布局必须显式写 id）");
                    }
                    Self::validate_id(folder)?;
                    folder.to_string()
                }
            };
            let info = validate_manifest(&root, &id, &manifest)?;

            // 原子替换 apps/<id>
            let target = self.apps_dir.join(&id);
            let backup = self.tmp_dir.join(format!("backup-{id}-{stamp}"));
            let had_old = target.exists();
            if had_old {
                fs::rename(&target, &backup)
                    .with_context(|| format!("备份旧版本失败（是否有进程占用？）: {}", target.display()))?;
            }
            match fs::rename(&root, &target) {
                Ok(()) => {
                    if had_old {
                        let _ = remove_path(&backup);
                    }
                    Ok(info)
                }
                Err(e) => {
                    if had_old {
                        let _ = fs::rename(&backup, &target);
                    }
                    Err(e).with_context(|| format!("安装应用失败: {}", target.display()))
                }
            }
        })();

        // 清理暂存目录（root 被 rename 走后这里只剩空壳或残留）
        let _ = remove_path(&work_dir);
        result
    }

    // ---------- 内部辅助 ----------

    fn app_dir(&self, id: &str) -> Result<PathBuf> {
        Self::validate_id(id)?;
        Ok(self.apps_dir.join(id))
    }

    fn read_manifest(&self, app_dir: &Path) -> Result<AppManifest> {
        let path = app_dir.join("manifest.toml");
        let meta = fs::metadata(&path).with_context(|| format!("缺少 manifest.toml: {}", path.display()))?;
        if meta.len() > MAX_MANIFEST_BYTES {
            bail!("manifest.toml 过大（{} 字节，上限 {} 字节）", meta.len(), MAX_MANIFEST_BYTES);
        }
        let mut text = String::new();
        File::open(&path)
            .with_context(|| format!("打开 manifest.toml 失败: {}", path.display()))?
            .read_to_string(&mut text)
            .with_context(|| format!("manifest.toml 不是合法 UTF-8: {}", path.display()))?;
        let manifest: AppManifest =
            toml::from_str(&text).with_context(|| format!("解析 manifest.toml 失败: {}", path.display()))?;
        Ok(manifest)
    }

    fn read_app_info(&self, dir: &Path, folder_id: &str) -> Result<AppInfo> {
        Self::validate_id(folder_id)?;
        let manifest = self.read_manifest(dir)?;
        if let Some(mid) = manifest.id.as_deref() {
            if mid != folder_id {
                bail!("manifest.toml 的 id ({mid}) 与目录名 ({folder_id}) 不一致");
            }
        }
        validate_manifest(dir, folder_id, &manifest)
    }
}

/// 校验 manifest 并构造 [`AppInfo`]。
fn validate_manifest(dir: &Path, id: &str, manifest: &AppManifest) -> Result<AppInfo> {
    AppRepository::validate_id(id)?;
    let name = manifest.name.trim();
    if name.is_empty() {
        bail!("manifest.toml 的 name 不能为空");
    }
    if name.chars().count() > 100 {
        bail!("manifest.toml 的 name 过长（最多 100 字符）");
    }

    // 入口路径校验
    let entry_rel = normalize_rel_path(&manifest.entry)
        .with_context(|| format!("manifest.toml 的 entry 非法: {:?}", manifest.entry))?;
    let entry_abs = dir.join(&entry_rel);
    if !entry_abs.is_file() {
        bail!(
            "manifest.toml 的 entry 指向的文件不存在: {}",
            entry_abs.display()
        );
    }

    // 封面路径校验（可选）
    let icon_rel = match manifest.icon.as_deref() {
        Some(raw) if !raw.trim().is_empty() => {
            let rel = normalize_rel_path(raw)
                .with_context(|| format!("manifest.toml 的 icon 非法: {:?}", raw))?;
            let abs = dir.join(&rel);
            if !abs.is_file() {
                bail!("manifest.toml 的 icon 指向的文件不存在: {}", abs.display());
            }
            Some(path_to_slash_string(&rel))
        }
        _ => None,
    };

    let description = manifest.description.trim().to_string();
    let author = manifest.author.trim().to_string();
    let version = if manifest.version.trim().is_empty() {
        default_version()
    } else {
        manifest.version.trim().to_string()
    };

    Ok(AppInfo {
        id: id.to_string(),
        name: name.to_string(),
        version,
        runtime: manifest.runtime,
        description,
        author,
        entry: path_to_slash_string(&entry_rel),
        icon: icon_rel,
    })
}

fn extract_tar_gz_safely(bytes: &[u8], dest: &Path) -> Result<()> {
    let decoder = flate2::read::GzDecoder::new(std::io::Cursor::new(bytes));
    let mut archive = tar::Archive::new(decoder);
    let entries = archive.entries().context("不是合法的 .tar.gz 压缩包")?;

    let mut count: usize = 0;
    let mut total: u64 = 0;
    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();

    for entry in entries {
        let mut entry = entry.context("读取压缩包条目失败")?;
        count += 1;
        if count > MAX_ARCHIVE_ENTRIES {
            bail!("压缩包条目过多（上限 {MAX_ARCHIVE_ENTRIES}）");
        }

        let entry_type = entry.header().entry_type();
        if !entry_type.is_file() && !entry_type.is_dir() {
            bail!("压缩包含不支持的文件类型（符号链接/硬链接/设备节点等被禁止）");
        }

        let raw_path = entry.path().context("压缩包条目路径非法")?.into_owned();
        // 先做字符串级校验（拒绝 ..、绝对路径、Windows 盘符、冒号注入），再交给 unpack_in 落盘
        let safe_rel = validate_rel_path(&raw_path)?;

        let size = entry.header().size().unwrap_or(0);
        total = total
            .checked_add(size)
            .ok_or_else(|| anyhow::anyhow!("压缩包解压后体积溢出"))?;
        if total > MAX_UNCOMPRESSED_BYTES {
            bail!(
                "压缩包解压后体积超过上限（{} MiB）",
                MAX_UNCOMPRESSED_BYTES / 1024 / 1024
            );
        }

        // 防止同名条目覆盖（重复条目可能是恶意构造）
        if !seen.insert(safe_rel.clone()) {
            bail!("压缩包含重复路径: {}", safe_rel.display());
        }

        let unpacked = entry
            .unpack_in(dest)
            .with_context(|| format!("解压条目失败: {}", safe_rel.display()))?;
        if !unpacked {
            bail!("检测到越界路径，拒绝安装: {}", safe_rel.display());
        }
    }

    if count == 0 {
        bail!("压缩包为空");
    }

    // 兜底审计：解压后确认没有符号链接、所有真实路径都在 dest 内
    audit_extracted_tree(dest)?;
    Ok(())
}

fn audit_extracted_tree(root: &Path) -> Result<()> {
    let root_canon = fs::canonicalize(root)
        .with_context(|| format!("规范化解压目录失败: {}", root.display()))?;
    let mut stack = vec![root.to_path_buf()];
    let mut visited: usize = 0;
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir)? {
            visited += 1;
            if visited > MAX_ARCHIVE_ENTRIES * 2 {
                bail!("解压后文件数量异常");
            }
            let entry = entry?;
            let ft = entry.file_type()?;
            if ft.is_symlink() {
                bail!("检测到符号链接，拒绝安装: {}", entry.path().display());
            }
            if ft.is_dir() {
                stack.push(entry.path());
            } else if ft.is_file() {
                let p = entry.path();
                let canon = fs::canonicalize(&p)?;
                if !canon.starts_with(&root_canon) {
                    bail!("检测到越界文件，拒绝安装: {}", p.display());
                }
            } else {
                bail!("检测到特殊文件，拒绝安装: {}", entry.path().display());
            }
        }
    }
    Ok(())
}

/// 校验并规范化相对路径（字符串形式）：拒绝空串、绝对路径、`..`、冒号与 NUL。
/// 返回仅由 Normal 组件组成的相对路径。
pub fn normalize_rel_path(rel: &str) -> Result<PathBuf> {
    if rel.trim().is_empty() {
        bail!("路径为空");
    }
    if rel.contains('\0') {
        bail!("路径包含 NUL 字符");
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
            bail!("路径穿越被拦截（包含 ..）: {rel}");
        }
        if seg.contains(':') {
            bail!("路径包含非法字符 ':' : {rel}");
        }
        out.push(seg);
    }
    if out.as_os_str().is_empty() {
        bail!("路径为空: {rel}");
    }
    Ok(out)
}

/// 对 `Path` 形式路径做同样的安全校验。
pub fn validate_rel_path(path: &Path) -> Result<PathBuf> {
    let s = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("路径不是合法 UTF-8: {}", path.display()))?;
    let normalized = normalize_rel_path(s)?;
    // 再按平台 Path 组件检查一次（防御 Windows 前缀等）
    for comp in normalized.components() {
        match comp {
            Component::Normal(_) => {}
            _ => bail!("非法路径: {s}"),
        }
    }
    Ok(normalized)
}

/// 安全拼接：`root + 已校验相对路径`。
pub fn safe_join(root: &Path, rel: &str) -> Result<PathBuf> {
    let normalized = normalize_rel_path(rel)?;
    let joined = root.join(&normalized);
    Ok(joined)
}

fn path_to_slash_string(p: &Path) -> String {
    p.components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn mime_for_icon(path: &str) -> &'static str {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".png") {
        "image/png"
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "image/jpeg"
    } else if lower.ends_with(".webp") {
        "image/webp"
    } else if lower.ends_with(".gif") {
        "image/gif"
    } else if lower.ends_with(".svg") {
        "image/svg+xml"
    } else if lower.ends_with(".bmp") {
        "image/bmp"
    } else {
        "application/octet-stream"
    }
}

fn unique_stamp() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{}-{}-{}", std::process::id(), nanos, n)
}

/// 删除文件/目录/符号链接（不跟随符号链接）。
fn remove_path(path: &Path) -> std::io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || meta.is_file() {
                fs::remove_file(path)
            } else {
                fs::remove_dir_all(path)
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn temp_data_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("kidbox-apps-test-{tag}-{}", unique_stamp()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_tar_gz(files: &[(&str, &[u8])]) -> Vec<u8> {
        let encoder = GzEncoder::new(Vec::new(), Compression::fast());
        let mut builder = tar::Builder::new(encoder);
        for (path, data) in files {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder.append_data(&mut header, path, *data).unwrap();
        }
        let encoder = builder.into_inner().unwrap();
        encoder.finish().unwrap()
    }

    fn manifest_toml(id: &str, runtime: &str, entry: &str) -> Vec<u8> {
        format!(
            "id = \"{id}\"\nname = \"测试应用\"\nversion = \"1.0.0\"\nruntime = \"{runtime}\"\nentry = \"{entry}\"\n"
        )
        .into_bytes()
    }

    #[test]
    fn path_traversal_is_rejected() {
        for bad in [
            "../evil",
            "a/../../evil",
            "/etc/passwd",
            "..\\evil",
            "a\\..\\..\\evil",
            "",
            "C:/windows/system32",
            "a/b\0c",
        ] {
            assert!(normalize_rel_path(bad).is_err(), "应拒绝非法路径: {bad:?}");
        }
        assert_eq!(normalize_rel_path("bin/app").unwrap(), PathBuf::from("bin/app"));
        assert_eq!(normalize_rel_path("./a/b.txt").unwrap(), PathBuf::from("a/b.txt"));
        assert_eq!(safe_join(Path::new("/root"), "a/b").unwrap(), PathBuf::from("/root/a/b"));
    }

    #[test]
    fn install_list_cover_and_remove() {
        let data = temp_data_dir("install");
        let repo = AppRepository::new(&data).unwrap();
        let manifest_with_icon = "id = \"hello\"\nname = \"测试应用\"\nversion = \"1.0.0\"\nruntime = \"python\"\nentry = \"main.py\"\nicon = \"icon.png\"\n";
        let archive = make_tar_gz(&[
            ("manifest.toml", manifest_with_icon.as_bytes()),
            ("main.py", b"print('hi')\n"),
            ("icon.png", b"\x89PNG\r\n\x1a\nfake"),
        ]);
        let info = repo.install_from_tar_gz(&archive).unwrap();
        assert_eq!(info.id, "hello");
        assert_eq!(info.runtime, RuntimeKind::Python);
        assert_eq!(info.icon.as_deref(), Some("icon.png"));

        let list = repo.list_apps().unwrap();
        assert_eq!(list.len(), 1);
        let cover = repo.read_cover("hello").unwrap().unwrap();
        assert_eq!(cover.content_type, "image/png");
        assert_eq!(cover.bytes, b"\x89PNG\r\n\x1a\nfake");

        // 再次安装同 ID：原子替换
        let archive2 = make_tar_gz(&[
            ("manifest.toml", &manifest_toml("hello", "python", "main.py")),
            ("main.py", b"print('v2')\n"),
        ]);
        let info2 = repo.install_from_tar_gz(&archive2).unwrap();
        assert_eq!(info2.id, "hello");
        assert!(!repo.read_cover("hello").unwrap().is_some());
        assert_eq!(fs::read_to_string(data.join("apps/hello/main.py")).unwrap(), "print('v2')\n");

        repo.remove_app("hello").unwrap();
        assert!(repo.list_apps().unwrap().is_empty());
        assert!(repo.remove_app("hello").is_err());

        let _ = fs::remove_dir_all(&data);
    }

    #[test]
    fn install_with_single_top_dir_and_no_manifest_id() {
        let data = temp_data_dir("topdir");
        let repo = AppRepository::new(&data).unwrap();
        let manifest = b"name = \"DirApp\"\nruntime = \"lua\"\nentry = \"main.lua\"\n";
        let archive = make_tar_gz(&[
            ("mydir/manifest.toml", manifest.as_slice()),
            ("mydir/main.lua", b"print('lua')\n"),
        ]);
        let info = repo.install_from_tar_gz(&archive).unwrap();
        assert_eq!(info.id, "mydir");
        assert_eq!(info.runtime, RuntimeKind::Lua);
        let _ = fs::remove_dir_all(&data);
    }

    /// 手工拼一个原始 tar 包（绕过 tar::Builder 对 `..` 路径的预检查），
    /// 用来真实测试解压器的路径穿越拦截。
    fn make_raw_tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut tar_bytes: Vec<u8> = Vec::new();
        for (name, data) in entries {
            let mut header = [0u8; 512];
            let name_bytes = name.as_bytes();
            header[..name_bytes.len()].copy_from_slice(name_bytes);
            // mode
            header[100..108].copy_from_slice(b"0000644\0");
            // uid / gid
            header[108..116].copy_from_slice(b"0000000\0");
            header[116..124].copy_from_slice(b"0000000\0");
            // size (octal, 11 位 + NUL)
            let size = format!("{:011o}\0", data.len());
            header[124..136].copy_from_slice(size.as_bytes());
            // mtime
            header[136..148].copy_from_slice(b"00000000000\0");
            // checksum 先填空格
            header[148..156].copy_from_slice(b"        ");
            // typeflag '0' regular file
            header[156] = b'0';
            // ustar magic + version
            header[257..263].copy_from_slice(b"ustar\0");
            header[263..265].copy_from_slice(b"00");
            let sum: u32 = header.iter().map(|&b| b as u32).sum();
            let chk = format!("{sum:06o}\0 ");
            header[148..156].copy_from_slice(chk.as_bytes());
            tar_bytes.extend_from_slice(&header);
            tar_bytes.extend_from_slice(data);
            let pad = (512 - (data.len() % 512)) % 512;
            tar_bytes.extend(std::iter::repeat(0u8).take(pad));
        }
        // tar 结束标记：两个全零块
        tar_bytes.extend(std::iter::repeat(0u8).take(1024));

        let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(&tar_bytes).unwrap();
        encoder.finish().unwrap()
    }

    #[test]
    fn install_rejects_traversal_entry() {
        let data = temp_data_dir("evil");
        let repo = AppRepository::new(&data).unwrap();
        let manifest = manifest_toml("evil", "native", "bin/app");
        let archive = make_raw_tar_gz(&[
            ("manifest.toml", manifest.as_slice()),
            ("bin/app", b"#!/bin/sh\n"),
            ("../escape.txt", b"pwned"),
        ]);
        let err = repo.install_from_tar_gz(&archive).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("拦截") || msg.contains("非法"), "{msg}");
        // 不能留下半成品目录，也不能在 data_dir 外写出文件
        assert!(!data.join("apps/evil").exists());
        assert!(!data.join("escape.txt").exists());
        assert!(repo.list_apps().unwrap().is_empty());
        let _ = fs::remove_dir_all(&data);
    }

    #[test]
    fn install_rejects_symlink_entry() {
        let data = temp_data_dir("symlink");
        let repo = AppRepository::new(&data).unwrap();
        let encoder = GzEncoder::new(Vec::new(), Compression::fast());
        let mut builder = tar::Builder::new(encoder);
        let manifest = manifest_toml("linkapp", "native", "bin/app");
        let mut h = tar::Header::new_gnu();
        h.set_size(manifest.len() as u64);
        h.set_mode(0o644);
        h.set_cksum();
        builder.append_data(&mut h, "manifest.toml", manifest.as_slice()).unwrap();
        let mut h = tar::Header::new_gnu();
        h.set_entry_type(tar::EntryType::Symlink);
        h.set_size(0);
        h.set_mode(0o777);
        builder.append_link(&mut h, "bin/app", "/bin/sh").unwrap();
        let archive = builder.into_inner().unwrap().finish().unwrap();

        let err = repo.install_from_tar_gz(&archive).unwrap_err();
        assert!(format!("{err:#}").contains("不支持"), "{err:#}");
        let _ = fs::remove_dir_all(&data);
    }

    #[test]
    fn bad_app_id_rejected() {
        for bad in ["", ".", "..", "a/b", "a b", "应用", "a\\b"] {
            assert!(AppRepository::validate_id(bad).is_err(), "应拒绝 {bad:?}");
        }
        for ok in ["hello", "app-1", "My_App2"] {
            assert!(AppRepository::validate_id(ok).is_ok());
        }
    }
}
