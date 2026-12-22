//! `.kbm` 模型资产清单（为 M4.3 多难度/风格权重打包预留统一入口）。

use crate::nn::ActorNet;
use crate::weights::{KbmFile, WeightError};
use std::fs;
use std::path::{Path, PathBuf};

/// `.kbm` 资产摘要信息（来自文件头元数据 + 参数统计）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub path: PathBuf,
    pub file_name: String,
    pub name: String,
    pub scenario: String,
    pub description: String,
    pub params: usize,
    pub meta: String,
}

/// 读取 `.kbm` 摘要（解析并校验全部张量）。
pub fn inspect_kbm(path: impl AsRef<Path>) -> Result<ModelInfo, WeightError> {
    let path = path.as_ref();
    let file = KbmFile::read_file(path)?;
    Ok(info_from_file(path, &file))
}

fn info_from_file(path: &Path, file: &KbmFile) -> ModelInfo {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_string();
    let stem = path
        .file_stem()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_string();
    ModelInfo {
        path: path.to_path_buf(),
        file_name,
        name: file.meta_value("name").unwrap_or(&stem).to_string(),
        scenario: file.meta_value("scenario").unwrap_or("").to_string(),
        description: file.meta_value("description").unwrap_or("").to_string(),
        params: file.param_count(),
        meta: file.meta.clone(),
    }
}

/// 列出目录下所有有效 `.kbm` 模型，按 `name` 排序（无法解析的文件忽略）。
pub fn list_models(dir: impl AsRef<Path>) -> Vec<ModelInfo> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        let is_kbm = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("kbm"))
            .unwrap_or(false);
        if !is_kbm {
            continue;
        }
        if let Ok(info) = inspect_kbm(&path) {
            out.push(info);
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.file_name.cmp(&b.file_name)));
    out
}

/// 按「直接路径 → 目录下 `<query>.kbm` → 目录内模型 `name` 元数据」解析模型路径。
pub fn resolve_model(dir: impl AsRef<Path>, query: &str) -> Option<PathBuf> {
    let dir = dir.as_ref();
    let direct = PathBuf::from(query);
    if direct.is_file() {
        return Some(direct);
    }
    let as_file = dir.join(format!("{query}.kbm"));
    if as_file.is_file() {
        return Some(as_file);
    }
    list_models(dir)
        .into_iter()
        .find(|m| m.name == query || m.file_name == query)
        .map(|m| m.path)
}

/// 解析并加载模型为可执行 `ActorNet`。
pub fn load_model(path: impl AsRef<Path>) -> Result<ActorNet, WeightError> {
    ActorNet::from_path(path)
}
