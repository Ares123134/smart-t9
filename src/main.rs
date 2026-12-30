#![windows_subsystem = "windows"]

use smart_t9::install;
use smart_t9::model::LanguageModel;
use smart_t9::win_hook;
use std::env;
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(feature = "embed-model")]
static EMBEDDED_MODEL: &[u8] = include_bytes!("../data/model.bin");

fn main() {
    // Handles --uninstall, --no-install, --install-silent, and first-run self-install to %LOCALAPPDATA%\smart-t9\.
    if install::handle_cli_or_install() {
        return;
    }

    let base_dir = if install::is_running_from_install_dir() {
        install::install_dir()
    } else {
        env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."))
    };

    #[cfg(feature = "embed-model")]
    let model = {
        let external = [
            base_dir.join("data").join("model.bin"),
            base_dir.join("data").join("model_v4.bin"),
            base_dir.join("data").join("model_v3.bin"),
        ];
        if let Some(ext) = external.into_iter().find(|p| p.exists()) {
            LanguageModel::load(&ext)
                .or_else(|_| LanguageModel::from_static_bytes(EMBEDDED_MODEL))
                .unwrap_or_else(|_| LanguageModel::empty())
        } else {
            LanguageModel::from_static_bytes(EMBEDDED_MODEL).unwrap_or_else(|_| LanguageModel::empty())
        }
    };

    #[cfg(not(feature = "embed-model"))]
    let model = {
        let candidates = [
            base_dir.join("data").join("model.bin"),
            base_dir.join("data").join("model_v4.bin"),
            base_dir.join("data").join("model_v3.bin"),
            base_dir.join("model.bin"),
            base_dir.join("model_v4.bin"),
            base_dir.join("model_v3.bin"),
            PathBuf::from("data/model.bin"),
            PathBuf::from("data/model_v4.bin"),
            PathBuf::from("data/model_v3.bin"),
        ];
        candidates
            .into_iter()
            .find(|p| p.exists())
            .and_then(|p| LanguageModel::load(&p).ok())
            .unwrap_or_else(LanguageModel::empty)
    };

    let _ = win_hook::run_daemon_with_model(base_dir, Arc::new(model), false);
}
