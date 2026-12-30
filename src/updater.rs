//! Lightweight zero-dependency GitHub Releases updater using built-in WinHTTP.
//!
//! Privacy guarantee:
//! - Sends ZERO user data, HWID, stats, or text — only a standard anonymous
//!   `GET /repos/AresW-dev/smart-t9/releases/latest` request (toggleable via `check_updates = false`).
//! - Verifies downloaded `.exe` size, PE `MZ` header, and SHA-256 checksum from release notes.

use std::env;
use std::ffi::{c_void, OsStr};
use std::fs::{self, File};
use std::io::Write;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Networking::WinHttp::{
    WinHttpCloseHandle, WinHttpConnect, WinHttpOpen, WinHttpOpenRequest, WinHttpQueryDataAvailable,
    WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse, WinHttpSendRequest, WinHttpSetTimeouts,
    WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_ACCESS_TYPE_NAMED_PROXY, WINHTTP_FLAG_SECURE,
    WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE,
};

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
const API_HOST: &str = "api.github.com";
const API_PATH: &str = "/repos/AresW-dev/smart-t9/releases/latest";
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const DETACHED_PROCESS: u32 = 0x0000_0008;

#[derive(Debug, Clone)]
pub struct UpdateInfo {
    pub version: String,
    pub tag: String,
    pub download_url: String,
    pub expected_sha256: String,
}

fn wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
}

pub fn parse_semver(s: &str) -> Option<(u32, u32, u32)> {
    let clean = s.trim().trim_start_matches(['v', 'V']);
    let mut parts = clean.split(['.', '-', '+']);
    let maj = parts.next()?.parse::<u32>().ok()?;
    let min = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    let pat = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    Some((maj, min, pat))
}

pub fn is_newer_version(remote: &str, local: &str) -> bool {
    match (parse_semver(remote), parse_semver(local)) {
        (Some(r), Some(l)) => r > l,
        _ => false,
    }
}

fn split_https_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("https://")?;
    match rest.find('/') {
        Some(idx) => Some((&rest[..idx], &rest[idx..])),
        None => Some((rest, "/")),
    }
}

fn env_proxy_server() -> Option<String> {
    for name in ["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"] {
        if let Ok(val) = env::var(name) {
            let t = val.trim();
            if !t.is_empty() {
                let stripped = t
                    .strip_prefix("http://")
                    .or_else(|| t.strip_prefix("https://"))
                    .unwrap_or(t)
                    .trim_end_matches('/');
                return Some(stripped.to_string());
            }
        }
    }
    None
}

fn http_get_once_progress(
    host: &str,
    path: &str,
    accept: &str,
    max_bytes: usize,
    proxy: Option<&str>,
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<Vec<u8>, String> {
    let ua = wide(&format!("smart-t9/{CURRENT_VERSION}"));
    let (access_type, proxy_w) = match proxy {
        Some(p) => (WINHTTP_ACCESS_TYPE_NAMED_PROXY, Some(wide(p))),
        None => (WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, None),
    };
    let proxy_ptr = proxy_w.as_ref().map(|w| w.as_ptr()).unwrap_or(null());

    unsafe {
        let session = WinHttpOpen(ua.as_ptr(), access_type, proxy_ptr, null(), 0);
        if session.is_null() {
            return Err("WinHttpOpen failed".into());
        }
        WinHttpSetTimeouts(session, 8_000, 8_000, 15_000, 45_000);

        let host_w = wide(host);
        let connect = WinHttpConnect(session, host_w.as_ptr(), 443, 0);
        if connect.is_null() {
            WinHttpCloseHandle(session);
            return Err("WinHttpConnect failed".into());
        }

        let verb = wide("GET");
        let path_w = wide(path);
        let req = WinHttpOpenRequest(
            connect,
            verb.as_ptr(),
            path_w.as_ptr(),
            null(),
            null(),
            null(),
            WINHTTP_FLAG_SECURE,
        );
        if req.is_null() {
            WinHttpCloseHandle(connect);
            WinHttpCloseHandle(session);
            return Err("WinHttpOpenRequest failed".into());
        }

        let headers = wide(&format!("Accept: {accept}\r\n"));
        let sent = WinHttpSendRequest(req, headers.as_ptr(), u32::MAX, null(), 0, 0, 0);
        if sent == 0 || WinHttpReceiveResponse(req, null_mut()) == 0 {
            WinHttpCloseHandle(req);
            WinHttpCloseHandle(connect);
            WinHttpCloseHandle(session);
            return Err("HTTP request failed".into());
        }

        let mut status: u32 = 0;
        let mut status_len = std::mem::size_of::<u32>() as u32;
        WinHttpQueryHeaders(
            req,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            null(),
            &mut status as *mut u32 as *mut c_void,
            &mut status_len,
            null_mut(),
        );
        if status != 200 {
            WinHttpCloseHandle(req);
            WinHttpCloseHandle(connect);
            WinHttpCloseHandle(session);
            return Err(format!("HTTP {status}"));
        }

        let mut content_len: u32 = 0;
        let mut cl_size = std::mem::size_of::<u32>() as u32;
        let has_cl = WinHttpQueryHeaders(
            req,
            WINHTTP_QUERY_CONTENT_LENGTH | WINHTTP_QUERY_FLAG_NUMBER,
            null(),
            &mut content_len as *mut u32 as *mut c_void,
            &mut cl_size,
            null_mut(),
        ) != 0;
        let total = if has_cl { content_len as u64 } else { 0 };
        on_progress(0, total);

        let mut out = Vec::new();
        loop {
            let mut avail: u32 = 0;
            if WinHttpQueryDataAvailable(req, &mut avail) == 0 || avail == 0 {
                break;
            }
            let take = (avail as usize).min(64 * 1024);
            if out.len() + take > max_bytes {
                WinHttpCloseHandle(req);
                WinHttpCloseHandle(connect);
                WinHttpCloseHandle(session);
                return Err("response too large".into());
            }
            let start = out.len();
            out.resize(start + take, 0);
            let mut read: u32 = 0;
            if WinHttpReadData(req, out[start..].as_mut_ptr() as *mut c_void, take as u32, &mut read) == 0 {
                out.truncate(start);
                WinHttpCloseHandle(req);
                WinHttpCloseHandle(connect);
                WinHttpCloseHandle(session);
                return Err("WinHttpReadData failed".into());
            }
            out.truncate(start + read as usize);
            on_progress(out.len() as u64, total);
            if read == 0 {
                break;
            }
        }

        WinHttpCloseHandle(req);
        WinHttpCloseHandle(connect);
        WinHttpCloseHandle(session);
        Ok(out)
    }
}

fn http_get_once(
    host: &str,
    path: &str,
    accept: &str,
    max_bytes: usize,
    proxy: Option<&str>,
) -> Result<Vec<u8>, String> {
    http_get_once_progress(host, path, accept, max_bytes, proxy, &mut |_, _| {})
}

fn http_get_https(host: &str, path: &str, accept: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    match http_get_once(host, path, accept, max_bytes, None) {
        Ok(bytes) => Ok(bytes),
        Err(first_err) => {
            if let Some(proxy) = env_proxy_server() {
                http_get_once(host, path, accept, max_bytes, Some(&proxy)).map_err(|_| first_err)
            } else {
                Err(first_err)
            }
        }
    }
}

/// Extract a JSON string field value (handles basic escapes like `\/`, `\n`, `\"`).
fn json_find_string(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut pos = 0usize;
    while let Some(rel) = json[pos..].find(&needle) {
        let idx = pos + rel + needle.len();
        let rest = json[idx..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let v = after_colon.trim_start();
            if let Some(after_q) = v.strip_prefix('"') {
                let mut out = String::new();
                let mut chars = after_q.chars();
                while let Some(ch) = chars.next() {
                    match ch {
                        '"' => return Some(out),
                        '\\' => match chars.next() {
                            Some('"') => out.push('"'),
                            Some('\\') => out.push('\\'),
                            Some('/') => out.push('/'),
                            Some('n') => out.push('\n'),
                            Some('r') => out.push('\r'),
                            Some('t') => out.push('\t'),
                            Some(other) => out.push(other),
                            None => break,
                        },
                        other => out.push(other),
                    }
                }
            }
        }
        pos = idx;
    }
    None
}

pub fn is_allowed_download_host(host: &str) -> bool {
    let h = host.to_ascii_lowercase();
    h == "github.com" || h.ends_with(".githubusercontent.com")
}

/// Extract `(download_url, optional sha256 digest)` specifically from the `smart-t9.exe` JSON asset object.
pub fn parse_exe_asset(json: &str) -> Option<(String, Option<String>)> {
    let bytes = json.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let start = i;
            let mut depth = 0usize;
            let mut in_str = false;
            let mut esc = false;
            let mut end = None;
            let mut j = i;
            while j < bytes.len() {
                let b = bytes[j];
                if in_str {
                    if esc {
                        esc = false;
                    } else if b == b'\\' {
                        esc = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else if b == b'"' {
                    in_str = true;
                } else if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(j + 1);
                        break;
                    }
                }
                j += 1;
            }
            if let Some(e) = end {
                let obj = &json[start..e];
                if let Some(url) = json_find_string(obj, "browser_download_url") {
                    if url.starts_with("https://") && url.to_ascii_lowercase().ends_with("/smart-t9.exe") {
                        let valid_host = split_https_url(&url)
                            .map(|(h, _)| is_allowed_download_host(h))
                            .unwrap_or(false);
                        if valid_host {
                            let digest = json_find_string(obj, "digest").and_then(|d| {
                                let hex = d.strip_prefix("sha256:").or_else(|| d.strip_prefix("SHA256:")).unwrap_or(&d);
                                let clean = hex.trim();
                                if clean.len() == 64 && clean.chars().all(|c| c.is_ascii_hexdigit()) {
                                    Some(clean.to_ascii_lowercase())
                                } else {
                                    None
                                }
                            });
                            return Some((url, digest));
                        }
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// Build verified `UpdateInfo` from a GitHub Releases API JSON payload (fail-closed without SHA-256!).
pub fn parse_release_json(json: &str, current_version: &str) -> Result<Option<UpdateInfo>, String> {
    let tag = json_find_string(json, "tag_name").ok_or_else(|| "missing tag_name".to_string())?;
    if !is_newer_version(&tag, current_version) {
        return Ok(None);
    }
    let (download_url, asset_digest) =
        parse_exe_asset(json).ok_or_else(|| "missing verified smart-t9.exe asset".to_string())?;
    let body = json_find_string(json, "body").unwrap_or_default();
    let expected_sha256 = asset_digest
        .or_else(|| extract_sha256_for_exe(&body))
        .ok_or_else(|| "missing SHA-256 checksum for smart-t9.exe".to_string())?;
    let version = tag.trim().trim_start_matches(['v', 'V']).to_string();
    Ok(Some(UpdateInfo {
        version,
        tag,
        download_url,
        expected_sha256,
    }))
}

fn extract_sha256_for_exe(body: &str) -> Option<String> {
    for line in body.lines() {
        if !line.to_ascii_lowercase().contains("smart-t9.exe") {
            continue;
        }
        for tok in line.split_whitespace() {
            let t = tok.trim_matches(|c: char| !c.is_ascii_hexdigit());
            if t.len() == 64 && t.chars().all(|c| c.is_ascii_hexdigit()) {
                return Some(t.to_ascii_lowercase());
            }
        }
    }
    None
}

pub fn check_latest_release() -> Result<Option<UpdateInfo>, String> {
    let raw = http_get_https(API_HOST, API_PATH, "application/vnd.github+json", 256 * 1024)?;
    let json = String::from_utf8(raw).map_err(|_| "invalid UTF-8 from GitHub API".to_string())?;
    parse_release_json(&json, CURRENT_VERSION)
}

fn http_get_https_progress(
    host: &str,
    path: &str,
    accept: &str,
    max_bytes: usize,
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<Vec<u8>, String> {
    match http_get_once_progress(host, path, accept, max_bytes, None, on_progress) {
        Ok(bytes) => Ok(bytes),
        Err(first_err) => {
            if let Some(proxy) = env_proxy_server() {
                http_get_once_progress(host, path, accept, max_bytes, Some(&proxy), on_progress).map_err(|_| first_err)
            } else {
                Err(first_err)
            }
        }
    }
}

pub fn download_and_launch_update(info: &UpdateInfo) -> Result<PathBuf, String> {
    download_and_launch_update_with_progress(info, |_, _, _| {})
}

/// Phase reported to UI: `"download"`, `"verify"`, or `"restart"`.
pub fn download_and_launch_update_with_progress<F>(info: &UpdateInfo, mut on_progress: F) -> Result<PathBuf, String>
where
    F: FnMut(&'static str, u64, u64),
{
    let (host, path) = split_https_url(&info.download_url).ok_or_else(|| "invalid HTTPS download URL".to_string())?;
    if !is_allowed_download_host(host) {
        return Err("disallowed download host".into());
    }
    if info.expected_sha256.len() != 64 || !info.expected_sha256.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err("invalid expected SHA-256 checksum".into());
    }
    let bytes = http_get_https_progress(host, path, "application/octet-stream", 32 * 1024 * 1024, &mut |done, total| {
        on_progress("download", done, total);
    })?;
    if bytes.len() < 512 * 1024 || &bytes[0..2] != b"MZ" {
        return Err("downloaded file is not a valid Windows executable".into());
    }
    on_progress("verify", bytes.len() as u64, bytes.len() as u64);
    // Fail-closed SHA-256 verification: never execute an unverified update binary.
    let actual = sha256_hex(&bytes);
    if !actual.eq_ignore_ascii_case(&info.expected_sha256) {
        return Err("SHA-256 checksum mismatch".into());
    }

    on_progress("restart", bytes.len() as u64, bytes.len() as u64);
    let safe_ver: String = info
        .version
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '.')
        .collect();
    let dst = env::temp_dir().join(format!("smart-t9-dl-{safe_ver}.exe"));
    {
        let mut f = File::create(&dst).map_err(|e| format!("failed to write temp exe: {e}"))?;
        f.write_all(&bytes).map_err(|e| format!("write error: {e}"))?;
        f.sync_all().map_err(|e| format!("sync error: {e}"))?;
    }
    let _ = fs::metadata(&dst).map_err(|e| e.to_string())?;

    Command::new(&dst)
        .arg("--install-silent")
        .creation_flags(DETACHED_PROCESS | CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| format!("failed to launch updater: {e}"))?;
    Ok(dst)
}

// =========================================================================
// Minimal FIPS 180-4 SHA-256 (zero external crate dependencies)
// =========================================================================

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}
