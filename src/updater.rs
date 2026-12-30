//! Lightweight zero-dependency GitHub Releases updater using built-in WinHTTP.
//!
//! Privacy guarantee:
//! - Sends no user data, HWID, stats, or text — only an anonymous
//!   `GET /repos/AresW-dev/smart-t9/releases/latest` request (toggleable via `check_updates = false`).
//! - Validates HTTPS and allowed hosts across every redirect hop, then verifies
//!   size, PE `MZ` header, and SHA-256 from the `smart-t9.exe` asset digest (or release notes fallback).

use crate::install::{wide, CREATE_NO_WINDOW, DETACHED_PROCESS};
use std::env;
use std::ffi::c_void;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Networking::WinHttp::{
    WinHttpCloseHandle, WinHttpConnect, WinHttpOpen, WinHttpOpenRequest, WinHttpQueryDataAvailable,
    WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse, WinHttpSendRequest, WinHttpSetOption,
    WinHttpSetTimeouts, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_ACCESS_TYPE_NAMED_PROXY,
    WINHTTP_DISABLE_REDIRECTS, WINHTTP_FLAG_SECURE, WINHTTP_OPTION_DISABLE_FEATURE, WINHTTP_QUERY_CONTENT_LENGTH,
    WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_LOCATION, WINHTTP_QUERY_STATUS_CODE,
};

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
const API_HOST: &str = "api.github.com";
const API_PATH: &str = "/repos/AresW-dev/smart-t9/releases/latest";
const MAX_REDIRECTS: usize = 5;

struct WinHttpHandle(*mut c_void);

impl WinHttpHandle {
    fn new(raw: *mut c_void) -> Option<Self> {
        (!raw.is_null()).then_some(Self(raw))
    }
}

impl Drop for WinHttpHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                WinHttpCloseHandle(self.0);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct UpdateInfo {
    pub version: String,
    pub tag: String,
    pub download_url: String,
    pub expected_sha256: String,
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

pub fn resolve_redirect_url(current_host: &str, location: &str, allow_api_host: bool) -> Result<(String, String), String> {
    let loc = location.trim();
    let (host, path) = if loc.starts_with("https://") {
        let (h, p) = split_https_url(loc).ok_or_else(|| "invalid HTTPS redirect URL".to_string())?;
        (h.to_string(), p.to_string())
    } else if loc.starts_with('/') && !loc.starts_with("//") {
        (current_host.to_string(), loc.to_string())
    } else {
        return Err("disallowed non-HTTPS redirect".into());
    };
    let host_ok = is_allowed_download_host(&host) || (allow_api_host && host.eq_ignore_ascii_case(API_HOST));
    if !host_ok {
        return Err("disallowed redirect host".into());
    }
    Ok((host, path))
}

unsafe fn query_header_string(req: *mut c_void, query: u32) -> Option<String> {
    let mut bytes_len: u32 = 0;
    WinHttpQueryHeaders(req, query, null(), null_mut(), &mut bytes_len, null_mut());
    if bytes_len == 0 || bytes_len > 16 * 1024 {
        return None;
    }
    let mut buf = vec![0u16; (bytes_len as usize).div_ceil(2)];
    let mut actual_len = (buf.len() * 2) as u32;
    if WinHttpQueryHeaders(req, query, null(), buf.as_mut_ptr() as *mut c_void, &mut actual_len, null_mut()) == 0 {
        return None;
    }
    let u16_len = (actual_len as usize / 2).min(buf.len());
    let s = String::from_utf16_lossy(&buf[..u16_len]);
    Some(s.trim_end_matches('\0').to_string())
}

fn http_get_once_progress(
    initial_host: &str,
    initial_path: &str,
    accept: &str,
    max_bytes: usize,
    allow_api_host: bool,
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
        let session = WinHttpHandle::new(WinHttpOpen(ua.as_ptr(), access_type, proxy_ptr, null(), 0))
            .ok_or_else(|| "WinHttpOpen failed".to_string())?;
        WinHttpSetTimeouts(session.0, 8_000, 8_000, 15_000, 45_000);

        let mut cur_host = initial_host.to_string();
        let mut cur_path = initial_path.to_string();
        let verb = wide("GET");
        let headers = wide(&format!("Accept: {accept}\r\n"));
        let disable_redirects = WINHTTP_DISABLE_REDIRECTS;

        for _hop in 0..=MAX_REDIRECTS {
            let host_w = wide(&cur_host);
            let connect = WinHttpHandle::new(WinHttpConnect(session.0, host_w.as_ptr(), 443, 0))
                .ok_or_else(|| "WinHttpConnect failed".to_string())?;

            let path_w = wide(&cur_path);
            let req = WinHttpHandle::new(WinHttpOpenRequest(
                connect.0,
                verb.as_ptr(),
                path_w.as_ptr(),
                null(),
                null(),
                null(),
                WINHTTP_FLAG_SECURE,
            ))
            .ok_or_else(|| "WinHttpOpenRequest failed".to_string())?;

            // Handle redirects manually so HTTPS and the host allowlist are enforced on every hop.
            WinHttpSetOption(
                req.0,
                WINHTTP_OPTION_DISABLE_FEATURE,
                &disable_redirects as *const u32 as *const c_void,
                std::mem::size_of::<u32>() as u32,
            );

            let sent = WinHttpSendRequest(req.0, headers.as_ptr(), u32::MAX, null(), 0, 0, 0);
            if sent == 0 || WinHttpReceiveResponse(req.0, null_mut()) == 0 {
                return Err("HTTP request failed".into());
            }

            let mut status: u32 = 0;
            let mut status_len = std::mem::size_of::<u32>() as u32;
            if WinHttpQueryHeaders(
                req.0,
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                null(),
                &mut status as *mut u32 as *mut c_void,
                &mut status_len,
                null_mut(),
            ) == 0
            {
                return Err("failed to read HTTP status".into());
            }

            if matches!(status, 301 | 302 | 303 | 307 | 308) {
                let loc = query_header_string(req.0, WINHTTP_QUERY_LOCATION)
                    .ok_or_else(|| format!("HTTP {status} without Location header"))?;
                let (next_host, next_path) = resolve_redirect_url(&cur_host, &loc, allow_api_host)?;
                cur_host = next_host;
                cur_path = next_path;
                continue;
            }

            if status != 200 {
                return Err(format!("HTTP {status}"));
            }

            let total = query_header_string(req.0, WINHTTP_QUERY_CONTENT_LENGTH)
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0);
            on_progress(0, total);

            let mut out = Vec::new();
            loop {
                let mut avail: u32 = 0;
                if WinHttpQueryDataAvailable(req.0, &mut avail) == 0 {
                    return Err("WinHttpQueryDataAvailable failed".into());
                }
                if avail == 0 {
                    break;
                }
                let take = (avail as usize).min(64 * 1024);
                if take > max_bytes.saturating_sub(out.len()) {
                    return Err("response too large".into());
                }
                let start = out.len();
                out.resize(start + take, 0);
                let mut read: u32 = 0;
                if WinHttpReadData(req.0, out[start..].as_mut_ptr() as *mut c_void, take as u32, &mut read) == 0 {
                    return Err("WinHttpReadData failed".into());
                }
                out.truncate(start + read as usize);
                on_progress(out.len() as u64, total);
                if read == 0 {
                    break;
                }
            }
            return Ok(out);
        }

        Err("too many redirects".into())
    }
}

fn http_get_https_progress(
    host: &str,
    path: &str,
    accept: &str,
    max_bytes: usize,
    allow_api_host: bool,
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<Vec<u8>, String> {
    match http_get_once_progress(host, path, accept, max_bytes, allow_api_host, None, on_progress) {
        Ok(bytes) => Ok(bytes),
        Err(first_err) => {
            if let Some(proxy) = env_proxy_server() {
                http_get_once_progress(host, path, accept, max_bytes, allow_api_host, Some(&proxy), on_progress)
                    .map_err(|_| first_err)
            } else {
                Err(first_err)
            }
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { bytes: src.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn eat(&mut self, expected: u8) -> bool {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_hex4(&self, at: usize) -> Option<u16> {
        let s = std::str::from_utf8(self.bytes.get(at..at + 4)?).ok()?;
        u16::from_str_radix(s, 16).ok()
    }

    fn parse_string(&mut self) -> Option<String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        let mut run_start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let chunk = std::str::from_utf8(&self.bytes[run_start..self.pos]).ok()?;
                out.push_str(chunk);
                self.pos += 1;
                return Some(out);
            }
            if b == b'\\' {
                let chunk = std::str::from_utf8(&self.bytes[run_start..self.pos]).ok()?;
                out.push_str(chunk);
                self.pos += 1;
                let esc = *self.bytes.get(self.pos)?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4(self.pos)?;
                        self.pos += 4;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u") {
                                let low = self.parse_hex4(self.pos + 2)?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    self.pos += 6;
                                    let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                } else {
                                    out.push('\u{FFFD}');
                                }
                            } else {
                                out.push('\u{FFFD}');
                            }
                        } else {
                            out.push(char::from_u32(code as u32).unwrap_or('\u{FFFD}'));
                        }
                    }
                    _ => return None,
                }
                run_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        None
    }

    fn skip_value(&mut self, depth: usize) -> Option<()> {
        if depth > 64 {
            return None;
        }
        self.skip_ws();
        match *self.bytes.get(self.pos)? {
            b'"' => {
                self.parse_string()?;
                Some(())
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                if self.eat(b'}') {
                    return Some(());
                }
                loop {
                    self.parse_string()?;
                    if !self.eat(b':') {
                        return None;
                    }
                    self.skip_value(depth + 1)?;
                    if self.eat(b'}') {
                        return Some(());
                    }
                    if !self.eat(b',') {
                        return None;
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                if self.eat(b']') {
                    return Some(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    if self.eat(b']') {
                        return Some(());
                    }
                    if !self.eat(b',') {
                        return None;
                    }
                }
            }
            b't' => self.consume_lit(b"true"),
            b'f' => self.consume_lit(b"false"),
            b'n' => self.consume_lit(b"null"),
            b'-' | b'0'..=b'9' => {
                while let Some(&b) = self.bytes.get(self.pos) {
                    if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                Some(())
            }
            _ => None,
        }
    }

    fn consume_lit(&mut self, lit: &[u8]) -> Option<()> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Some(())
        } else {
            None
        }
    }

    fn parse_asset_object(&mut self) -> Option<(Option<String>, Option<String>)> {
        if !self.eat(b'{') {
            return None;
        }
        if self.eat(b'}') {
            return Some((None, None));
        }
        let mut url = None;
        let mut digest = None;
        loop {
            let key = self.parse_string()?;
            if !self.eat(b':') {
                return None;
            }
            match key.as_str() {
                "browser_download_url" => {
                    self.skip_ws();
                    if self.bytes.get(self.pos) == Some(&b'"') {
                        url = self.parse_string();
                    } else {
                        self.skip_value(1)?;
                    }
                }
                "digest" => {
                    self.skip_ws();
                    if self.bytes.get(self.pos) == Some(&b'"') {
                        digest = self.parse_string();
                    } else {
                        self.skip_value(1)?;
                    }
                }
                _ => self.skip_value(1)?,
            }
            if self.eat(b'}') {
                return Some((url, digest));
            }
            if !self.eat(b',') {
                return None;
            }
        }
    }
}

fn normalize_sha256_digest(raw: &str) -> Option<String> {
    let hex = raw.strip_prefix("sha256:").or_else(|| raw.strip_prefix("SHA256:")).unwrap_or(raw).trim();
    if hex.len() == 64 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

pub fn is_allowed_download_host(host: &str) -> bool {
    let h = host.to_ascii_lowercase();
    h == "github.com" || h.ends_with(".githubusercontent.com")
}

struct ParsedRelease {
    tag_name: Option<String>,
    body: String,
    exe_asset: Option<(String, Option<String>)>,
}

fn parse_release_fields(json: &str) -> Option<ParsedRelease> {
    let mut p = JsonParser::new(json);
    if !p.eat(b'{') {
        return None;
    }
    let mut out = ParsedRelease {
        tag_name: None,
        body: String::new(),
        exe_asset: None,
    };
    if p.eat(b'}') {
        return Some(out);
    }
    loop {
        let key = p.parse_string()?;
        if !p.eat(b':') {
            return None;
        }
        match key.as_str() {
            "tag_name" => {
                p.skip_ws();
                if p.bytes.get(p.pos) == Some(&b'"') {
                    out.tag_name = p.parse_string();
                } else {
                    p.skip_value(1)?;
                }
            }
            "body" => {
                p.skip_ws();
                if p.bytes.get(p.pos) == Some(&b'"') {
                    out.body = p.parse_string().unwrap_or_default();
                } else {
                    p.skip_value(1)?;
                }
            }
            "assets" => {
                p.skip_ws();
                if p.eat(b'[') {
                    if !p.eat(b']') {
                        loop {
                            p.skip_ws();
                            if p.bytes.get(p.pos) == Some(&b'{') {
                                let (url_opt, digest_opt) = p.parse_asset_object()?;
                                if out.exe_asset.is_none() {
                                    if let Some(url) = url_opt {
                                        let valid_url = url.starts_with("https://")
                                            && url.to_ascii_lowercase().ends_with("/smart-t9.exe")
                                            && split_https_url(&url)
                                                .map(|(h, _)| is_allowed_download_host(h))
                                                .unwrap_or(false);
                                        if valid_url {
                                            let digest = digest_opt.as_deref().and_then(normalize_sha256_digest);
                                            out.exe_asset = Some((url, digest));
                                        }
                                    }
                                }
                            } else {
                                p.skip_value(1)?;
                            }
                            if p.eat(b']') {
                                break;
                            }
                            if !p.eat(b',') {
                                return None;
                            }
                        }
                    }
                } else {
                    p.skip_value(1)?;
                }
            }
            _ => p.skip_value(1)?,
        }
        if p.eat(b'}') {
            return Some(out);
        }
        if !p.eat(b',') {
            return None;
        }
    }
}

/// Extract `(download_url, optional sha256 digest)` from the `smart-t9.exe` element in `assets`.
pub fn parse_exe_asset(json: &str) -> Option<(String, Option<String>)> {
    parse_release_fields(json)?.exe_asset
}

/// Build verified `UpdateInfo` from a GitHub Releases API payload (fail-closed without SHA-256).
pub fn parse_release_json(json: &str, current_version: &str) -> Result<Option<UpdateInfo>, String> {
    let rel = parse_release_fields(json).ok_or_else(|| "invalid release JSON".to_string())?;
    let tag = rel.tag_name.ok_or_else(|| "missing tag_name".to_string())?;
    if !is_newer_version(&tag, current_version) {
        return Ok(None);
    }
    let (download_url, asset_digest) =
        rel.exe_asset.ok_or_else(|| "missing verified smart-t9.exe asset".to_string())?;
    let expected_sha256 = asset_digest
        .or_else(|| extract_sha256_for_exe(&rel.body))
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
    let raw = http_get_https_progress(API_HOST, API_PATH, "application/vnd.github+json", 256 * 1024, true, &mut |_, _| {})?;
    let json = String::from_utf8(raw).map_err(|_| "invalid UTF-8 from GitHub API".to_string())?;
    parse_release_json(&json, CURRENT_VERSION)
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
    let bytes = http_get_https_progress(
        host,
        path,
        "application/octet-stream",
        32 * 1024 * 1024,
        false,
        &mut |done, total| on_progress("download", done, total),
    )?;
    if bytes.len() < 512 * 1024 || &bytes[0..2] != b"MZ" {
        return Err("downloaded file is not a valid Windows executable".into());
    }
    on_progress("verify", bytes.len() as u64, bytes.len() as u64);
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
    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&dst)?;
        f.write_all(&bytes)?;
        f.sync_all()
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&dst);
        return Err(format!("failed to write temp exe: {e}"));
    }

    if let Err(e) = Command::new(&dst)
        .arg("--install-silent")
        .creation_flags(DETACHED_PROCESS | CREATE_NO_WINDOW)
        .spawn()
    {
        let _ = fs::remove_file(&dst);
        return Err(format!("failed to launch updater: {e}"));
    }
    Ok(dst)
}

// Minimal FIPS 180-4 SHA-256 (zero external crate dependencies)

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
        let _ = write!(out, "{word:08x}");
    }
    out
}
