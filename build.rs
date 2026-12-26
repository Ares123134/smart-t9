fn main() {
    #[cfg(target_os = "windows")]
    {
        if std::path::Path::new("assets/smart-t9.ico").exists() {
            let mut res = winresource::WindowsResource::new();
            res.set_icon("assets/smart-t9.ico");
            res.set("ProductName", "smart-t9");
            res.set("FileDescription", "smart-t9 — anti-chatter & typo fixer");
            res.set("OriginalFilename", "smart-t9.exe");
            res.set("LegalCopyright", "smart-t9");
            res.compile().expect("failed to compile Windows icon resource");
        }
    }
}
