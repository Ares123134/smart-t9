fn main() {
    #[cfg(target_os = "windows")]
    {
        let mut res = winresource::WindowsResource::new();
        if std::path::Path::new("assets/smart-t9.ico").exists() {
            res.set_icon("assets/smart-t9.ico");
        }
        res.set("ProductName", "smart-t9");
        res.set("FileDescription", "smart-t9 — anti-chatter & typo fixer");
        res.set("OriginalFilename", "smart-t9.exe");
        res.set("LegalCopyright", "smart-t9");
        // Explicit asInvoker manifest prevents Windows UAC Installer Detection (os error 740)
        // even if a downloaded binary name contains "update" / "install" / "setup".
        res.set_manifest(
            r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3">
    <security>
      <requestedPrivileges>
        <requestedExecutionLevel level="asInvoker" uiAccess="false"/>
      </requestedPrivileges>
    </security>
  </trustInfo>
  <dependency>
    <dependentAssembly>
      <assemblyIdentity type="win32" name="Microsoft.Windows.Common-Controls" version="6.0.0.0" processorArchitecture="*" publicKeyToken="6595b64144ccf1df" language="*"/>
    </dependentAssembly>
  </dependency>
</assembly>"#,
        );
        res.compile().expect("failed to compile Windows resource");
    }
}
