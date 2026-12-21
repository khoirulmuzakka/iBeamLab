; Run compile_ibeamsimapp.bat to prepare the Release bundle, then compile this script.
#define AppName "iBeamSim"
#define AppVersionFile FileOpen(SourcePath + "ibeamsim_gui\version.txt")
#define AppVersion FileRead(AppVersionFile)
#expr FileClose(AppVersionFile)
#define AppExe "iBeamSim.exe"
#define ProjectType "iBeamSim.Project"
#ifndef GuiBuildDir
  #define GuiBuildDir SourcePath + "build\ibeamsim-gui"
#endif
#define BinDir AddBackslash(GuiBuildDir) + "Release\"
#define StoppingDir AddBackslash(GuiBuildDir) + "physics_data\stopping\"
#define DocumentationPdf SourcePath + "docs\ibeamsim\ibeamsim_docs.pdf"

#if !FileExists(BinDir + AppExe) || !FileExists(BinDir + "template.isim")
  #error Run compile_ibeamsimapp.bat before packaging.
#endif
#if !FileExists(DocumentationPdf)
  #error The iBeamSim documentation PDF is missing.
#endif
#if !FileExists(BinDir + "Qt6Widgets.dll") || !FileExists(BinDir + "Qt6Network.dll") || !FileExists(BinDir + "platforms\qwindows.dll") || !FileExists(BinDir + "minion.dll")
  #error The Release bundle is missing Qt or Minion. Run compile_ibeamsimapp.bat.
#endif
#if !FileExists(BinDir + "msvcp140.dll") || !FileExists(BinDir + "msvcp140_atomic_wait.dll") || !FileExists(BinDir + "vcruntime140_1.dll")
  #error The Release bundle is missing the app-local x64 Visual C++ runtime.
#endif
#if !FileExists(StoppingDir + "CHU_CORR.DAT") || !FileExists(StoppingDir + "YANG_COEFF.DAT") || !FileExists(StoppingDir + "SCOEF.95A") || !FileExists(StoppingDir + "SCOEF.95B") || !FileExists(StoppingDir + "STOPH.DAT") || !FileExists(StoppingDir + "STOPHE.DAT")
  #error The build is missing the built-in stopping or straggling data.
#endif

[Setup]
AppId={{F2D9663C-6C1C-4B6B-B17B-B27DA1729BB6}
AppName={#AppName}
AppVersion={#AppVersion}
VersionInfoVersion={#AppVersion}.0
VersionInfoProductVersion={#AppVersion}
AppPublisher=iBeamLab contributors
DefaultDirName={commonpf64}\{#AppName}
DefaultGroupName={#AppName}
OutputDir=build\installer
OutputBaseFilename=iBeamSim_Setup
SetupIconFile=ibeamsim_gui\ibeamsim.ico
UninstallDisplayIcon={app}\bin\{#AppExe}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
Compression=lzma2
SolidCompression=yes
DisableProgramGroupPage=yes
ChangesAssociations=yes
MinVersion=10.0.17763

[Tasks]
Name: "desktopicon"; Description: "Create desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "{#BinDir}{#AppExe}"; DestDir: "{app}\bin"; Flags: ignoreversion
Source: "{#BinDir}*.dll"; DestDir: "{app}\bin"; Excludes: "Qt6*d.dll"; Flags: ignoreversion recursesubdirs
Source: "{#BinDir}translations\*.qm"; DestDir: "{app}\bin\translations"; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#BinDir}template.isim"; DestDir: "{app}\bin"; Flags: ignoreversion
Source: "{#DocumentationPdf}"; DestDir: "{app}\bin"; Flags: ignoreversion
Source: "{#StoppingDir}*.dat"; DestDir: "{app}\physics_data\stopping"; Flags: ignoreversion
Source: "{#StoppingDir}SCOEF.95?"; DestDir: "{app}\physics_data\stopping"; Flags: ignoreversion
Source: "LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "licenses\Minion.txt"; DestDir: "{app}\licenses"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\bin\{#AppExe}"
Name: "{commondesktop}\{#AppName}"; Filename: "{app}\bin\{#AppExe}"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.isim\OpenWithProgids"; ValueType: none; ValueName: "{#ProjectType}"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\{#ProjectType}"; ValueType: string; ValueData: "iBeamSim project"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\{#ProjectType}\DefaultIcon"; ValueType: string; ValueData: "{app}\bin\{#AppExe},0"
Root: HKA; Subkey: "Software\Classes\{#ProjectType}\shell\open\command"; ValueType: string; ValueData: """{app}\bin\{#AppExe}"" ""%1"""

[Run]
Filename: "{app}\bin\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
