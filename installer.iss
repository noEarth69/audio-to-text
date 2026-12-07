; Inno Setup script for Hearsay
; Compile with Inno Setup 6+: iscc installer.iss

[Setup]
; AppId is the permanent identity of the app in Windows' registry and Add/Remove
; Programs. It must NEVER change once shipped or upgrades stop recognizing the
; installed app. Generated once with uuid4 — do not regenerate.
AppId={{50888B37-B632-4A7D-9670-AC5DCD3985C4}
AppName=Hearsay
AppVersion=1.1.5
AppPublisher=Hearsay
AppPublisherURL=https://github.com/noEarth69/audio-to-text
DefaultDirName={autopf}\Hearsay
DefaultGroupName=Hearsay
OutputDir=installer_output
OutputBaseFilename=HearsaySetup
SetupIconFile=src\assets\icon.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin
CloseApplications=yes
; Created by the running app (src/hearsay/utils/single_instance.py): Setup and
; Uninstall ask to close Hearsay instead of replacing files under it.
AppMutex=HearsaySingleInstance
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\Hearsay.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked
Name: "startupicon"; Description: "Start Hearsay with Windows"; GroupDescription: "Startup:"

[Files]
Source: "dist\Hearsay\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Hearsay"; Filename: "{app}\Hearsay.exe"
Name: "{group}\Uninstall Hearsay"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Hearsay"; Filename: "{app}\Hearsay.exe"; Tasks: desktopicon
Name: "{commonstartup}\Hearsay"; Filename: "{app}\Hearsay.exe"; Tasks: startupicon

[Run]
Filename: "{app}\Hearsay.exe"; Description: "Launch Hearsay"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{localappdata}\Hearsay"

[Code]
function InitializeUninstall(): Boolean;
var
  ResultCode: Integer;
begin
  Exec('taskkill', '/F /IM Hearsay.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Sleep(500);
  Result := True;
end;
