# Windows x64, Visual Studio Build Tools with Desktop development with C++.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$out = Join-Path $root '_build/arena'
$bin = Join-Path $root 'bot/native'
New-Item -ItemType Directory -Force $out, $bin | Out-Null
if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$vs) { throw 'Install Visual Studio C++ Build Tools for x64' }
    & "$vs/Common7/Tools/Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
Push-Location $out
try {
    # Pure functions. No runtime imports, global constructors or DLL entry point.
    & cl.exe /nologo /W4 /WX /O2 /c /std:c++17 /utf-8 "$PSScriptRoot/arena.cpp"
    if ($LASTEXITCODE) { throw 'arena.cpp compile failed' }
    & link.exe /NOLOGO /DLL /NOENTRY /NODEFAULTLIB /OUT:arena.dll /MACHINE:X64 arena.obj
    if ($LASTEXITCODE) { throw 'arena.dll build failed' }
    Copy-Item -LiteralPath "$out/arena.dll" -Destination "$bin/arena.dll" -Force
} finally {
    Pop-Location
}
