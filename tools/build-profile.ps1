# Windows x64, .NET Framework 4.8. Run once before starting from source.
$ErrorActionPreference = 'Stop'
$version = '1.0.4402.50'
$hash = 'CE932A5FC2E49A050839434EEC3D31F8FF0B7CB8E2FFCC79CB541B256F4B1F2B'
$root = Split-Path $PSScriptRoot
$cache = Join-Path $root "_build\WebView2-$version"
$output = Join-Path $root 'bot\webview'
New-Item -ItemType Directory -Force $output, $cache | Out-Null
$archive = Join-Path $cache 'sdk.nupkg'
if (!(Test-Path $archive)) {
    Invoke-WebRequest "https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/$version/microsoft.web.webview2.$version.nupkg" -OutFile $archive -UseBasicParsing
}
if ((Get-FileHash $archive).Hash -ne $hash) { throw 'Unexpected WebView2 package hash' }
$sdk = Join-Path $cache 'sdk'
if (!(Test-Path $sdk)) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($archive, $sdk)
}
$core = 'Microsoft.Web.WebView2.Core.dll'
$forms = 'Microsoft.Web.WebView2.WinForms.dll'
Copy-Item "$sdk\lib\net462\$core","$sdk\lib\net462\$forms","$sdk\build\native\x64\WebView2Loader.dll","$sdk\LICENSE.txt","$sdk\NOTICE.txt" $output -Force
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:exe /platform:x64 /codepage:65001 "/out:$output\ProfilePage.exe" "/reference:$output\$core" "/reference:$output\$forms" "$PSScriptRoot\ProfilePage.cs"
if ($LASTEXITCODE) { throw 'ProfilePage build failed' }
