param(
  [Parameter(Mandatory = $true)]
  [string]$UpstreamPath,
  [string]$UpstreamRef = ""
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$vendorDir = Join-Path $root "vendor\clip_to_psd"
$srcRoot = (Resolve-Path $UpstreamPath).Path
$srcScript = Join-Path $srcRoot "clip_to_psd.py"
$srcLicense = Join-Path $srcRoot "LICENSE"

if (-not (Test-Path $srcScript)) {
  throw "clip_to_psd.py not found in upstream path: $srcRoot"
}
if (-not (Test-Path $srcLicense)) {
  throw "LICENSE not found in upstream path: $srcRoot"
}

New-Item -ItemType Directory -Force -Path $vendorDir | Out-Null
Copy-Item -Path $srcScript -Destination (Join-Path $vendorDir "clip_to_psd.py") -Force
Copy-Item -Path $srcLicense -Destination (Join-Path $vendorDir "LICENSE") -Force

$meta = @{
  updated_at_utc = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
  upstream_path = $srcRoot
  upstream_ref = $UpstreamRef
}
$meta | ConvertTo-Json -Depth 3 | Set-Content -Encoding UTF8 (Join-Path $vendorDir "VERSION.json")

Write-Host "Vendored clip_to_psd updated."
Write-Host "- Script: $(Join-Path $vendorDir 'clip_to_psd.py')"
Write-Host "- License: $(Join-Path $vendorDir 'LICENSE')"
Write-Host "- Metadata: $(Join-Path $vendorDir 'VERSION.json')"