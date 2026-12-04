# Start the tactical platform app (local only: binds to 127.0.0.1).
#   powershell -ExecutionPolicy Bypass -File app\run.ps1            (then open http://127.0.0.1:8765/)
#   add -Build to re-export app\data first (about 5 minutes)
param([switch]$Build, [int]$Port = 8765)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if ($Build -or -not (Test-Path "app\data\meta.json")) { python app\build_data.py }
if ($Build -or -not (Test-Path "app\data\v2\meta.json")) { python app\build_data_v2.py }
if ($Build -or -not (Test-Path "app\data\v3\meta.json")) { python app\build_data_v3.py export }
Write-Host "Matchday (tactical platform): http://127.0.0.1:$Port/  (Ctrl+C to stop; bound to 127.0.0.1 only)"
python app\server.py --port $Port
