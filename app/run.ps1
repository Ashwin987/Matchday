# Start the tactical platform app (local only: binds to 127.0.0.1).
#   powershell -ExecutionPolicy Bypass -File app\run.ps1            (then open http://127.0.0.1:8765/)
#   add -Build to re-export app\data first (about 5 minutes)
# v3.2: any process already listening on 127.0.0.1:<Port> is stopped first (local only), and the git commit being served is
# printed, so a stale server can never be mistaken for the current code. Check it any time at http://127.0.0.1:<Port>/api/version
param([switch]$Build, [int]$Port = 8765)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# stop a server already listening on this port (127.0.0.1 or any local address)
$old = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    Where-Object { $_.LocalAddress -in @("127.0.0.1", "0.0.0.0", "::1", "::") } | Select-Object -ExpandProperty OwningProcess -Unique
foreach ($procId in $old) {
    if ($procId -and $procId -ne $PID) {
        $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
        Write-Host "Stopping the process already listening on port ${Port}: $($p.ProcessName) (PID $procId)"
        Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
    }
}
if ($old) { Start-Sleep -Milliseconds 800 }

if ($Build -or -not (Test-Path "app\data\meta.json")) { python app\build_data.py }
if ($Build -or -not (Test-Path "app\data\v2\meta.json")) { python app\build_data_v2.py }
if ($Build -or -not (Test-Path "app\data\v3\meta.json")) { python app\build_data_v3.py export }
$commit = (git log -1 --format="%h %cs %s") 2>$null
$dirty = (git status --porcelain --untracked-files=no) 2>$null
Write-Host "Serving commit: $commit$(if ($dirty) { ' (plus uncommitted changes)' })"
Write-Host "Matchday (tactical platform): http://127.0.0.1:$Port/  (Ctrl+C to stop; bound to 127.0.0.1 only)"
python app\server.py --port $Port
