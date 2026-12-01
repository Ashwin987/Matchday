# Headless screenshots of every app page into reports/app_screens/ (local only: all non-local traffic goes to a dead proxy).
#   powershell -ExecutionPolicy Bypass -File app\screenshots.ps1 [-Port 8765]
param([int]$Port = 8765)
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root "reports\app_screens"
New-Item -ItemType Directory -Force $out | Out-Null
$edge = @("C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "C:\Program Files\Microsoft\Edge\Application\msedge.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
$prof = Join-Path $env:TEMP "tp_screens_profile"
$pages = [ordered]@{
  "01_findings" = "findings"; "02_teams" = "teams/13"; "03_players_search" = "players"; "04_player_milenkovic" = "players/319785";
  "05_player_saka" = "players/367185"; "06_player_raya" = "players/276366"; "07_player_bruno_highlights" = "players/123761/highlights";
  "08_scouting" = "scouting/394786"; "09_compare" = "compare"; "10_compare_cross_group" = "compare?a=319785&b=367185";
  "11_matches" = "matches/1983850?team=32&season=2026-27"; "12_movers" = "movers"; "13_models" = "models"
}
foreach ($k in $pages.Keys) {
  $url = "http://127.0.0.1:$Port/#/" + $pages[$k]
  $a = @("--headless=new", "--disable-gpu", "--no-first-run", "--disable-background-networking", "--disable-component-update", "--disable-sync",
         "--disable-extensions", "--proxy-server=127.0.0.1:9", "--proxy-bypass-list=127.0.0.1", "--user-data-dir=$prof", "--hide-scrollbars",
         "--window-size=1360,2400", "--virtual-time-budget=20000", "--screenshot=$out\$k.png", $url)
  Start-Process -FilePath $edge -ArgumentList $a -Wait -WindowStyle Hidden
  "{0} {1}" -f $k, (Test-Path "$out\$k.png")
}
