# Detached GPU runner for Paper 05: 4 architectures x 5 folds x 2 seeds (40 runs). Seed-0 weights of every fold are
# saved for the CPU / INT8 deployment analysis. Progress: 04_EXPERIMENTS/logs/run_all_status.txt (UTF-8).
# Existing runs are skipped.
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $here "..\..\..\_TOOLS\venv_xpu\Scripts\python.exe"
$logs = Join-Path $here "..\..\04_EXPERIMENTS\logs"
$res = Join-Path $here "..\..\05_RESULTS\RAW_RESULTS"
New-Item -ItemType Directory -Force $logs | Out-Null
$status = Join-Path $logs "run_all_status.txt"
function Log($m) { Add-Content -Path $status -Value "$m $(Get-Date -Format s)" -Encoding UTF8 }
Set-Location $here
Log "start"
foreach ($s in 0, 1) {
    foreach ($k in 0, 1, 2, 3, 4) {
        foreach ($a in "effb0", "mnv3l", "r50", "vgg16") {
            if (Test-Path (Join-Path $res "fold$k\$($a)__seed$s.npz")) { continue }
            $extra = @()
            if ($s -eq 0) { $extra = @("--save_weights") }
            & $py train.py --arch $a --fold $k --seed $s @extra *> (Join-Path $logs "train_$($a)_fold$($k)_seed$s.log")
            Log "$a fold $k seed $s exit $LASTEXITCODE"
        }
    }
}
Log "ALL DONE"
