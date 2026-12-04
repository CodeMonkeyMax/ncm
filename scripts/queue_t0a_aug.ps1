# Queue (plan §6.4): wait for T1a-aug to finish, then score the released model on the 2000 hard test
# boards (T0 gate reference), then start T0a-aug. One GPU lane at a time; same power guard and duty sleep.
# Start only on owner go-ahead:  pwsh -NoProfile -File scripts\queue_t0a_aug.ps1
# Kill: taskkill /T /F /PID (Get-Content runs\gpu-job.pid)   (also stop this queue window/process)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root '.local\venv\Scripts\python.exe'
$log = 'runs\queue-t0a-aug.log'
function Say($m) { "$(Get-Date -Format o) $m" | Tee-Object -FilePath $log -Append }

Say "waiting for t1a-aug-v1"
while (Test-Path 'runs\gpu-job.pid') {
    $p = Get-Content 'runs\gpu-job.pid' -ErrorAction SilentlyContinue
    if (-not $p -or -not (Get-Process -Id $p -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Seconds 60
}
$status = Get-Content 'runs\t1a-aug-v1.status' -ErrorAction SilentlyContinue
Say "t1a status: $status"
if (-not (Test-Path 'runs\t1a-aug-v1\DONE')) { Say "T1a did not finish (no DONE); not starting T0a-aug"; exit 1 }

if (-not (Test-Path 'runs\t0-gate\released-test2000.json')) {
    Say "released reference on 2000 test boards"
    $p = Start-Process -FilePath $py -ArgumentList 'scripts\ncm_trainer.py', 'eval-test', '--ckpt', 'released',
        '--out', 'runs\t0-gate\released-test2000.json' -NoNewWindow -PassThru `
        -RedirectStandardOutput 'runs\t0-gate-released.out' -RedirectStandardError 'runs\t0-gate-released.err'
    $p.Id | Out-File 'runs\gpu-job.pid'
    $p.WaitForExit()
    Remove-Item 'runs\gpu-job.pid' -ErrorAction SilentlyContinue
    Say "reference: $(Get-Content 'runs\t0-gate-released.out' | Select-Object -Last 1)"
    if ($p.ExitCode -ne 0) { Say "reference eval failed; stopping"; exit 1 }
}

Say "starting T0a-aug"
$ta = '--data t0-c30-48k --init scratch --augment --updates 10000 --micro-batch 32 --duty-sleep 0.05 ' +
      '--milestones 2500,5000,7500,10000 --log-every 50'
$p = Start-Process -FilePath pwsh -ArgumentList '-NoProfile', '-File', 'scripts\run_train.ps1', '-RunId', 't0a-aug-v1',
    '-TrainArgs', "`"$ta`"", '-Chunks', '14' -WindowStyle Hidden -PassThru
$p.Id | Out-File 'runs\gpu-job.pid'
Say "T0a-aug wrapper PID $($p.Id)"
