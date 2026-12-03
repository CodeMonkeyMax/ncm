# One training chunk in the background (training plan 3.0). Resumes from runs\<run-id>\last.pt.
# Usage: pwsh -File scripts\run_train.ps1 -RunId t0a-v1 -TrainArgs "--data t0-c30-48k --updates 10000"
# Soft stop: create runs\<run-id>\STOP. Hard stop: tree kill on runs\gpu-job.pid.
# Writes runs\<run-id>.status and removes runs\gpu-job.pid when the chunk ends.
param([Parameter(Mandatory = $true)][string]$RunId, [string]$TrainArgs = "")
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
Remove-Item Env:HF_HOME -ErrorAction SilentlyContinue
$py = Join-Path $root '.local\venv\Scripts\python.exe'
$status = "runs\$RunId.status"
try {
    "RUNNING $(Get-Date -Format o)" | Out-File $status
    $argList = @('scripts\ncm_trainer.py', 'train', '--run-id', $RunId) + ($TrainArgs -split '\s+' | Where-Object { $_ })
    & $py @argList *>> "runs\$RunId.log"
    "EXIT $LASTEXITCODE $(Get-Date -Format o)" | Out-File $status
}
finally {
    Remove-Item runs\gpu-job.pid -ErrorAction SilentlyContinue
}
