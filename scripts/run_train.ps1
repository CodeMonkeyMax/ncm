# Training chunks in the background (training plan 3.0). Each chunk is a separate process that
# resumes from runs\<run-id>\last.pt and stops itself after --max-minutes (default 120).
# Usage: pwsh -File scripts\run_train.ps1 -RunId t0a-v1 -TrainArgs "--data t0-c30-48k" [-Chunks 12]
# Chains up to -Chunks chunks. Stops chaining on DONE, a STOP file, a power stop (exit 5) or any error.
# Soft stop: create runs\<run-id>\STOP. Hard stop: tree kill on runs\gpu-job.pid.
# Writes runs\<run-id>.status and removes runs\gpu-job.pid at the end.
param([Parameter(Mandatory = $true)][string]$RunId, [string]$TrainArgs = "", [int]$Chunks = 1)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
Remove-Item Env:HF_HOME -ErrorAction SilentlyContinue
$py = Join-Path $root '.local\venv\Scripts\python.exe'
$status = "runs\$RunId.status"
$runDir = "runs\$RunId"
try {
    for ($c = 1; $c -le $Chunks; $c++) {
        "RUNNING chunk $c/$Chunks $(Get-Date -Format o)" | Out-File $status
        $argList = @('scripts\ncm_trainer.py', 'train', '--run-id', $RunId) + ($TrainArgs -split '\s+' | Where-Object { $_ })
        & $py @argList *>> "runs\$RunId.log"
        $code = $LASTEXITCODE
        "EXIT $code after chunk $c $(Get-Date -Format o)" | Out-File $status
        if ($code -ne 0 -or (Test-Path "$runDir\DONE") -or (Test-Path "$runDir\STOP")) { break }
    }
}
finally {
    Remove-Item runs\gpu-job.pid -ErrorAction SilentlyContinue
}
