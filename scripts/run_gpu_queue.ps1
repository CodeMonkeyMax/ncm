# Run sample_candidates.py jobs one after another in the background.
# Each line of the queue file: <run-id> <sample_candidates.py arguments without --run-id>
# Writes runs\<queue-name>.status (RUNNING <id> / DONE / FAILED <id>) and removes runs\gpu-job.pid
# when it ends, whether it succeeds or fails.
param([Parameter(Mandatory = $true)][string]$Queue, [switch]$Lane)
# -Lane: started by run_gpu_lanes.ps1; the parent owns runs\gpu-job.pid.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
Remove-Item Env:HF_HOME -ErrorAction SilentlyContinue
$py = Join-Path $root '.local\venv\Scripts\python.exe'
$name = [IO.Path]::GetFileNameWithoutExtension($Queue)
$status = "runs\$name.status"
if (-not (Test-Path $Queue)) { "FAILED queue file not found: $Queue" | Out-File $status; exit 1 }
try {
    foreach ($line in Get-Content $Queue) {
        if (-not $line.Trim() -or $line.TrimStart().StartsWith('#')) { continue }
        $parts = $line.Trim() -split '\s+'
        $id = $parts[0]
        $rest = $parts[1..($parts.Length - 1)]
        "RUNNING $id $(Get-Date -Format o)" | Out-File $status
        & $py scripts/sample_candidates.py --run-id $id @rest *> "runs\$id.log"
        if ($LASTEXITCODE -ne 0) { "FAILED $id" | Out-File $status; exit 1 }
    }
    "DONE $(Get-Date -Format o)" | Out-File $status
}
finally {
    if (-not $Lane) { Remove-Item runs\gpu-job.pid -ErrorAction SilentlyContinue }
}
