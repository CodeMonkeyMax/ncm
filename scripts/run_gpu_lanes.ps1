# Run several GPU queues in parallel as child processes of this one, so one tree kill
# (taskkill /T /F on runs\gpu-job.pid) stops every lane. Removes the PID file when all end.
param([Parameter(Mandatory = $true)][string[]]$Queues)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
# pwsh -File passes a comma list as one string; split it here.
$Queues = $Queues | ForEach-Object { $_ -split ',' } | Where-Object { $_ }
foreach ($q in $Queues) { if (-not (Test-Path $q)) { throw "queue file not found: $q" } }
try {
    $procs = foreach ($q in $Queues) {
        Start-Process pwsh -ArgumentList '-NoProfile', '-File', 'scripts\run_gpu_queue.ps1', '-Queue', $q, '-Lane' `
            -WindowStyle Hidden -PassThru
    }
    $procs | Wait-Process
}
finally {
    Remove-Item runs\gpu-job.pid -ErrorAction SilentlyContinue
}
