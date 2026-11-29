param([ValidateRange(1024, 65535)][int]$Port = 8766)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$localUrl = "http://127.0.0.1:$Port"

function Test-LabServer {
    try {
        $options = Invoke-RestMethod -Uri "$localUrl/api/options" -TimeoutSec 2
        return $null -ne $options.functions.XOR -and $null -ne $options.defaults.initial_trials
    } catch {
        return $false
    }
}

if (Test-LabServer) {
    Write-Output "Resource Rationality Lab is already running: $localUrl"
    exit 0
}

$pythonPath = (Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$runtimeDirectory = Join-Path $projectRoot 'logs/runtime'
New-Item -ItemType Directory -Path $runtimeDirectory -Force | Out-Null
$serverProcess = Start-Process -FilePath $pythonPath -ArgumentList @('-m', 'vat', '--port', "$Port") -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $runtimeDirectory "server-$Port.out.log") -RedirectStandardError (Join-Path $runtimeDirectory "server-$Port.err.log")

for ($attempt = 0; $attempt -lt 20; $attempt++) {
    if (Test-LabServer) {
        Set-Content -LiteralPath (Join-Path $runtimeDirectory "server-$Port.pid") -Value $serverProcess.Id
        Write-Output "Resource Rationality Lab is running: $localUrl"
        Write-Output "Background process ID: $($serverProcess.Id). Stop it with: Stop-Process -Id $($serverProcess.Id)"
        exit 0
    }
    if ($serverProcess.HasExited) { break }
    Start-Sleep -Milliseconds 200
}

throw "Server did not become ready. Check $runtimeDirectory/server-$Port.err.log."
