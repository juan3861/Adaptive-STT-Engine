$ErrorActionPreference = "Stop"

$Root = "F:\ADAPTIVE_STT_ENGINE"
$Logs = Join-Path $Root "logs"
New-Item -ItemType Directory -Path $Logs -Force | Out-Null

$PythonExe = (Get-Command python).Source
$ConhostExe = Join-Path $env:WINDIR "System32\conhost.exe"
if (-not (Test-Path $ConhostExe)) { $ConhostExe = "conhost.exe" }

# Stop scheduled tasks and any orphaned supervisor/API/dashboard workers before registering
Stop-ScheduledTask -TaskName "AdaptiveSTT_API_8095" -ErrorAction SilentlyContinue
Stop-ScheduledTask -TaskName "AdaptiveSTT_Dashboard_8096" -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='conhost.exe'" | Where-Object {
    $_.CommandLine -match 'serve_supervised\.py|run_dashboard\.py|ADAPTIVE_STT_ENGINE\\cli\.py'
} | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
foreach ($port in @(8095, 8096)) {
    Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | ForEach-Object {
        Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
    }
}
Start-Sleep -Milliseconds 900

$UserId = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

function Register-PersistentTask {
    param(
        [string]$TaskName,
        [string]$ScriptPath
    )
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    $action = New-ScheduledTaskAction -Execute $ConhostExe -Argument "--headless `"$PythonExe`" `"$ScriptPath`"" -WorkingDirectory $Root
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $UserId
    $settings = New-ScheduledTaskSettingsSet `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -StartWhenAvailable `
        -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
        -RestartCount 999 `
        -RestartInterval (New-TimeSpan -Minutes 1) `
        -MultipleInstances IgnoreNew `
        -Hidden
    $principal = New-ScheduledTaskPrincipal -UserId $UserId -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force | Out-Null
    # Promote from Windows Task Scheduler default Priority 7 (BelowNormal + background IO/RAM trimming) to Priority 4 (Normal interactive)
    $xml = Export-ScheduledTask -TaskName $TaskName
    if ($xml -match '<Priority>\d+</Priority>') {
        $xml = $xml -replace '<Priority>\d+</Priority>', '<Priority>4</Priority>'
    } else {
        $xml = $xml -replace '</Settings>', "  <Priority>4</Priority>`r`n  </Settings>"
    }
    Register-ScheduledTask -TaskName $TaskName -Xml $xml -User $UserId -Force | Out-Null
    Start-ScheduledTask -TaskName $TaskName
}

Register-PersistentTask -TaskName "AdaptiveSTT_API_8095" -ScriptPath (Join-Path $Root "scripts\serve_supervised.py")
Register-PersistentTask -TaskName "AdaptiveSTT_Dashboard_8096" -ScriptPath (Join-Path $Root "dashboard\run_dashboard.py")

# Wait for API 8095 & Dashboard 8096 ready
$ready = $false
for ($i = 0; $i -lt 50; $i++) {
    try {
        $h = Invoke-RestMethod -Uri "http://127.0.0.1:8095/health" -TimeoutSec 3
        $d = (Invoke-WebRequest -Uri "http://127.0.0.1:8096/" -UseBasicParsing -TimeoutSec 3).StatusCode
        if ($h.status -eq "ok" -and $d -eq 200) {
            [PSCustomObject]@{
                version = $h.version
                gpu_circuit = $h.gpu_circuit_state
                gpu_healthy = $h.whisper_gpu_healthy
                sortformer = $h.streaming_sortformer_available
                livekit_eot = $h.livekit_semantic_eot_available
                redimnet = $h.redimnet_dual_biometrics_available
                dnsmos = $h.dnsmos_p835_available
                aecmos = $h.aecmos_available
                micro_batch = $h.parakeet_micro_batching_active
                dashboard_http = $d
            } | ConvertTo-Json
            $ready = $true
            break
        }
    } catch {}
    Start-Sleep -Seconds 2
}

if (-not $ready) {
    throw "Persistent services failed to respond on 8095/8096 within 100s."
}
