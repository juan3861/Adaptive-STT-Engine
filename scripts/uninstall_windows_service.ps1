$ErrorActionPreference = "SilentlyContinue"
foreach ($tn in @("AdaptiveSTT_API_8095", "AdaptiveSTT_Dashboard_8096")) {
    Stop-ScheduledTask -TaskName $tn
    Unregister-ScheduledTask -TaskName $tn -Confirm:$false
}
foreach ($port in @(8095, 8096)) {
    Get-NetTCPConnection -LocalPort $port -State Listen | ForEach-Object {
        Stop-Process -Id $_.OwningProcess -Force
    }
}
Write-Output "AdaptiveSTT_API_8095 and AdaptiveSTT_Dashboard_8096 unregistered and stopped."
