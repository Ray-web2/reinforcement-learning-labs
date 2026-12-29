param(
    [Parameter(Mandatory=$true)][ValidateSet('circle','austria')][string]$Track,
    [Parameter(Mandatory=$true,ParameterSetName='Url')][string]$Url,
    [Parameter(Mandatory=$true,ParameterSetName='Code')][ValidatePattern('^[A-Za-z0-9]{5}$')][string]$Code
)
$ErrorActionPreference = 'Stop'
$modelPath = Join-Path $PSScriptRoot "demo_models/continuous_full_motor/$Track.zip"
$manifestPath = Join-Path $PSScriptRoot 'demo_models/continuous_full_motor/recording_manifest.json'
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$expectedHash = $manifest.models.$Track.sha256
$actualHash = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash
if (-not $expectedHash -or $actualHash -ne $expectedHash) { throw 'Demo model checksum mismatch. Restore the validated model before running.' }
$linuxRoot = & wsl -d Ubuntu-24.04 -- wslpath -a $PSScriptRoot.Replace('\','/')
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve project path in WSL.' }
$linuxRoot = $linuxRoot.Trim()
Write-Host "Running continuous full-motor model: $Track"
Write-Host "Verified model: $modelPath"
if ($PSCmdlet.ParameterSetName -eq 'Code') {
    Write-Host "Demo code: $Code"
    & wsl -d Ubuntu-24.04 -- /home/ray/.local/share/racecar-training/venv/bin/python -u "$linuxRoot/client_demo.py" --track $Track --code $Code
} else {
    Write-Host "Server: $Url"
    & wsl -d Ubuntu-24.04 -- /home/ray/.local/share/racecar-training/venv/bin/python -u "$linuxRoot/client_demo.py" --track $Track --url $Url
}
exit $LASTEXITCODE

