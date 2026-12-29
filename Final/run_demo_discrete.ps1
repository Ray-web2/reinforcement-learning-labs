param(
    [Parameter(Mandatory=$true)][ValidateSet('circle','austria')][string]$Track,
    [Parameter(Mandatory=$true)][string]$Url
)
$ErrorActionPreference = 'Stop'
$linuxRoot = & wsl -d Ubuntu-24.04 -- wslpath -a $PSScriptRoot.Replace('\','/')
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve project path in WSL.' }
$linuxRoot = $linuxRoot.Trim()
& wsl -d Ubuntu-24.04 -- /home/ray/.local/share/racecar-training/venv/bin/python "$linuxRoot/racing_v2.py" client --model "$linuxRoot/heldout_20261127/models/${Track}_new.zip" --url $Url --device cpu
exit $LASTEXITCODE
