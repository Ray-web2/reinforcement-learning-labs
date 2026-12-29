# Launch from Windows; arguments are forwarded to the WSL Python process.
$ErrorActionPreference = 'Stop'
$windowsRoot = $PSScriptRoot.Replace('\', '/')
$resolvedRoot = & wsl -d Ubuntu-24.04 -- wslpath -a $windowsRoot
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve project path in WSL.' }
$linuxRoot = $resolvedRoot.Trim()
& wsl -d Ubuntu-24.04 -- /home/ray/.local/share/racecar-training/venv/bin/python "$linuxRoot/racing.py" @args
exit $LASTEXITCODE
