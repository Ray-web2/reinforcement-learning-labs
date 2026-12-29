param(
    [Parameter(Mandatory=$true)][ValidateSet('circle','austria')][string]$Track,
    [int]$Port=33333,
    [string]$StudentId='local_test'
)
$ErrorActionPreference = 'Stop'
$linuxRoot = & wsl -d Ubuntu-24.04 -- wslpath -a $PSScriptRoot.Replace('\','/')
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve project path in WSL.' }
$linuxRoot = $linuxRoot.Trim()
$scenario = if ($Track -eq 'circle') { 'circle_cw_competition_collisionStop' } else { 'austria_competition' }
& wsl -d Ubuntu-24.04 --cd "$linuxRoot/vendor/final_project_env" -- /home/ray/.local/share/racecar-training/venv/bin/python server.py --port $Port --sid $StudentId --scenario $scenario
exit $LASTEXITCODE
