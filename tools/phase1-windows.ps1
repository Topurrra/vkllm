#requires -Version 5.1
# Compatibility entry for existing private wrappers. Keep all benchmark logic in scripts/.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Laptop','PC')][string]$Machine,
    [Parameter(Mandatory)][string]$Model4,
    [string]$Model35, [string]$BuildDir, [string]$BuildRevision = 'unspecified',
    [string]$OutputDir = [Environment]::GetFolderPath('DesktopDirectory'),
    [switch]$Quick, [switch]$Include35B, [switch]$SkipServer, [switch]$CpuOnly, [switch]$ServerOnly, [switch]$Trace35B,
    [switch]$TraceLayers35B, [switch]$TraceStages35B, [switch]$TraceHC35B, [switch]$CompareHC35B,
    [switch]$FinalPC,
    [ValidateRange(60,7200)][int]$TimeoutSeconds = 600
)
& (Join-Path $PSScriptRoot '..\scripts\phase1-windows.ps1') @PSBoundParameters
