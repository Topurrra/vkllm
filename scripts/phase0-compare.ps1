#requires -Version 5.1
# A serial benchmark of immutable builds. No configuration changes or downloads.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Reference,
    [Parameter(Mandatory)][string]$Candidate,
    [string]$Earlier,
    [Parameter(Mandatory)][string]$Model4,
    [string]$Model35, [string]$Small,
    [string]$OutputDir, [string]$Revision='working tree',
    [ValidateRange(1,32)][int]$Rounds=3, [ValidateRange(8,512)][int]$Tokens=32,
    [ValidateRange(1,256)][int]$Threads=4, [ValidateRange(30,3600)][int]$TimeoutSeconds=240,
    [switch]$CpuOnly,
    [ValidateRange(0,512)][int]$VulkanLayers=0,
    [switch]$CpuControl, [switch]$IncludeAuto
)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
if (!$OutputDir) { $OutputDir=Join-Path $root 'bench\reports' }
$tag='phase0-'+(Get-Date -Format 'yyyyMMdd-HHmmss')+'-'+[guid]::NewGuid().ToString('N').Substring(0,8)
$null=New-Item -ItemType Directory -Path $OutputDir -Force
$report=Join-Path (Get-Item -LiteralPath $OutputDir).FullName "$tag.jsonl"
$work=Join-Path ([IO.Path]::GetTempPath()) $tag
$utf8=[Text.UTF8Encoding]::new($false)
$inv=[Globalization.CultureInfo]::InvariantCulture
$promptText='Explain how computer memory works. Give three numbered examples in plain English.'
$errorsFound=0
function Write-BenchRecord($item) {
    $line=ConvertTo-Json -InputObject $item -Compress -Depth 6
    [IO.File]::AppendAllText($report,$line+[Environment]::NewLine,$utf8)
}
function Get-BenchNumber([string]$text,[string]$pattern) {
    $found=[regex]::Match($text,$pattern)
    if ($found.Success) { return [double]::Parse($found.Groups[1].Value,$inv) }
    return $null
}
function Get-BenchMedian([double[]]$numbers) {
    if (!$numbers.Count) { return }
    $sorted=@($numbers | Sort-Object)
    $i=[int][math]::Floor($sorted.Count/2)
    if ($sorted.Count%2) { return $sorted[$i] }
    return ($sorted[$i-1]+$sorted[$i])/2
}
function Invoke-BenchRun($file,[string[]]$options) {
    $psi=[Diagnostics.ProcessStartInfo]::new()
    $psi.FileName=$file
    $psi.WorkingDirectory=$work
    $psi.UseShellExecute=$false
    $psi.CreateNoWindow=$true
    $psi.RedirectStandardInput=$true
    $psi.RedirectStandardOutput=$true
    $psi.RedirectStandardError=$true
    $psi.StandardErrorEncoding=$utf8
    $psi.Arguments=(@(foreach ($word in $options) {
        if ($word -match '["\r\n]' -or $word.EndsWith('\')) { throw 'Unsafe command argument.' }
        '"'+$word+'"'
    }) -join ' ')
    foreach ($key in @($psi.EnvironmentVariables.Keys)) {
        if ($key -match '^(VKLLM_|QWEN4PC_|MIMALLOC_)') { $psi.EnvironmentVariables.Remove($key) }
    }
    $psi.EnvironmentVariables['LOCALAPPDATA']=$work
    $out=[IO.MemoryStream]::new()
    $clock=[Diagnostics.Stopwatch]::StartNew()
    $process=[Diagnostics.Process]::Start($psi)
    try {
        $process.StandardInput.Close()
        $copy=$process.StandardOutput.BaseStream.CopyToAsync($out)
        $read=$process.StandardError.ReadToEndAsync()
        $timeout=!$process.WaitForExit(1000*$TimeoutSeconds)
        if ($timeout) {
            if (!$process.HasExited) { $process.Kill() }
            if (!$process.WaitForExit(10000)) { throw "Process $($process.Id) did not stop. No further models loaded." }
        }
        $clock.Stop()
        if (!$copy.Wait(15000) -or !$read.Wait(15000)) { throw 'Output streams did not close.' }
        $log=$read.Result
        $sha=[Security.Cryptography.SHA256]::Create()
        try { $digest=[BitConverter]::ToString($sha.ComputeHash($out.ToArray())).Replace('-','') }
        finally { $sha.Dispose() }
        $result=[ordered]@{
            exit=$process.ExitCode; timed_out=$timeout; wall_ms=$clock.ElapsedMilliseconds
            prompt_tokens=Get-BenchNumber $log 'prompt: (\d+) tokens'
            answer_tokens=Get-BenchNumber $log 'answer: (\d+) tokens'
            prefill=Get-BenchNumber $log 'prompt: \d+ tokens, ([\d.]+) tok/s'
            decode=Get-BenchNumber $log 'answer: \d+ tokens, ([\d.]+) tok/s'
            first_s=Get-BenchNumber $log 'first answer ([\d.]+)'
            engine_s=Get-BenchNumber $log 'total ([\d.]+)'
            peak_bytes=Get-BenchNumber $log 'boundary=turn-end [^\r\n]*rss_os_peak=(\d+)'
            stdout_sha256=$digest; output=$utf8.GetString($out.ToArray()); log=$log
        }
        return $result
    } finally {
        if (!$process.HasExited) { $process.Kill(); $process.WaitForExit() }
        $process.Dispose()
        $out.Dispose()
    }
}
$builds=[ordered]@{reference=$Reference; candidate=$Candidate}
if ($Earlier) { $builds['earlier']=$Earlier }
$models=[ordered]@{}
if ($Small) { $models['small']=$Small }
$models['4B']=$Model4
if ($Model35) { $models['35B']=$Model35 }
$routes=@('cpu')
if (($CpuControl -or $IncludeAuto) -and !$VulkanLayers) { throw 'Use -CpuControl and -IncludeAuto only with -VulkanLayers.' }
if ($VulkanLayers) {
    if ($CpuOnly) { throw 'Choose either -CpuOnly or -VulkanLayers.' }
    $routes=@('vulkan')
    if ($IncludeAuto) { $routes+='auto' }
} elseif (!$CpuOnly) { $routes+='auto' }
$bins=@{}
$null=New-Item -ItemType Directory -Path $work
$ini=Join-Path $work 'empty.ini'
Write-Host "Report $report"
try {
    [IO.File]::WriteAllText($ini,"; isolated benchmark"+[Environment]::NewLine,$utf8)
    $machine=@{}
    try {
        $machine.cpu=(Get-CimInstance Win32_Processor).Name
        $machine.gpu=@(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion)
        $machine.memory=Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory
    } catch { $machine.note='Some hardware information unavailable' }
    Write-BenchRecord @{type='environment'; machine=$machine; rounds=$Rounds; limit=$Tokens; threads=$Threads; revision=$Revision; cpu_control=[bool]$CpuControl; vulkan_layers=$VulkanLayers; builds=$builds; ordering='rotating, diagnostic round 0 excluded, fresh processes, OS cache uncontrolled'}
    foreach ($arm in $builds.Keys) {
        foreach ($route in $routes) {
            $name=if ($route -eq 'cpu' -or ($route -eq 'vulkan' -and $CpuControl -and $arm -ne 'candidate')) {'vkllm-cpu.exe'} else {'vkllm-vulkan.exe'}
            $bin=(Get-Item -LiteralPath (Join-Path $builds[$arm] $name)).FullName
            $bins["$arm/$route"]=$bin
            Write-BenchRecord @{type='binary'; arm=$arm; route=$route; path=$bin; hash=(Get-FileHash -LiteralPath $bin -Algorithm SHA256).Hash}
        }
    }
    foreach ($model in $models.Keys) {
        $path=(Get-Item -LiteralPath $models[$model]).FullName
        Write-Host "Hashing $model"
        Write-BenchRecord @{type='model'; model=$model; path=$path; hash=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash}
        foreach ($route in $routes) {
            $opts=@('--config',$ini,'-m',$path,'-c','4096','-t',"$Threads",'--kv-type','f16','--temp','0','--seed','42','--effort','off','--fast-scores','off','--mtp','off','--draft-gpu-layers','0','-n',"$Tokens",'-p',$promptText)
            $cpuOpts=$opts+@('--gpu','0','--gpu-prefill-only','off')
            if ($route -eq 'cpu') { $opts=$cpuOpts }
            elseif ($route -eq 'vulkan') {
                $opts+=@('--gpu',"$VulkanLayers",'--gpu-prefill-only','off','--gpu-head','0','--gpu-experts','0','--gpu-expert-cache','0')
            } else { $opts+=@('--auto') }
            $all=@()
            $arms=@($builds.Keys)
            $bad=$false
            for ($round=0;$round -le $Rounds;$round++) {
                for ($j=0;$j -lt $arms.Count;$j++) {
                    $index=($j+[math]::Max(0,$round-1))%$arms.Count
                    $arm=$arms[$index]
                    $control=$CpuControl -and $route -eq 'vulkan' -and $arm -ne 'candidate'
                    $options=if ($control) { $cpuOpts } else { $opts }
                    if (!$round) {
                        $options=@('--memory-report')+$options+@('--profile')
                        if ($route -eq 'auto') { $options+='--auto-explain' }
                    }
                    $r=Invoke-BenchRun $bins["$arm/$route"] $options
                    $r.type='sample'; $r.arm=$arm; $r.model=$model; $r.route=$route; $r.round=$round; $r.options=$options
                    $r.cpu_control=$control
                    if ($route -eq 'vulkan' -and !$control) {
                        $r.offload_confirmed=$r.log -match "gpu: [^\r\n]+, $VulkanLayers layers .*uploaded in"
                        if (!$round) {
                            $r.offload_confirmed=$r.offload_confirmed -and
                                ($r.log -match 'GPU_EVIDENCE_ROUTE [^\r\n]*boundary=request-complete [^\r\n]*layer_calls=[1-9]') -and
                                ($r.log -notmatch '(device_lost|completion_unknown|submit_fail|wait_fail)=[1-9]')
                        }
                        if (!$r.offload_confirmed) { $bad=$true }
                    }
                    $all+=$r
                    Write-BenchRecord $r
                    Write-Host "$model $route $arm round=$round exit=$($r.exit) decode=$($r.decode) first=$($r.first_s)"
                    if ($r.timed_out -or $r.log -match '(device_lost|completion_unknown)=[1-9]') {
                        throw "Device completion or process status uncertain. Stopped after $model $route $arm. Inspect $report"
                    }
                    if ($r.exit -or $r.timed_out -or !$r.prompt_tokens -or !$r.answer_tokens -or !$r.prefill -or !$r.decode -or $null -eq $r.first_s -or !$r.output.Trim()) { $bad=$true }
                }
                if ($bad) { break }
            }
            $distinct=@($all | ForEach-Object { $_.stdout_sha256 } | Sort-Object -Unique)
            if ($distinct.Count -ne 1 -or $bad) { $errorsFound++ }
            foreach ($arm in $arms) {
                $samples=@($all | Where-Object { $_.arm -eq $arm -and $_.round -and !$_.exit -and $_.decode -and $null -ne $_.first_s })
                $summary=[ordered]@{type='summary'; model=$model; route=$route; arm=$arm; timed=$samples.Count; unique_outputs=$distinct.Count; incomplete=$bad}
                if ($samples.Count) {
                    foreach ($metric in @('prefill','decode','first_s','engine_s','wall_ms')) {
                        $values=@($samples | ForEach-Object { if ($null -ne $_[$metric]) { $_[$metric] } })
                        if ($values.Count -eq $samples.Count) { $summary[$metric]=Get-BenchMedian $values }
                    }
                }
                Write-BenchRecord $summary
            }
        }
    }
    Write-BenchRecord @{type='end'; review_groups=$errorsFound}
    Write-Host "Complete. Review groups $errorsFound. Report $report"
} finally {
    if (Test-Path -LiteralPath $ini) { Remove-Item -LiteralPath $ini }
    if (!(Get-ChildItem -LiteralPath $work -Force)) { Remove-Item -LiteralPath $work }
}
if ($errorsFound) { exit 2 }
