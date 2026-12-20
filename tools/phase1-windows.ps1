#requires -Version 5.1
# Windows owner-run comparison. No downloads, builds, profile edits or non-loopback requests.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Laptop','PC')][string]$Machine,
    [Parameter(Mandatory)][string]$Model4,
    [string]$Model35, [string]$BuildDir, [string]$BuildRevision = 'unspecified',
    [string]$OutputDir = [Environment]::GetFolderPath('DesktopDirectory'),
    [switch]$Quick, [switch]$Include35B, [switch]$SkipServer, [switch]$CpuOnly, [switch]$ServerOnly, [switch]$Trace35B,
    [switch]$TraceLayers35B, [switch]$TraceStages35B, [switch]$TraceHC35B, [switch]$CompareHC35B,
    [ValidateRange(60,7200)][int]$TimeoutSeconds = 600
)
$ErrorActionPreference = 'Stop'
if ($CompareHC35B) {
    if ($TraceHC35B) { throw 'Run CompareHC35B separately.' }
    $TraceHC35B = $true
}
if ($TraceHC35B) {
    if ($TraceStages35B -or $TraceLayers35B) { throw 'Run TraceHC35B separately.' }
    $TraceStages35B = $true
}
if ($TraceStages35B) {
    if ($TraceLayers35B) { throw 'Run TraceStages35B separately.' }
    $TraceLayers35B = $true
}
if (($Trace35B -or $TraceLayers35B) -and ($Machine -ne 'PC' -or !$Model35 -or $ServerOnly -or $CpuOnly -or $Quick -or $Include35B -or ($Trace35B -and $TraceLayers35B))) { throw 'Choose one 35B trace with the PC preset, Model35 and both binaries. Run separately.' }
if ($ServerOnly -and ($SkipServer -or $Include35B)) { throw 'ServerOnly requires the 4B server and excludes Include35B.' }
$turns = @('A','B','A-again','A-new-question')
$repo = Split-Path -Parent $PSScriptRoot
if (!$BuildDir) {
    $BuildDir = if ($Machine -eq 'PC') { Join-Path $repo 'bench\phase1' } else { Join-Path $repo 'build\u56' }
}
$utf8 = [Text.UTF8Encoding]::new($false)
$inv = [Globalization.CultureInfo]::InvariantCulture
$id = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0,8)
$report = Join-Path $OutputDir "vkllm-phase1-$Machine-$id.txt"
$scratch = Join-Path ([IO.Path]::GetTempPath()) "vkllm-$id"
$ini = Join-Path $scratch 'empty.ini'
$reference = Join-Path $scratch 'router-reference.bin'
$cpu = Join-Path $BuildDir 'vkllm-cpu.exe'
$vk = Join-Path $BuildDir 'vkllm-vulkan.exe'
$notes = [Collections.Generic.List[string]]::new()
$rounds = if ($Quick) { 1 } else { 3 }
$tokens = if ($Quick) { 32 } else { 64 }
$promptText = 'Explain how computer memory works. Give three numbered examples in plain English.'
function Write-Record([string]$Line) {
    [IO.File]::AppendAllText($report,$Line + [Environment]::NewLine,$utf8)
}
function Write-ProgressLine([string]$Line) {
    $stamp = '[{0:HH:mm:ss}] {1}' -f (Get-Date),$Line
    Write-Host $stamp
    Write-Record $stamp
}
function Add-Observation([string]$Line) {
    $notes.Add($Line)
    Write-ProgressLine $Line
}
function Get-TextHash([string]$Value) {
    $h = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($h.ComputeHash($utf8.GetBytes($Value))).Replace('-','') }
    finally { $h.Dispose() }
}
function Start-Engine([string]$File,[string[]]$Options,[string]$Key='', [string]$TraceMode='', [string]$LayerMode='', [bool]$NoCoop=$false) {
    $psi = [Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $File
    $psi.WorkingDirectory = $scratch
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.RedirectStandardInput = $true
    $psi.StandardOutputEncoding = $utf8
    $psi.StandardErrorEncoding = $utf8
    $psi.Arguments = (@(foreach ($arg in $Options) {
        if ($arg -match '["\r\n]' -or $arg.EndsWith('\')) { throw 'Invalid path or argument.' }
        '"' + $arg + '"'
    }) -join ' ')
    foreach ($k in @($psi.EnvironmentVariables.Keys)) {
        if ($k -match '^(VKLLM_|QWEN4PC_|MIMALLOC_)') { $psi.EnvironmentVariables.Remove($k) }
    }
    $psi.EnvironmentVariables['LOCALAPPDATA'] = $scratch
    if ($Key) { $psi.EnvironmentVariables['VKLLM_API_KEY'] = $Key }
    if ($TraceMode) { $psi.EnvironmentVariables['VKLLM_GREEDY_TRACE'] = $TraceMode }
    if ($LayerMode) {
        if ($TraceStages35B) {
            $psi.EnvironmentVariables['VKLLM_MOE_STAGES'] = '1'
            if ($TraceHC35B) { $psi.EnvironmentVariables['VKLLM_MOE_HC'] = '1' }
            if ($LayerMode -eq 'delta-off') {
                $psi.EnvironmentVariables['VKLLM_DELTA_REG'] = '0'
                Write-Record 'VKLLM_DELTA_REG=0'
                $LayerMode='compare'
            }
        }
        $psi.EnvironmentVariables['VKLLM_MOE_TRACE'] = $LayerMode
        $psi.EnvironmentVariables['VKLLM_MOE_REFERENCE'] = $reference
        if ($NoCoop) { $psi.EnvironmentVariables['VKLLM_COOP'] = '0' }
        Write-Record "MoE trace=$LayerMode disable_coop=$NoCoop"
    }
    if ($Options -contains '--memory-report') { $psi.EnvironmentVariables['VKLLM_GPU_TRAFFIC'] = '1' }
    Write-Record ('Command: "' + $File + '" ' + $psi.Arguments)
    $p = [Diagnostics.Process]::Start($psi)
    try {
        $p.StandardInput.Close()
        return [pscustomobject]@{ P=$p; StdOut=$p.StandardOutput.ReadToEndAsync(); StdErr=$p.StandardError.ReadToEndAsync() }
    } catch {
        if (!$p.HasExited) { $p.Kill() }
        $p.Dispose()
        throw
    }
}
function Close-Engine($Run) {
    $p = $Run.P
    try {
        if (!$p.HasExited) {
            try { $p.Kill() } catch { if (!$p.HasExited) { throw } }
            if (!$p.WaitForExit(8000)) { throw "Engine PID $($p.Id) did not stop. Check Task Manager." }
        }
        if (!$Run.StdErr.Wait(8000) -or !$Run.StdOut.Wait(8000)) { throw 'Output pipes did not close.' }
        $errText = $Run.StdErr.Result
        $outText = $Run.StdOut.Result
        Write-Record ('stderr' + [Environment]::NewLine + $errText)
        Write-Record ('stdout' + [Environment]::NewLine + $outText)
        if ($errText -match 'device_lost=1|completion_unknown=1|GPU_EVIDENCE_OPS [^\r\n]*failed=1|completion unknown|VK_ERROR_DEVICE_LOST') {
            throw 'GPU fault recorded. Stopping before another run.'
        }
        return [pscustomobject]@{ Code=$p.ExitCode; Output=$outText; Log=$errText }
    } finally { $p.Dispose() }
}
function Invoke-Engine([string]$Label,[string]$File,[string[]]$Options,[string]$TraceMode='', [string]$LayerMode='', [bool]$NoCoop=$false) {
    Write-ProgressLine $Label
    $run = Start-Engine $File $Options '' $TraceMode $LayerMode $NoCoop
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $next = 20
    $expired = $false
    try {
        while (!$run.P.WaitForExit(500)) {
            $s = [int]$clock.Elapsed.TotalSeconds
            if ($s -ge $TimeoutSeconds) { $expired = $true; break }
            if ($s -ge $next) { Write-ProgressLine "$Label still running ($s s)"; $next += 20 }
        }
    } finally { $result = Close-Engine $run }
    if ($expired) { throw "$Label timed out after $TimeoutSeconds seconds." }
    Write-Record "Exit=$($result.Code) elapsed_ms=$($clock.ElapsedMilliseconds)"
    if ($result.Code -ne 0) { throw "$Label exited with code $($result.Code). See stderr in report." }
    return $result
}
function Get-Field([string]$Text,[string]$Pattern) {
    $match = [regex]::Match($Text,$Pattern)
    if ($match.Success) { return $match.Groups[1].Value }
    return 'unknown'
}
function Write-DeviceSummary([string]$Text) {
    $lines = @($Text -split '\r?\n' | Where-Object { $_ -match '^GPU_EVIDENCE_\w+ role=target boundary=request-complete ' })
    $calls = Get-Field ($lines -join ' ') 'layer_calls=(\d+)'
    $device = Get-Field $Text 'GPU_EVIDENCE role=target boundary=request-complete device="([^"]+)"'
    $reason = Get-Field $Text 'GPU_ROUTE role=target boundary=request-complete reason=([^\r\n]+)'
    Add-Observation "Auto diagnostic device=$device route=$reason completed layer calls=$calls"
    $total = $lines | Where-Object { $_ -like 'GPU_EVIDENCE_TOTAL *' } | Select-Object -Last 1
    if (!($total -match ' reserved=(\d+) peak=(\d+)')) {
        Add-Observation "Auto completed layer calls=$calls. No comparable target GPU allocation totals."
        return
    }
    $reserved = [decimal]$Matches[1]; $peak = [decimal]$Matches[2]
    $roleSum = $heapSum = $peakSum = [decimal]0
    $roles = $heaps = 0
    foreach ($line in $lines) {
        if ($line -match '^GPU_EVIDENCE_ROLE .* reserved=(\d+) peak=\d+ at_peak=(\d+)') {
            $roleSum += [decimal]$Matches[1]; $peakSum += [decimal]$Matches[2]; $roles++
        }
        if ($line -match '^GPU_EVIDENCE_HEAP .* owned=(\d+) ') { $heapSum += [decimal]$Matches[1]; $heaps++ }
    }
    $agreement = if (!$heaps -or !$roles) { 'unknown' } elseif ($reserved -eq $roleSum -and $reserved -eq $heapSum -and $peak -eq $peakSum) { 'equal' } else { 'REVIEW' }
    Add-Observation "Auto completed layer calls=$calls GPU reserved=$reserved peak=$peak roleSum=$roleSum heapSum=$heapSum atPeak=$peakSum accounting=$agreement"
}

function Get-ModelOptions([string]$Path) {
    return @('--config',$ini,'-m',$Path,'-c','4096','--temp','0','--seed','42','--effort','off',
        '--fast-scores','off','--mtp','off','--draft-gpu-layers','0')
}
function Invoke-Comparison([string]$Name,[string]$Path) {
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Missing $Name model $Path" }
    $Path = (Get-Item -LiteralPath $Path).FullName
    Write-ProgressLine "Reading $Name model identity and SHA256 (large files can take a minute)"
    Write-Record "SHA256 $((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash) $Path"
    $null = Invoke-Engine "$Name identity" $cpu @('--identify',$Path)
    $base = @(Get-ModelOptions $Path) + @('-n',"$tokens",'-p',$promptText)
    $pins = @('--gpu','0','--gpu-prefill-only','off')
    $arms = @('CPU')
    if (!$CpuOnly) { $arms += 'Auto' }
    $samples = @{ CPU=@(); Auto=@() }
    $hashes = @{}
    for ($i=0; $i -le $rounds; $i++) {
        $order = $arms.Clone()
        if ($i % 2 -eq 0 -and $i -gt 0) { [array]::Reverse($order) }
        foreach ($arm in $order) {
            $file = $vk
            $opts = $base + @('--auto')
            if ($arm -eq 'CPU') { $file=$cpu; $opts=$base+$pins }
            if ($i -eq 0) {
                $phase = 'diagnostic warm-up'
                $opts = @('--memory-report') + $opts + @('--profile')
                if ($arm -eq 'Auto') { $opts += '--auto-explain' }
            } else { $phase = "timed $i/$rounds" }
            $run = Invoke-Engine "$Name $arm $phase" $file $opts
            $speed = Get-Field $run.Log 'answer: \d+ tokens, ([\d.]+) tok/s'
            $count = Get-Field $run.Log 'answer: (\d+) tokens'
            $first = Get-Field $run.Log 'first answer ([\d.]+)'
            $prefill = Get-Field $run.Log 'prompt: \d+ tokens, ([\d.]+) tok/s'
            $digest = Get-TextHash $run.Output
            $meaningful = $first -ne 'unknown' -and ![string]::IsNullOrWhiteSpace($run.Output)
            if ($i -eq 0) {
                $hashes[$arm] = $digest
                $rss = Get-Field $run.Log 'boundary=turn-end [^\r\n]*rss_os_peak=(\d+)'
                Add-Observation "$Name $arm process peak bytes=$rss"
                if ($arm -eq 'Auto') { Write-DeviceSummary $run.Log }
            }
            $vsCpu = if (!$meaningful) { 'NO_VISIBLE_ANSWER' } elseif ($digest -eq $hashes.CPU) { 'equal' } else { 'different' }
            $sameArm = if ($digest -eq $hashes[$arm]) { 'equal' } else { 'different' }
            Add-Observation "$Name $arm $phase prefill=$prefill answer_tokens=$count decode=$speed tok/s first_answer_s=$first vs_CPU=$vsCpu vs_diagnostic=$sameArm stdout_SHA256=$digest"
            if ($i -and $meaningful -and $speed -ne 'unknown') { $samples[$arm] += [double]::Parse($speed,$inv) }
        }
    }
    foreach ($arm in $arms) {
        $sorted = @($samples[$arm] | Sort-Object)
        if ($sorted.Count -eq $rounds) {
            $median = $sorted[[int][math]::Floor($rounds/2)]
            Add-Observation "$Name $arm median decode $median tok/s ($rounds timed runs)"
        } else { Add-Observation "$Name $arm timing incomplete. Review output and placement." }
    }
}

function Confirm-HCExecution([string]$Name,[string]$Log) {
    $policy = if ($Name -eq 'cpu-full') { 'full' } else { 'default' }
    $count = Get-Field $Log "HC_EXECUTION policy=$policy full_projections=(\d+)"
    if ($count -eq 'unknown' -or (($policy -eq 'full') -ne ([long]$count -gt 0))) {
        throw "Missing or inconsistent HC execution evidence for $Name"
    }
}
function Invoke-HCTiming($Routes,[string[]]$BaseOptions) {
    $prefill = @{}
    $decode = @{}
    $hashes = @{}
    foreach ($arm in @('cpu','cpu-full')) { $prefill[$arm]=@(); $decode[$arm]=@() }
    for ($i=0; $i -le $rounds; $i++) {
        $order = if ($i % 2) { @('cpu-full','cpu') } else { @('cpu','cpu-full') }
        foreach ($arm in $order) {
            $run = Invoke-Engine "35B $arm untraced round $i ($rounds timed, 0 warm-up)" $vk ($BaseOptions + $Routes[$arm])
            Confirm-HCExecution $arm $run.Log
            $p = Get-Field $run.Log 'prompt: \d+ tokens, ([\d.]+) tok/s'
            $d = Get-Field $run.Log 'answer: 38 tokens, ([\d.]+) tok/s'
            if ($p -eq 'unknown' -or $d -eq 'unknown') { throw "Missing matched 38-token timings for $arm" }
            $hash = Get-TextHash $run.Output
            if (!$i) { $hashes[$arm]=$hash; continue }
            if ($hashes[$arm] -ne $hash) { Add-Observation "$arm output changed since warm-up in round $i" }
            $prefill[$arm] += [double]::Parse($p,$inv)
            $decode[$arm] += [double]::Parse($d,$inv)
        }
    }
    foreach ($arm in @('cpu','cpu-full')) {
        $mid = [int][math]::Floor($rounds/2)
        $p = @($prefill[$arm] | Sort-Object)[$mid]
        $d = @($decode[$arm] | Sort-Object)[$mid]
        Add-Observation "$arm untraced medians over $rounds rounds, prefill=$p decode=$d tok/s, warm-up stdout_SHA256=$($hashes[$arm])"
    }
}
function Invoke-GreedyComparison {
    $path = (Get-Item -LiteralPath $Model35).FullName
    Write-ProgressLine '35B diagnostic only. Hashing the model before collecting token IDs and scores.'
    Write-Record "Model SHA256 $((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash) $path"
    $limit = if ($TraceLayers35B) { '38' } else { '64' }
    $base = @('--memory-report') + @(Get-ModelOptions $path) + @('-n',$limit,'-p',$promptText)
    $fixed = @('-t','24','-b','512','--kv-type','f16','--preload','on','--engram-cache','on',
        '--repack','off','--presence-penalty','1.5','--gpu-prefill-only','off','--gpu-experts','0')
    $hostHead = @('--gpu-head','0','--gpu-sample','0')
    $cache = @('--gpu','40','--gpu-expert-cache','3671')
    $head = $cache + @('--gpu-head','1','--gpu-sample','1')
    $routes = [ordered]@{
        'original-cpu' = @('--gpu','0','--gpu-prefill-only','off')
        'original-auto' = @('--auto','--auto-explain')
        'auto-scores' = @('--auto','--auto-explain')
        'cpu' = $fixed + $hostHead + @('--gpu','0','--gpu-expert-cache','0')
        'layers' = $fixed + $hostHead + @('--gpu','40','--gpu-expert-cache','0','--moe-prefill-gpu','0')
        'experts' = $fixed + $hostHead + $cache + @('--moe-prefill-gpu','0')
        'grouped' = $fixed + $hostHead + $cache + @('--moe-prefill-gpu','1')
        'head' = $fixed + $head
        'gpu-pick' = $fixed + $cache + @('--gpu-head','1','--gpu-sample','0')
        'native' = $fixed + $head
    }
    if ($TraceLayers35B) {
        $layers = $routes['layers']
        $grouped = $routes['grouped']
        $routes = [ordered]@{
            'cpu' = $routes['cpu']
            'layers' = $layers
            'layers-no-coop' = $layers
            'layers-fixed' = $layers
            'layers-fixed-no-coop' = $layers
            'grouped' = $grouped
            'grouped-no-coop' = $grouped
        }
        if ($TraceStages35B) {
            $routes = [ordered]@{
                'cpu' = $routes['cpu']
                'layers' = $layers
                'layers-no-coop' = $layers
                'layers-delta-off' = $layers
                'layers-fixed-ids' = $layers
                'layers-fixed' = $layers
                'grouped' = $grouped
            }
            if ($TraceHC35B) {
                $routes = [ordered]@{ 'cpu' = $routes['cpu']; 'layers' = $layers; 'layers-no-coop' = $layers }
                if ($CompareHC35B) {
                    $routes['cpu-full'] = $routes['cpu'] + @('--hc-precision','full')
                    $routes['cpu'] += @('--hc-precision','default')
                }
            }
        }
    }
    $rows = @{}
    $cpuMix = @{}
    $previous = $null
    foreach ($name in $routes.Keys) {
        $file = if ($name -eq 'original-cpu') { $cpu } else { $vk }
        $mode = if ($name -in @('original-auto','gpu-pick','native')) { 'ids' } else { 'scores' }
        $layerMode = ''
        if ($TraceLayers35B) {
            $layerMode = if ($name -eq 'cpu') { 'record' } elseif ($name -eq 'layers-fixed-ids') { 'ids' } elseif ($name -eq 'layers-delta-off') { 'delta-off' } elseif ($name -like '*fixed*') { 'fixed' } else { 'compare' }
        }
        $noCoop = $name.EndsWith('-no-coop')
        $run = Invoke-Engine "35B $name trace=$mode" $file ($base + $routes[$name]) $mode $layerMode $noCoop
        if ($CompareHC35B -and $name -in @('cpu','cpu-full')) { Confirm-HCExecution $name $run.Log }
        if ($TraceLayers35B) {
            if ($run.Log -notmatch 'MOE_TRACE end=ok calls=[1-9]') { throw "Missing layer evidence for $name" }
            if ($TraceStages35B) {
                $cut = Get-Field $run.Log '(MOE_CUTOFF slot=3 [^\r\n]+)'
                if ($cut -eq 'unknown') { throw "Missing layer zero cutoff for $name. Verify the stage build." }
                Add-Observation "$name $cut"
                if ($TraceHC35B) {
                    $mix = [regex]::Matches($run.Log,'MOE_HC stage=mixed slot=(\d+) rel=([0-9.eE+-]+) max=')
                    $slots = @{}
                    $closer = 0
                    $equal = 0
                    foreach ($entry in $mix) {
                        $slot = [int]$entry.Groups[1].Value
                        if ($slot -ge 8 -or $slots.ContainsKey($slot)) { throw "Invalid HC slot for $name" }
                        $value = [double]::Parse($entry.Groups[2].Value,[Globalization.CultureInfo]::InvariantCulture)
                        $slots[$slot] = $value
                        if ($name -eq 'cpu') { $cpuMix[$slot] = $value }
                        elseif ($value -lt $cpuMix[$slot]) { $closer++ }
                        elseif ($value -eq $cpuMix[$slot]) { $equal++ }
                    }
                    if ($slots.Count -ne 8) { throw "Expected eight mixed HC rows for $name. Check the HC build and trace." }
                    $focus = Get-Field $run.Log '(MOE_HC stage=mixed slot=3 [^\r\n]+)'
                    Add-Observation "$name $focus"
                    if ($name -ne 'cpu') {
                        $candidate = if ($name -eq 'cpu-full') { 'CPU full' } else { 'Vulkan' }
                        Add-Observation "$name mixed FP64 relative error over 8 prompt slots: $candidate lower=$closer CPU default lower=$(8-$closer-$equal) tied=$equal"
                    }
                }
                foreach ($entry in [regex]::Matches($run.Log,'MOE_DOT [^\r\n]+|MOE_STAGE name=\w+ slot=3 [^\r\n]+')) {
                    Write-Record "$name $($entry.Value)"
                }
            }
            $coop = $run.Log -match 'coop-matrix on'
            if ($noCoop -and $coop) { throw "Unexpected cooperative matrix path for $name" }
            if ($name -ne 'cpu') {
                $diff = [regex]::Matches($run.Log,'MOE_DIFF [^\r\n]+')
                if (!$diff.Count) { throw "Missing paired layers for $name" }
                $first = Get-Field $run.Log '(MOE_ROUTE [^\r\n]*missing=[1-9]\d*)'
                Add-Observation "$name coop_banner=$coop layer_batches=$($diff.Count) first_changed_set=$first"
                Write-Record "$name first boundary $($diff[0].Value)"
            }
        }
        $seq = [regex]::Matches($run.Log,'GREEDY_TRACE step=(\d+) id=(\d+)[^\r\n]*')
        if (!$seq.Count) { throw "No greedy trace for $name. Check the build and effective settings." }
        for ($j=0; $j -lt $seq.Count; $j++) {
            if ([int]$seq[$j].Groups[1].Value -ne $j) { throw "Non-contiguous trace for $name" }
        }
        $rows[$name] = $seq
        Add-Observation "$name rows=$($seq.Count) stdout_SHA256=$(Get-TextHash $run.Output)"
        $refs = if ($TraceLayers35B) { @('cpu',$previous,'layers','layers-no-coop') } else { @('original-cpu',$previous,'original-auto') }
        foreach ($ref in $refs | Select-Object -Unique) {
            if (!$ref -or $ref -eq $name -or !$rows.ContainsKey($ref)) { continue }
            if ($TraceLayers35B -and ($name -like '*fixed*' -or $ref -like '*fixed*') -and $ref -ne 'cpu') { continue }
            $other = $rows[$ref]
            $n = [math]::Min($seq.Count,$other.Count)
            $j = 0
            while ($j -lt $n -and $seq[$j].Groups[2].Value -eq $other[$j].Groups[2].Value) { $j++ }
            if ($j -lt $n) {
                Add-Observation "$ref vs $name first different step=$j (zero-based)"
                Write-Record "$ref $($other[$j].Value)"
                Write-Record "$name $($seq[$j].Value)"
            } else { Add-Observation "$ref vs $name shared rows=$n lengths=$($other.Count)/$($seq.Count)" }
        }
        $previous = $name
    }
    if ($CompareHC35B) {
        Invoke-HCTiming $routes (@(Get-ModelOptions $path) + @('-n',$limit,'-p',$promptText))
    }
}

function Send-LocalRequest($Client,[string]$Path,[string]$Body='') {
    if ($Body) {
        $data = [Net.Http.StringContent]::new($Body,$utf8,'application/json')
        try { $resp=$Client.PostAsync($Path,$data).GetAwaiter().GetResult() } finally { $data.Dispose() }
    } else { $resp=$Client.GetAsync($Path).GetAwaiter().GetResult() }
    try {
        $text = $resp.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        $status = [int]$resp.StatusCode
        Write-Record "HTTP $Path status=$status $text"
        return [pscustomobject]@{ Status=$status; Text=$text }
    } finally { $resp.Dispose() }
}
function Invoke-LocalService([int]$Queue,[string]$Cache,[string]$File,[string[]]$Route) {
    $label = "4B HTTP queue=$Queue cache=$Cache"
    Write-ProgressLine $label
    $bind = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0)
    try { $bind.Start(); $port=$bind.LocalEndpoint.Port } finally { $bind.Stop() }
    $secret = [Guid]::NewGuid().ToString('N')
    $opts = @('--memory-report') + @(Get-ModelOptions $Model4) + $Route +
        @('--serve','--host','127.0.0.1','--port',"$port",'--server-queue',"$Queue",
          '--max-slots','2','--prefix-cache',$Cache,'-n','24')
    $handler = [Net.Http.HttpClientHandler]::new()
    $handler.UseProxy=$false
    $handler.AllowAutoRedirect=$false
    $client = [Net.Http.HttpClient]::new($handler)
    $client.BaseAddress = [uri]"http://127.0.0.1:$port/"
    $client.Timeout = [TimeSpan]::FromSeconds($TimeoutSeconds)
    $service=$null
    try {
        $service=Start-Engine $File $opts $secret
        $clock=[Diagnostics.Stopwatch]::StartNew()
        $ready=$false
        $next=20
        while (!$service.P.HasExited -and $clock.Elapsed.TotalSeconds -lt $TimeoutSeconds) {
            try { $health=Send-LocalRequest $client 'health' } catch { $health=$null }
            if ($health -and $health.Status -eq 200) {
                $info = $health.Text | ConvertFrom-Json
                if ($info.status -ne 'ok' -or $info.model -ne [IO.Path]::GetFileNameWithoutExtension($Model4)) {
                    throw 'Unexpected loopback server identity.'
                }
                $ready=$true
                break
            }
            if ($clock.Elapsed.TotalSeconds -gt $next) { Write-ProgressLine "Loading HTTP model ($next s)"; $next+=20 }
            Start-Sleep -Milliseconds 350
        }
        if (!$ready -or $service.P.HasExited) { throw 'Local server failed to start. See stderr.' }
        $anon = Send-LocalRequest $client 'v1/models'
        if ($anon.Status -ne 401) { throw "Unexpected anonymous HTTP status $($anon.Status)" }
        $client.DefaultRequestHeaders.Authorization = [Net.Http.Headers.AuthenticationHeaderValue]::new('Bearer',$secret)
        $bad = Send-LocalRequest $client 'v1/chat/completions' '{}'
        Add-Observation "$label health=200 anonymous=$($anon.Status) missing_messages=$($bad.Status) (expected 401 and 400)"
        $answers = @{}
        # A/B/A checks isolation. Only the last pair deliberately shares the current system checkpoint.
        foreach ($turn in $turns) {
            $topic = if ($turn -eq 'B') { 'orange' } else { 'violet' }
            $question = if ($turn -eq 'A-new-question') { 'Name the assigned private color in one word.' } else { 'Which private color did I assign? Answer with only the color.' }
            $msg = @(
                @{ role='system'; content="Your private color for this conversation is $topic. Answer all questions directly and briefly in English. Remember the color throughout this conversation." },
                @{ role='user'; content=$question }
            )
            $body = @{ model=$info.model; messages=$msg; temperature=0; max_tokens=16; seed=42; stream=$false } | ConvertTo-Json -Depth 6 -Compress
            Write-ProgressLine "$label conversation $turn"
            $reply = Send-LocalRequest $client 'v1/chat/completions' $body
            if ($reply.Status -ne 200) { throw "HTTP $($reply.Status) on $turn" }
            $json = $reply.Text | ConvertFrom-Json
            $answer = [string]$json.choices[0].message.content
            $answers[$turn] = $answer
            $match = if ($answer.Trim().TrimEnd('.') -eq $topic) { 'yes' } else { 'review' }
            $hits = $json.usage.prompt_tokens_details.cached_tokens
            $total = $json.usage.prompt_tokens
            Add-Observation "$label $turn requested=$topic answer_matches=$match cached_tokens=$hits prompt_tokens=$total queue_s=$($json.timings.queue_s)"
            if ($turn -eq 'A-new-question') {
                $reuse = if ($null -eq $hits -or $null -eq $total) { 'unknown' }
                    elseif ($Cache -eq 'off' -and $hits -eq 0) { 'disabled' }
                    elseif ($Cache -eq 'on' -and $hits -gt 0 -and $hits -lt $total) { 'observed' }
                    else { 'REVIEW' }
                Add-Observation "$label shared system prefix reuse=$reuse cached=$hits total=$total prefill_s=$($json.timings.prefill_s)"
            }
        }
        $same = $answers.A -ceq $answers['A-again'] -and ![string]::IsNullOrWhiteSpace($answers.A)
        Add-Observation "$label repeated A identical and nonempty=$same"
        if ($Queue -gt 0) {
            Write-ProgressLine "$label sending two overlapping requests"
            $pending = @()
            try {
                foreach ($endpoint in @('v1/chat/completions','v1/messages')) {
                    $payload = @{ model=$info.model; messages=@(@{role='user'; content='Give two examples of a fruit.'}); max_tokens=16; temperature=0; stream=$false } | ConvertTo-Json -Depth 5 -Compress
                    $data = [Net.Http.StringContent]::new($payload,$utf8,'application/json')
                    $pending += [pscustomobject]@{ Data=$data; Path=$endpoint; Task=$client.PostAsync($endpoint,$data) }
                }
                foreach ($job in $pending) {
                    $response = $job.Task.GetAwaiter().GetResult()
                    try {
                        $raw = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
                        Write-Record $raw
                        $wait = Get-Field $raw '"queue_s"\s*:\s*([0-9.eE+-]+)'
                        Add-Observation "$label overlap $($job.Path) status=$([int]$response.StatusCode) queue_s=$wait"
                    } finally { $response.Dispose() }
                }
            } finally { foreach ($job in $pending) { $job.Data.Dispose() } }
            $after = Send-LocalRequest $client 'health'
            Add-Observation "$label health after overlap=$($after.Status)"
        }
        return $answers
    } finally {
        $client.Dispose()
        if ($service) {
            $early = $service.P.HasExited
            $null = Close-Engine $service
            if ($early) { Add-Observation "$label server exited early. Review stderr." }
            else { Write-Record 'Stopped temporary server after requests. No shutdown status inferred.' }
        }
    }
}

Write-Host "Report: $report"
$finished=$false
try {
    [void][IO.Directory]::CreateDirectory($scratch)
    [IO.File]::WriteAllText($ini,'',$utf8)
    Write-ProgressLine "Phase 1 $Machine build=$BuildRevision rounds=$rounds tokens=$tokens CPU-only=$CpuOnly"
    Write-Record "OS=$([Environment]::OSVersion.VersionString) PowerShell=$($PSVersionTable.PSVersion) logical_workers=$([Environment]::ProcessorCount)"
    try {
        Write-Record ((Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores | Out-String).Trim())
        Write-Record ((Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | Out-String).Trim())
        $os = Get-CimInstance Win32_OperatingSystem
        Write-Record "TotalRAM_KiB=$($os.TotalVisibleMemorySize) AvailableRAM_KiB=$($os.FreePhysicalMemory)"
    } catch { Write-Record 'Windows hardware inventory unavailable.' }
    $files=@($cpu)
    if (!$CpuOnly) { $files+=$vk }
    foreach ($file in $files) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing production executable $file" }
        Write-Record "Executable SHA256 $((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash) $file"
    }
    if ($Trace35B -or $TraceLayers35B) {
        Invoke-GreedyComparison
        $finished=$true
        return
    }
    $Model4=(Get-Item -LiteralPath $Model4).FullName
    if (!$ServerOnly) { Invoke-Comparison '4B' $Model4 }
    else { Write-Record "Server only. Model SHA256 $((Get-FileHash -LiteralPath $Model4 -Algorithm SHA256).Hash) $Model4" }
    if (!$SkipServer) {
        Add-Type -AssemblyName System.Net.Http
        $serverExe = $cpu
        $route = @('--gpu','0','--gpu-prefill-only','off')
        if (!$CpuOnly -and $Machine -eq 'PC') { $serverExe=$vk; $route=@('--auto','--auto-explain') }
        $cold=Invoke-LocalService 0 'off' $serverExe $route
        $cached=Invoke-LocalService 2 'on' $serverExe $route
        foreach ($turn in $turns) {
            $same = $cold[$turn] -ceq $cached[$turn] -and ![string]::IsNullOrWhiteSpace($cold[$turn])
            Add-Observation "HTTP $turn fresh vs cache-enabled identical and nonempty=$same"
        }
    } else { Add-Observation 'HTTP checks skipped by request.' }
    if (!$ServerOnly -and ($Include35B -or ($Machine -eq 'PC' -and !$Quick))) {
        if (!$Model35 -or !(Test-Path -LiteralPath $Model35 -PathType Leaf)) {
            Add-Observation '35B skipped: no configured local file.'
        } else {
            $free=$null
            try { $free=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory } catch {}
            if (!$free -or $free -lt 12*1024*1024) { Add-Observation '35B skipped: less than 12 GiB available or unknown RAM.' }
            else { Invoke-Comparison '35B' $Model35 }
        }
    }
    $finished=$true
} catch {
    Add-Observation ("STOPPED: " + $_.Exception.Message + ' at script line ' + $_.InvocationInfo.ScriptLineNumber)
    throw
} finally {
    if ($TraceLayers35B -and (Test-Path -LiteralPath $reference -PathType Leaf)) { Remove-Item -LiteralPath $reference -ErrorAction SilentlyContinue }
    if (Test-Path -LiteralPath $ini -PathType Leaf) { Remove-Item -LiteralPath $ini -ErrorAction SilentlyContinue }
    try { [IO.Directory]::Delete($scratch,$false) } catch { Write-Record "Private working directory retained: $scratch" }
    Write-Record '===== SUMMARY ====='
    foreach ($item in $notes) { Write-Record $item }
    Write-Record 'Hashes compare decoded stdout only. Auto may select CPU. No physical bus, device-loss, disk-fault or cross-family parity claims.'
    Write-ProgressLine "Finished=$finished. Review before sharing: $report"
}
