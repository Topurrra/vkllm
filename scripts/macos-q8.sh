#!/bin/bash
# Owner-run comparison. Each launch starts a fresh process. OS cache is untouched.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
model=${1:-}
if [[ -z $model ]]; then
    model=$(osascript -e 'POSIX path of (choose file with prompt "Choose the same Qwen 0.8B Q8 .vklm")')
fi
[[ -f $model && -r $model ]] || { echo "Choose a readable model file." >&2; exit 1; }
model=$(cd "$(dirname "$model")" && printf '%s/%s' "$PWD" "$(basename "$model")")
cd "$root/build/macos"
for exe in vkllm vkllm-metal; do
    [[ -x ./$exe ]] || { echo "Missing build/macos/$exe" >&2; exit 1; }
done

report=$(mktemp -d "$PWD/q8-v18.XXXXXXXX")
echo "Saving logs in $report"
omlx_root=${OMLX_ROOT:-"$PWD/omlx-local"}
omlx_model=${OMLX_MODEL:-Qwen3.5-0.8B-MLX-8bit}
affine=${VKLLM_AFFINE_MODEL:-"$PWD/qwen3.5-0.8b-mlx-affine64.vklm"}
matched=0
if [[ -r $affine && -x $omlx_root/.venv/bin/omlx && -d $omlx_root/models/$omlx_model ]]; then
    if [[ $model -ef $affine ]]; then echo "Select the original symmetric Q8 file. The affine file is added automatically." >&2; exit 1; fi
    matched=1
fi
conditions() {
    printf 'CONDITIONS mode=%s utc=%s load=%s\n' "$1" "$(date -u +%FT%TZ)" "$(sysctl -n vm.loadavg 2>/dev/null || echo unknown)"
    pmset -g therm 2>/dev/null || echo "Thermal readings unavailable"
    pmset -g batt 2>/dev/null | head -n 2 || true
}
competitor() {
    conditions "omlx-$1"
    if ((matched)); then
        "$omlx_root/.venv/bin/python" "$root/scripts/omlx-compare.py" --root "$omlx_root" \
            --model "$omlx_model" --output "$report/omlx-$1.json" ||
            echo "OMLX_INCOMPLETE phase=$1 inspect server log. Exclude incomplete comparisons."
    else
        echo "OMLX_SKIPPED No local matched pair. Running original Q8 comparison."
    fi
}
args=(--memory-report --config /dev/null -m "$model" --temp 0 --mtp off --fast-scores off -c 2048 -n 48 -p "Explain why the sky looks blue.")
unset VKLLM_GREEDY_TRACE VKLLM_GREEDY_PREFIX VKLLM_RESIDUAL_TRACE VKLLM_ATTENTION_TRACE VKLLM_SHARED_ATTENTION_EXP VKLLM_PROMPT_TIMING
record_mode() {
    local name=$1 exe=vkllm-metal flag=--metal compare= shared= timing=0 trace=
    local run_args=("${args[@]}")
    if [[ $name == affine* && $affine_failed == 1 ]]; then return 0; fi
    case "$name" in
        cpu) exe=vkllm; flag=--gpu ;;
        cpu-v17) exe=vkllm-v17; flag=--gpu ;;
        metal-v17) exe=vkllm-metal-v17 ;;
        cpu-native) exe=vkllm; flag=--gpu; shared=0 ;;
        cpu-shared) exe=vkllm; flag=--gpu; shared=1 ;;
        head) flag=--metal-head ;;
        q8) flag=--metal-q8 ;;
        metal) ;;
        timeline|timeline13) compare=$name; timing=1 ;;
        affine) run_args[4]="$affine" ;;
        affine-metal) run_args[4]="$affine"; trace=ids ;;
        affine-cpu) run_args[4]="$affine"; exe=vkllm; flag=--gpu; trace=ids ;;
        affine-audit) run_args[4]="$affine"; compare=audit-head ;;
        no-input18|no-gate18|no-head18|no-share|audit-head|head-time|profile-batch) compare=$name ;;
        long-*|prior-*|ordered-*|input-*|gate-*|head18-*|affine-*)
            if [[ $name == affine-* ]]; then run_args[4]="$affine"; fi
            if [[ $name == input-* ]]; then compare=no-input18; fi
            if [[ $name == gate-* ]]; then compare=no-gate18; fi
            if [[ $name == head18-* ]]; then compare=no-head18; fi
            if [[ $name == ordered-* ]]; then compare=no-share; fi
            if [[ $name == prior-* ]]; then exe=vkllm-metal-v17; fi
            if [[ $round == ids ]]; then trace=ids; fi
            run_args[$((${#run_args[@]}-1))]="$context_prompt" ;;
        *) echo "Unknown mode: $name" >&2; return 1 ;;
    esac
    if [[ ! -x ./$exe ]]; then echo "Missing archive $exe, skipping $name"; return 0; fi
    conditions "$name-$round"
    local options=("$flag")
    if [[ $flag == --gpu ]]; then options+=(0); fi
    printf '\n=== %s / %s / %s / VKLLM_METAL_COMPARE=%s ===\n' "$name" "$exe" "${options[*]}" "$compare"
    VKLLM_GREEDY_TRACE="$trace" VKLLM_PROMPT_TIMING="$timing" VKLLM_SHARED_ATTENTION_EXP="$shared" VKLLM_METAL_COMPARE="$compare" "./$exe" "${run_args[@]}" "${options[@]}" 2>&1 | tee "$report/$name-$round.log" || {
        if [[ $name == affine* ]]; then
            echo "AFFINE_INCOMPLETE mode=$name round=$round. Keep the failed log."
            affine_failed=1
            return 0
        fi
        exit 1
    }
}

# Capture natural CPU choices once. Replay them only in untimed diagnostic
# processes. Never compare the forced text itself as evidence of agreement.
trace_prefix() {
    local mode=$1 ref=$2 exe=vkllm-metal compare=$1 shared=
    local options=(--metal)
    case "$mode" in
        cpu-native) exe=vkllm; options=(--gpu 0); compare=; shared=0 ;;
        cpu-shared) exe=vkllm; options=(--gpu 0); compare=; shared=1 ;;
        cpu) exe=vkllm; options=(--gpu 0); compare= ;;
        metal) compare= ;;
        head) options=(--metal-head); compare= ;;
    esac
    echo "=== Fixed-prefix diagnostic $mode. Compare GREEDY_TRACE IDs, ignore emitted text and speed. ==="
    VKLLM_SHARED_ATTENTION_EXP="$shared" VKLLM_GREEDY_TRACE=scores VKLLM_GREEDY_PREFIX="$ref" VKLLM_RESIDUAL_TRACE=1 VKLLM_ATTENTION_TRACE=1 \
        VKLLM_METAL_COMPARE="$compare" "./$exe" "${args[@]}" "${options[@]}" 2>&1 | tee "$report/trace-$mode.log" || exit 1
}
{
    date -u
    sw_vers
    uname -m
    sysctl -n machdep.cpu.brand_string || true
    git rev-parse HEAD || true
    git -C "$root" status --short -- src Makefile || true
    shasum -a 256 vkllm vkllm-metal
    for exe in vkllm-v17 vkllm-metal-v17; do if [[ -x ./$exe ]]; then shasum -a 256 "$exe"; fi; done
    for log in vkllm-metal-v18.build.log vkllm-v17.build.log vkllm-metal-v17.build.log; do
        if [[ -f $log ]]; then head -n 2 "$log"; fi
    done
    stat -f 'Model bytes=%z modified=%m' "$model"
    printf 'Model file %s\n' "$(basename "$model")"
    echo "20-token sky prompt expected, context 2048, budget 48, temp 0, MTP and fast scores off, concurrency 1"
    echo "metal=V18, prior=archived V17, affine=V18 MLX weights. Timings use fresh processes, OS cache uncontrolled."
    affine_failed=0
    modes=(cpu metal-v17 metal no-input18 no-gate18 no-head18 no-share cpu-native cpu-v17)
    if ((matched)); then
        modes+=(affine)
        shasum -a 256 "$affine" "$omlx_root/models/$omlx_model/model.safetensors"
    fi
    competitor before
    # Warm OS file caches and compile runtime shaders outside the medians.
    round=warmup
    for mode in cpu cpu-v17 metal-v17 metal; do record_mode "$mode"; done
    if ((matched)); then record_mode affine; fi
    for round in 1 2 3 4 5; do
        for ((i=0; i<${#modes[@]}; ++i)); do
            index=$(( (i + (round-1)) % ${#modes[@]} ))
            record_mode "${modes[index]}"
        done
    done
    summarize_modes() {
      local mode
      for mode in "$@"; do
        if [[ ! -f $report/$mode-1.log ]]; then echo "MEDIAN mode=$mode missing"; continue; fi
        awk -v mode="$mode" '
          function median(a,n, i,j,tmp) {
            for (i=2;i<=n;i++) for (j=i;j>1 && a[j]<a[j-1];j--) {
              tmp=a[j]; a[j]=a[j-1]; a[j-1]=tmp
            }
            return a[(n+1)/2]
          }
          /\[prompt: .* tok\/s .* answer: / {
            sub(/^.*\[prompt: /,"")
            expected=mode ~ /-1024$/ ? 1059 : mode ~ /-320$/ ? 355 : 20
            if ($1+0!=expected || $7+0!=48) invalid++
            pre[++n]=$3+0; dec[n]=$9+0
          }
          /\[seconds: fresh prefill/ {
            sub(/^.*\[seconds: /,"")
            first[++m]=$11*1000; total[m]=$17*1000
          }
          END {
            if (n!=5 || m!=5 || invalid) print "MEDIAN mode=" mode " incomplete"
            else printf "MEDIAN mode=%s prompt=%.1f decode=%.1f first_ms=%.0f total_ms=%.0f\n",mode,median(pre,n),median(dec,n),median(first,n),median(total,n)
            if (n==5 && m==5 && !invalid) {
              printf "RANGE mode=%s prompt=%.1f..%.1f decode=%.1f..%.1f\n",mode,pre[1],pre[5],dec[1],dec[5]
              if (pre[5]>1.2*pre[1] || dec[5]>1.2*dec[1]) print "VARIABLE mode=" mode " spread exceeds 20 percent"
            }
          }' "$report/$mode"-[12345].log
      done
    }
    summarize_modes "${modes[@]}"
    round=diagnostic
    for mode in head q8 head-time timeline13 timeline profile-batch audit-head; do record_mode "$mode"; done
    for mode in timeline13 timeline; do
        awk -v mode="$mode" '
          /PROMPT_TIMING layer=/ {
            sub(/^.*PROMPT_TIMING /,"")
            split($4,x,"="); split($5,y,"="); split($6,z,"="); split($7,t,"=")
            if ($3=="mixer=joined") joined+=x[2]; else mix+=x[2]
            mlp+=y[2]; other+=z[2]; total+=t[2]; layers++
          }
          END {printf "PROMPT_SUMMARY mode=%s layers=%d joined_ms=%.3f mixer_ms=%.3f mlp_ms=%.3f other_ms=%.3f total_ms=%.3f\n",mode,layers,joined,mix,mlp,other,total}' "$report/$mode-diagnostic.log"
    done
    for mode in profile-batch; do
        awk -v mode="$mode" '
          /METAL_KERNEL layer=/ {
            sub(/^.*METAL_KERNEL /,"")
            split($2,k,"="); split($3,t,"="); split($4,b,"=")
            if (b[2]+0>0 && t[2]+0>0) {
              bytes[k[2]]+=b[2]; ms[k[2]]+=t[2]; n[k[2]]++
            }
          }
          END {for (op in bytes)
            printf "METAL_BW mode=%s op=%s samples=%d bytes=%.0f gpu_ms=%.6f effective_GB_s=%.3f\n",
              mode,op,n[op],bytes[op],ms[op],bytes[op]/(ms[op]*1000000)
          }' "$report/$mode-diagnostic.log"
    done
    if ((matched)); then
        record_mode affine-audit
        record_mode affine-cpu
        record_mode affine-metal
    fi
    # Measure same-weight requests and single-change controls separately.
    for words in 320 1024; do
        context_prompt=$(awk -v n="$words" 'BEGIN {
            printf "Read the following list of colors."
            for(i=0;i<n;i++) printf " blue"
            printf "\nExplain in detail why the sky looks blue, discussing scattering and wavelength."
        }')
        echo "=== Extended attention: $words repeated words, same 48-token budget ==="
        variants=("prior-$words" "long-$words" "input-$words" "gate-$words" "head18-$words")
        if ((matched)); then variants+=("affine-$words"); fi
        for ((round=1;round<=5;round++)); do
            for ((i=0;i<${#variants[@]};i++)); do
                index=$(( (i + (round-1)) % ${#variants[@]} ))
                record_mode "${variants[index]}"
            done
        done
        summarize_modes "${variants[@]}"
        round=ids
        record_mode "long-$words"
        for control in prior ordered input gate head18; do
            record_mode "$control-$words"
            if [[ ! -s "$report/$control-$words-ids.log" ]]; then
                echo "LONG_IDS words=$words control=$control missing"
                continue
            fi
        awk -v words="$words" -v control="$control" '
          /GREEDY_TRACE step=/ {
            sub(/^.*GREEDY_TRACE /,"")
            if (NR==FNR) { ref[$1]=$2; n++; next }
            if (!($1 in ref) || $2!=ref[$1]) { if (!diff) first=$1; diff++ }
            m++
          }
          END {printf "LONG_IDS words=%d control=%s reference=%d observed=%d differences=%d first=%s\n",
            words,control,n,m,diff,(n!=48 || m!=48)?"incomplete":(diff?first:"none")}' \
            "$report/$control-$words-ids.log" "$report/long-$words-ids.log"
        done
    done
    competitor after
    trace_prefix cpu ""
    reference=$(sed -nE 's/.*GREEDY_TRACE step=[0-9]+ id=([0-9]+) .*/\1/p' "$report/trace-cpu.log" | paste -sd, -)
    if [[ $(awk -F, '{print NF}' <<< "$reference") == 48 ]]; then
        for mode in v16 v17 metal no-input18 no-gate18 no-head18 no-share cpu-native cpu-shared attention; do
            trace_prefix "$mode" "$reference"
            awk -v mode="$mode" '
              /EXP_ROUND differing=/ {
                sub(/^.*EXP_ROUND /,"")
                split($1,d,"="); split($2,c,"="); split($3,g,"="); split($4,e,"=")
                diff+=d[2]; cpu+=c[2]; gpu+=g[2]
                if (e[2]+0>shared+0) shared=e[2]
              }
              /ATTENTION_TRACE layer=/ {
                sub(/^.*ATTENTION_TRACE /,"")
                rows++
                for (i=6;i<=12;i++) {
                  split($i,v,"=")
                  if (v[2]+0>maxerr[i]+0) maxerr[i]=v[2]
                  label[i]=v[1]
                  if (v[2]+0>0 && !first) first=$1 " " $2 " stage=" v[1]
                }
              }
              END {
                if (!rows) exit
                printf "EXP_SUMMARY mode=%s differing=%d cpu_nearest=%d gpu_nearest=%d shared_error=%.9g\n",mode,diff,cpu,gpu,shared
                printf "ATTENTION_SUMMARY mode=%s scans=%d first=%s",mode,rows,first?first:"none"
                for (i=6;i<=12;i++) printf " %s=%.9g",label[i],maxerr[i]
                print ""
              }' "$report/trace-$mode.log"
            baseline=cpu
            if [[ $mode == attention ]]; then baseline="cpu cpu-shared"; fi
            if [[ $mode == metal || $mode == v17 || $mode == no-* ]]; then baseline="cpu v16"; fi
            for base in $baseline; do
                awk -v mode="$mode" -v base="$base" '
                  /PROMPT_STAGE name=/ {
                    sub(/^.*PROMPT_STAGE /,"")
                    if (NR==FNR) { stage[$1]=$2; next }
                    if ($1 in stage) {
                      stages++
                      if (stage[$1]!=$2 && !earliest) earliest=$1
                    }
                  }
                  /RESIDUAL_TRACE pos=/ {
                    sub(/^.*RESIDUAL_TRACE /,"")
                    key=$1 " " $2
                    if (NR==FNR) { cpu[key]=$3; next }
                    if (key in cpu) {
                      compared++
                      if (cpu[key]!=$3) { differences++; if (!first) first=key }
                    }
                  }
                  END {
                    printf "STAGE_SUMMARY mode=%s reference=%s compared=%d first=%s\n",mode,base,stages,
                      !stages?"unavailable":(earliest?earliest:"none")
                    printf "RESIDUAL_SUMMARY mode=%s reference=%s compared=%d differences=%d first=%s\n",mode,base,compared,differences,
                    !compared?"unavailable":(first?first:"none")}' "$report/trace-$base.log" "$report/trace-$mode.log"
            done
            awk -v mode="$mode" '
              /GREEDY_TRACE step=/ {
                sub(/^.*GREEDY_TRACE /,"")
                split($1,s,"="); split($2,p,"="); split($3,r,"=")
                if (r[1]!="reference" || s[2]!=n+0) invalid=1
                if (p[2]!=r[2]) { if (!mismatch) first=$0; mismatch++ }
                n++
              }
              END {printf "PREFIX_SUMMARY mode=%s rows=%d mismatches=%d first=%s\n",mode,n,mismatch,
                (invalid || n!=48)?"incomplete":(mismatch?first:"none")}' "$report/trace-$mode.log"
        done
    else
        echo "CPU reference did not contain 48 score rows. Fixed-prefix comparison skipped."
    fi
    echo "=== V18 execution counters from timed Metal runs ==="
    for file in "$report"/metal-[12345].log; do
        awk '/METAL_V18 boundary=close/ { print; current=1 }
             /METAL_V17 boundary=close/ { print }
             /METAL_V16 boundary=close/ { print }
             /METAL_V14 boundary=close/ { print; seen=1 }
             /METAL_TRAFFIC boundary=close/ {
                print
                split($3,n,"="); split($4,w,"="); split($5,r,"="); split($6,k,"=")
                if (n[2]+0>0) printf "LOGICAL_MB_PER_STEP projections=%.3f state=%.3f kv=%.3f\n",w[2]/n[2]/1e6,r[2]/n[2]/1e6,k[2]/n[2]/1e6
             }
             /METAL_ROUTE boundary=close/ { print }
             END { if (!seen || !current) print "Missing V18 or V14 counters in " FILENAME }' "$file"
    done
    if ((matched && affine_failed)); then echo "INCOMPLETE affine64. Preserve failure evidence."; fi
    shasum -a 256 < "$model" | awk '{print "Model SHA-256", $1}'
} 2>&1 | tee "$report/report.log"
echo "Saved $report/report.log"
