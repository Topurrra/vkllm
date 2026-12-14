#!/usr/bin/env bash
# Full test suite (Linux, or WSL on Windows). Needs: gcc, python3.
# Creates a Python venv with torch + transformers (the official reference code).
#
# Optional extras:
#   ARM=1          also cross-build for ARM64 and run the tests with qemu-aarch64
#                  (needs gcc-aarch64-linux-gnu and qemu-user)
#   VISION_HF=DIR  also test the image encoder against Hugging Face, using a downloaded
#                  Qwen3.5 model folder (e.g. Qwen3.5-0.8B; it is converted first)
# A GPU test runs automatically when a Vulkan device is found (any driver, even a software one).
set -euo pipefail
cd "$(dirname "$0")/.."
W=${WORK:-/tmp/vkllm-test}
mkdir -p "$W"
if [ ! -x "$W/venv/bin/python" ]; then
  python3 -m venv "$W/venv"
  "$W/venv/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
  "$W/venv/bin/pip" install -q "transformers>=5.27" tokenizers numpy pillow huggingface_hub jinja2
fi
PY="$W/venv/bin/python"
"$PY" -c "import jinja2" 2>/dev/null || "$W/venv/bin/pip" install -q jinja2   # venvs made before the tools tests
printf 'gpu_layers = 0\n' > "$W/empty.ini"   # ignore any vkllm.ini with personal settings; the CPU unless a test passes --gpu
make -s
EXE=./vkllm
RUN() { "$EXE" --config "$W/empty.ini" "$@"; }

compare() {  # reference.json output.bin key label
  "$PY" - "$@" <<'PY'
import json, sys, numpy as np
ref = np.array(json.load(open(sys.argv[1]))[sys.argv[3]], np.float32)
out = np.fromfile(sys.argv[2], np.float32)[: ref.size].reshape(ref.shape)
err = np.abs(out - ref).max() / ref.std()
same = (out.argmax(1) == ref.argmax(1)).sum()
print("   %-28s %-10s error %.1e x std, same top token %d/%d" % (sys.argv[4], sys.argv[3], err, same, len(ref)))
sys.exit(0 if err < 3e-3 and same == len(ref) else 1)
PY
}

echo "== 1. CPU kernels (fast code vs plain C)"
if [ "$(uname -m)" = aarch64 ]; then KF="-march=armv8.2-a+dotprod"; else KF="-mavx2 -mfma -mf16c"; fi
gcc -O2 $KF -Isrc tests/test_kernels.c src/kernels.c src/kernels_x86.c src/kernels_arm.c src/platform.c -lm -lpthread \
  -o "$W/test_kernels" && "$W/test_kernels"
# x86: the row kernel also comes in VNNI versions; check the plain AVX2 one too (and AVX512-VNNI if there)
if [ "$(uname -m)" = x86_64 ]; then VKLLM_ISA=avx2 "$W/test_kernels" && VKLLM_ISA=avx512vnni "$W/test_kernels"; fi

[ -f "$W/tokenizer.json" ] || "$PY" -c "from huggingface_hub import hf_hub_download as d; import shutil; shutil.copy(d('Qwen/Qwen4-35B-A3B','tokenizer-compat/tokenizer.json'), '$W/tokenizer.json')"
VARIANTS="qwen4 qwen35 qwen35moe"
for v in $VARIANTS; do
  if [ ! -f "$W/$v.vklm" ]; then
    "$PY" tests/make_tiny_model.py $v "$W/tiny_$v" >/dev/null 2>&1
    "$PY" tools/convert.py --hf-dir "$W/tiny_$v" --tokenizer "$W/tokenizer.json" --experts f32 --engram f32 --dense f32 \
      "$W/$v.vklm" >/dev/null
  fi
  "$PY" -c "import json; print(' '.join(map(str, json.load(open('$W/tiny_$v/reference.json'))['ids'])))" > "$W/ids_$v.txt"
  "$PY" -c "print(' '.join(open('$W/ids_$v.txt').read().split()[:12]))" > "$W/prompt_$v.txt"
done

echo "== 1b. Q3 / Q2A expert formats (Python encoder, C dequantizer, AVX2 / AVX-VNNI kernels, C reference)"
"$PY" tests/test_asym.py

echo "== 2. tiny random models: C engine vs the official transformers code"
for v in $VARIANTS; do
  for b in 1 7 64; do
    RUN -m "$W/$v.vklm" -b $b -t 2 --logits-test "$W/ids_$v.txt" "$W/out.bin" --mtp-test "$W/mtp.bin"
    compare "$W/tiny_$v/reference.json" "$W/out.bin" logits "$v, batch $b"
    compare "$W/tiny_$v/reference.json" "$W/mtp.bin" mtp_logits "$v, batch $b"
  done
done

echo "== 3. fast writing (MTP): the answer must not change"
for v in $VARIANTS; do
  RUN -m "$W/$v.vklm" -t 2 --prompt-ids "$W/prompt_$v.txt" -n 50 --temp 0 --no-mtp --quiet 2>/dev/null > "$W/gen_off.txt"
  for k in 1 3; do
    RUN -m "$W/$v.vklm" -t 2 --prompt-ids "$W/prompt_$v.txt" -n 50 --temp 0 --draft-tokens $k --quiet 2>/dev/null > "$W/gen_on.txt"
    cmp -s "$W/gen_off.txt" "$W/gen_on.txt" && echo "   $v, $k draft tokens: same answer" || { echo "   $v: DIFFERENT"; exit 1; }
  done
done

# models saved without their draft layer (e.g. by Heretic, through transformers): convert.py --mtp-from
# takes it from the original; the result must be identical to converting the original
mkdir -p "$W/nomtp_qwen35" && cp "$W/tiny_qwen35/config.json" "$W/tiny_qwen35/model.safetensors" "$W/nomtp_qwen35/"
"$PY" tools/convert.py --hf-dir "$W/nomtp_qwen35" --tokenizer "$W/tokenizer.json" --experts f32 --engram f32 --dense f32 \
  --mtp-from "$W/tiny_qwen35" "$W/qwen35_mtpfrom.vklm" >/dev/null
RUN -m "$W/qwen35.vklm" -t 2 --logits-test "$W/ids_qwen35.txt" "$W/out.bin" --mtp-test "$W/mtp.bin"
RUN -m "$W/qwen35_mtpfrom.vklm" -t 2 --logits-test "$W/ids_qwen35.txt" "$W/out2.bin" --mtp-test "$W/mtp2.bin"
cmp -s "$W/out.bin" "$W/out2.bin" && cmp -s "$W/mtp.bin" "$W/mtp2.bin" \
  && echo "   convert.py --mtp-from: draft layer taken from the original folder, identical results" \
  || { echo "   convert.py --mtp-from: DIFFERENT"; exit 1; }

echo "== 3b. two-step word scoring: a 2-bit pass picks candidates, only those are scored exactly"
for v in qwen35 qwen4; do
  [ -f "$W/${v}_q4.vklm" ] || "$PY" tools/convert.py --hf-dir "$W/tiny_$v" --tokenizer "$W/tokenizer.json" --experts q4 \
      --engram q4 --dense q4 "$W/${v}_q4.vklm" >/dev/null
  RUN -m "$W/${v}_q4.vklm" -t 2 --logits-test "$W/ids_$v.txt" "$W/full.bin"
  RUN -m "$W/${v}_q4.vklm" -t 2 --fast-scores-always --logits-test "$W/ids_$v.txt" "$W/fast.bin"
  "$PY" - "$W/full.bin" "$W/fast.bin" "$v" <<'PY'
import sys, numpy as np
f = np.fromfile(sys.argv[1], np.float32).reshape(-1, 512); g = np.fromfile(sys.argv[2], np.float32).reshape(-1, 512)
fin = np.isfinite(g)
same = (f.argmax(1) == g.argmax(1)).mean(); diff = np.abs(f[fin] - g[fin]).max()
print("   %-9s same top token %.3f, %d of 512 scored, candidates exact to %.1e" % (sys.argv[3], same, fin.sum(1).max(), diff))
sys.exit(0 if same == 1 and diff < 1e-4 * np.abs(f).max() else 1)
PY
  # (4-bit random tiny models are so sensitive that batch size alone can change their answer,
  #  so only the scoring is switched here; everything else stays the same)
  #  (--draft-words: the guesses come from the 100 lowest-numbered words + rarer ones already seen)
  for mtp in "--no-mtp" "--draft-tokens 3" "--draft-tokens 3 --draft-words 100 --draft-words-strict"; do
    RUN -m "$W/${v}_q4.vklm" -t 2 --prompt-ids "$W/prompt_$v.txt" -n 50 --temp 0 $mtp --fast-scores off --quiet 2>/dev/null > "$W/gen_off.txt"
    RUN -m "$W/${v}_q4.vklm" -t 2 --prompt-ids "$W/prompt_$v.txt" -n 50 --temp 0 $mtp --fast-scores-always --quiet 2>/dev/null > "$W/gen_on.txt"
    cmp -s "$W/gen_off.txt" "$W/gen_on.txt" && echo "   $v ($mtp): same answer" || { echo "   $v ($mtp): DIFFERENT"; exit 1; }
  done
done

echo "== 3c. input skipping (skip_inputs): column copies, the near-zero inputs of each token left out"
"$PY" tools/requant.py "$W/qwen35.vklm" "$W/qwen35_cols.vklm" --columns >/dev/null              # f32 copies
"$PY" tools/requant.py "$W/qwen35.vklm" "$W/qwen35_cols8.vklm" --dense q8 --columns >/dev/null   # 8-bit copies
"$PY" tools/requant.py "$W/qwen35.vklm" "$W/qwen35_cols4.vklm" --dense q4 --columns >/dev/null   # 4-bit copies
for lv in 0.2 0.5; do
  "$PY" tests/test_skip.py "$EXE" "$W/qwen35_cols.vklm" "$W/tiny_qwen35" "$W/ids_qwen35.txt" $lv "$W"
done
close() {  # a.bin b.bin label max-mean-error [min-same]: same top token, mean difference (x std)
  "$PY" - "$@" <<'PY'
import sys, numpy as np
f = np.fromfile(sys.argv[1], np.float32).reshape(-1, 512); g = np.fromfile(sys.argv[2], np.float32).reshape(-1, 512)
same = (f.argmax(1) == g.argmax(1)).mean(); err = np.abs(f - g).mean() / f.std()
print("   %-44s same top token %.3f, mean difference %.1e x std" % (sys.argv[3], same, err))
sys.exit(0 if same >= float(sys.argv[5] if len(sys.argv) > 5 else 0.95) and err < float(sys.argv[4]) else 1)
PY
}
# nothing skipped: the copies give the normal result, up to their own rounding (-b 1: a few
# words at a time, as when writing; long prompts always use the normal path)
RUN -m "$W/qwen35_cols8.vklm" -t 2 -b 1 --logits-test "$W/ids_qwen35.txt" "$W/full.bin"
# (4-bit rounding alone moves this tiny random model a lot: the normal 4-bit file is off by ~0.5 x std)
RUN -m "$W/qwen35_cols8.vklm" -t 2 -b 1 --skip-inputs 0.001 --skip-all --logits-test "$W/ids_qwen35.txt" "$W/cols.bin"
close "$W/full.bin" "$W/cols.bin" "8-bit column copies, nothing skipped" 0.1
RUN -m "$W/qwen35_cols4.vklm" -t 2 -b 1 --skip-inputs 0.001 --skip-all --logits-test "$W/ids_qwen35.txt" "$W/cols.bin"
close "$W/full.bin" "$W/cols.bin" "4-bit column copies, nothing skipped" 0.6 0.8
# checking guesses (several words at once) skips per word exactly as one word at a time
# (8-bit copies: their sums don't depend on which other words are checked with it)
for mtp in "--no-mtp" "--draft-tokens 3"; do
  RUN -m "$W/qwen35_cols8.vklm" -t 2 --prompt-ids "$W/prompt_qwen35.txt" -n 50 --temp 0 $mtp --skip-inputs 0.5 --quiet \
    2>/dev/null > "$W/gen_${mtp:2:2}.txt"
done
cmp -s "$W/gen_no.txt" "$W/gen_dr.txt" && echo "   skipping with and without guesses: same answer" || { echo "   skipping + MTP: DIFFERENT"; exit 1; }

echo "== 4. GPU (Vulkan)"
if RUN --list-gpus 2>&1 | grep -q "gpu_device = "; then
  RUN --list-gpus 2>&1 | sed 's/^/   /'
  for v in $VARIANTS; do
    for g in "-1 7" "2 64"; do set -- $g
      RUN -m "$W/$v.vklm" --gpu $1 --gpu-device 0 -b $2 -t 2 --logits-test "$W/ids_$v.txt" "$W/out.bin" --mtp-test "$W/mtp.bin" 2>/dev/null
      compare "$W/tiny_$v/reference.json" "$W/out.bin" logits "$v, gpu layers $1, batch $2"
    done
    RUN -m "$W/$v.vklm" --gpu -1 --gpu-device 0 -t 2 --prompt-ids "$W/prompt_$v.txt" -n 50 --temp 0 --draft-tokens 3 --quiet 2>/dev/null > "$W/gen_on.txt"
    RUN -m "$W/$v.vklm" -t 2 --prompt-ids "$W/prompt_$v.txt" -n 50 --temp 0 --no-mtp --quiet 2>/dev/null > "$W/gen_off.txt"
    cmp -s "$W/gen_off.txt" "$W/gen_on.txt" && echo "   $v: GPU + MTP gives the same answer as the CPU" || { echo "   $v: DIFFERENT"; exit 1; }
    # the output head, the choice of the next word (gpu_head, gpu_sample) and replayed steps (gpu_replay) on the GPU:
    # the same sampled answer as with the head on the CPU and every step recorded anew
    for o in "--temp 1 --top-k 20" "--temp 0.7 --top-k 64 --top-p 0.8" "--temp 1 --top-k 5 --presence-penalty 0"; do
      for mt in "--no-mtp" "--draft-tokens 3"; do
        RUN -m "$W/$v.vklm" --gpu -1 --gpu-device 0 -t 2 --prompt-ids "$W/prompt_$v.txt" -n 50 $o $mt --seed 7 --gpu-head 0 --gpu-replay 0 --quiet 2>/dev/null > "$W/gen_off.txt"
        for on in "--gpu-sample 0" ""; do
          RUN -m "$W/$v.vklm" --gpu -1 --gpu-device 0 -t 2 --prompt-ids "$W/prompt_$v.txt" -n 50 $o $mt --seed 7 $on --quiet 2>/dev/null > "$W/gen_on.txt"
          cmp -s "$W/gen_off.txt" "$W/gen_on.txt" || { echo "   $v ($o $mt $on): the GPU output head gives a DIFFERENT answer"; exit 1; }
        done
      done
    done
    echo "   $v: output head, word picking, draw and replayed steps on the GPU: same sampled answers as the CPU head (6 settings)"
    # past 512 positions the attention split changes, and with it the recorded step
    RUN -m "$W/$v.vklm" --gpu -1 --gpu-device 0 -t 2 --prompt-ids "$W/prompt_$v.txt" -n 600 --temp 1 --top-k 20 --seed 3 --gpu-replay 0 --quiet 2>/dev/null > "$W/gen_off.txt"
    RUN -m "$W/$v.vklm" --gpu -1 --gpu-device 0 -t 2 --prompt-ids "$W/prompt_$v.txt" -n 600 --temp 1 --top-k 20 --seed 3 --quiet 2>/dev/null > "$W/gen_on.txt"
    cmp -s "$W/gen_off.txt" "$W/gen_on.txt" && echo "   $v: replayed steps over 600 words: same answer" || { echo "   $v: replayed steps give a DIFFERENT answer past 512 positions"; exit 1; }
  done
else
  echo "   no Vulkan device found - skipped (on Linux, 'apt install mesa-vulkan-drivers' gives a software one)"
fi

echo "== 4b. control vectors (remove or add a direction per layer) vs hooks in the official code"
# Qwen4 uses a smaller scale: the tiny random Qwen4 has many expert choices within rounding of a tie, and a big
# change of the hidden states pushes some of them onto one (then single rows differ, in the official code too).
moved() {  # reference.json with vector, plain reference.json: the vector must really change the answer
  "$PY" -c "import json,sys,numpy as np; a=np.array(json.load(open('$1'))['logits']); b=np.array(json.load(open('$2'))['logits']); \
d=np.abs(a-b).max()/a.std(); print('   (the vector moves the logits %.2f x std)' % d); sys.exit(0 if d > 0.1 else 1)"
}
cvec_check() {  # model variant
  local sc=0.5; [ $1 = qwen4 ] && sc=0.15
  for mode in project add; do
    "$PY" tests/test_cvec.py "$W/tiny_$1" "$W/ids_$1.txt" "$W/cv.gguf" "$W/cv.json" $mode $sc 2>/dev/null
    moved "$W/cv.json" "$W/tiny_$1/reference.json"
    for b in 1 7; do
      RUN -m "$W/$1.vklm" -b $b -t 2 --control-vector "$W/cv.gguf" --control-vector-scale $sc --control-vector-mode $mode \
        --logits-test "$W/ids_$1.txt" "$W/out.bin"
      compare "$W/cv.json" "$W/out.bin" logits "$1, $mode, batch $b"
    done
    if [ $1 != minicpm5 ] && RUN --list-gpus 2>&1 | grep -q "gpu_device = "; then
      RUN -m "$W/$1.vklm" --gpu -1 --gpu-device 0 -b 7 -t 2 --control-vector "$W/cv.gguf" --control-vector-scale $sc \
        --control-vector-mode $mode --logits-test "$W/ids_$1.txt" "$W/out.bin" 2>/dev/null
      compare "$W/cv.json" "$W/out.bin" logits "$1, $mode, gpu"
    fi
  done
}
for v in $VARIANTS; do cvec_check $v; done
RUN -m "$W/qwen35.vklm" -t 2 --control-vector "$W/cv.gguf" --control-vector-scale 0 --logits-test "$W/ids_qwen35.txt" "$W/out.bin"
compare "$W/tiny_qwen35/reference.json" "$W/out.bin" logits "qwen35, scale 0 = no vector"

echo "== 5. tokenizer vs Hugging Face tokenizers"
"$PY" tests/test_tokenizer.py "$EXE" "$W/qwen4.vklm" "$W/tokenizer.json"

echo "== 5c. MiniCPM5 (another model family): model, tokenizer and chat prompt vs the official code"
for f in tokenizer.json chat_template.jinja; do
  [ -f "$W/minicpm5_$f" ] || "$PY" -c "from huggingface_hub import hf_hub_download as d; import shutil; shutil.copy(d('openbmb/MiniCPM5-15B-A2.5B','$f'), '$W/minicpm5_$f')"
done
if [ ! -f "$W/minicpm5.vklm" ]; then
  "$PY" tests/make_tiny_model.py minicpm5 "$W/tiny_minicpm5" >/dev/null 2>&1
  "$PY" tools/convert.py --hf-dir "$W/tiny_minicpm5" --tokenizer "$W/minicpm5_tokenizer.json" --experts f32 --dense f32 \
    "$W/minicpm5.vklm" >/dev/null
fi
"$PY" -c "import json; print(' '.join(map(str, json.load(open('$W/tiny_minicpm5/reference.json'))['ids'])))" > "$W/ids_minicpm5.txt"
for b in 1 7; do
  RUN -m "$W/minicpm5.vklm" -b $b -t 2 --logits-test "$W/ids_minicpm5.txt" "$W/out.bin"
  compare "$W/tiny_minicpm5/reference.json" "$W/out.bin" logits "minicpm5, batch $b"
done
cvec_check minicpm5
"$PY" tests/test_tokenizer.py "$EXE" "$W/minicpm5.vklm" "$W/minicpm5_tokenizer.json"
"$PY" tests/test_chat_template.py "$EXE" "$W/minicpm5.vklm" "$W/minicpm5_tokenizer.json" "$W/minicpm5_chat_template.jinja"

echo "== 5e. Llama-style models (LlamaForCausalLM: MiniCPM5-1B / 2B, Llama 3.x, SmolLM2): RoPE tables and tiny models vs the official code, CPU and GPU"
"$PY" tests/test_llama.py "$EXE" "$W/minicpm5_tokenizer.json" --work "$W/llama"   # includes sliding window (mistral_swa) and rope dynamic / longrope
"$PY" tests/test_gemma4.py "$EXE" "$W/minicpm5_tokenizer.json" --work "$W/gemma4" --cpu-only   # Gemma 4 (E / unified layouts) tiny models + RoPE tables (the GPU half runs where there is a GPU: drop --cpu-only)
# The next checks need real model folders (tokenizer + chat template), so they run when LLAMA_HF (a Llama-style HF folder) is set:
#   python tests/make_tiny_model.py llama OUT --like HF_DIR ; tests/test_llama_chat.py, test_tools_llama.py, test_draft_lm.py, test_server_draft.py (see docs/FULL_GUIDE.md)

echo "== 5f. --auto: the settings it picks for pretend PCs (no GPU, built-in GPU 16-40 GB, cards 4-24 GB; reads only the model headers)"
if [ -f qwen3.5-4b-heretic.q4pc ] && [ -f qwen4-35b-heretic-fable5-q4.vklm ]; then "$PY" tests/test_auto.py "$EXE"
else echo "   skipped: needs qwen3.5-4b-heretic.q4pc and qwen4-35b-heretic-fable5-q4.vklm in the repo folder"; fi

echo "== 5b. tools (MCP servers, commands, the call filter, the chat template)"
gcc -O2 -std=c11 -Isrc/third_party tests/fake_mcp.c src/third_party/cJSON.c -lm -o "$W/fake_mcp"
gcc -O2 -std=c11 -Isrc -Isrc/third_party tests/test_tools.c src/tools.c src/platform.c src/third_party/cJSON.c \
  -lm -lpthread -o "$W/test_tools" && "$W/test_tools" "$W/fake_mcp" "$W"
[ -f "$W/chat_template_q35.jinja" ] || "$PY" -c "from huggingface_hub import hf_hub_download as d; import shutil; \
shutil.copy(d('Qwen/Qwen3.5-0.8B','chat_template.jinja'), '$W/chat_template_q35.jinja')"
"$PY" tests/test_tools_template.py "$EXE" "$W/qwen35.vklm" "$W/tokenizer.json" "$W/chat_template_q35.jinja" "$W/fake_mcp" "$W"
[ -f "$W/encoding_qwen4.py" ] || "$PY" -c "from huggingface_hub import hf_hub_download as d; import shutil; shutil.copy(d('Qwen/Qwen4-35B-A3B','encoding_qwen4.py'), '$W/encoding_qwen4.py')"
"$PY" tests/test_tools_template_qwen4.py "$EXE" "$W/qwen4.vklm" "$W/tokenizer.json" "$W/encoding_qwen4.py" "$W/fake_mcp" "$W"

echo "== 5d. DFlash draft (block diffusion): block logits vs a torch reference, same greedy answer"
for v in v1 v2; do
  if [ "$v" = v1 ]; then tv=qwen35; else tv=qwen4; fi
  [ -f "$W/tiny_draft_$v/model.safetensors" ] || "$PY" tests/make_tiny_draft.py $v "$W/tiny_draft_$v" >/dev/null
  [ -f "$W/df_$v.draft" ] || "$PY" tools/convert.py "$W/df_$v.draft" --draft-model "$W/tiny_draft_$v" >/dev/null
  [ -f "$W/df_${v}_f32.draft" ] || "$PY" tools/convert.py "$W/df_${v}_f32.draft" --draft-model "$W/tiny_draft_$v" --draft-prec f32 >/dev/null
  "$PY" tests/ref_dflash.py $v "$W/tiny_$tv" "$W/tiny_draft_$v" "$W/ids_$tv.txt" "$W/ref_df_$v.json"
  RUN -m "$W/$tv.vklm" --draft-model "$W/df_${v}_f32.draft" -t 2 --logits-test "$W/ids_$tv.txt" "$W/out.bin" --dflash-test "$W/df.bin"
  "$PY" - "$W/ref_df_$v.json" "$W/df.bin" "$v" <<'PY'
import json, sys, numpy as np
ref = np.array(json.load(open(sys.argv[1]))["logits"], np.float32)
out = np.fromfile(sys.argv[2], np.float32).reshape(ref.shape)
err = np.abs(out - ref).max() / ref.std()
same = (out.argmax(1) == ref.argmax(1)).sum()
print("   %-3s draft block logits: error %.1e x std, same top token %d/%d" % (sys.argv[3], err, same, len(ref)))
sys.exit(0 if err < 3e-3 and same == len(ref) else 1)
PY
  RUN -m "$W/$tv.vklm" -t 2 --prompt-ids "$W/prompt_$tv.txt" -n 50 --temp 0 --no-mtp --quiet 2>/dev/null > "$W/gen_off.txt"
  for b in 4 8; do
    RUN -m "$W/$tv.vklm" --draft-model "$W/df_$v.draft" --dflash-block $b -t 2 --prompt-ids "$W/prompt_$tv.txt" -n 50 --temp 0 --quiet 2>/dev/null > "$W/gen_on.txt"
    cmp -s "$W/gen_off.txt" "$W/gen_on.txt" && echo "   $v, block $b: same answer" || { echo "   $v block $b: DIFFERENT"; exit 1; }
  done
  # two drafters (copy-ahead takes over on long matches) and the draft in GPU memory (the CPU without a GPU): same answer
  for o in "--copy-strong 4 --copy-max 16" "--draft-gpu-layers -1" "--gpu -1 --draft-gpu-layers 1 --dflash-block 16"; do
    RUN -m "$W/$tv.vklm" --draft-model "$W/df_$v.draft" -t 2 --prompt-ids "$W/prompt_$tv.txt" -n 50 --temp 0 --quiet $o 2>/dev/null > "$W/gen_on.txt"
    cmp -s "$W/gen_off.txt" "$W/gen_on.txt" && echo "   $v, $o: same answer" || { echo "   $v $o: DIFFERENT"; exit 1; }
  done
  # the output head on the GPU (the draft's guesses picked there too for v1): same sampled answer as with the head on the CPU
  for o in "--temp 0" "--temp 1 --top-k 20 --seed 7"; do
    RUN -m "$W/$tv.vklm" --draft-model "$W/df_$v.draft" -t 2 --prompt-ids "$W/prompt_$tv.txt" -n 50 --quiet $o --gpu -1 --gpu-device 0 --draft-gpu-layers 1 --gpu-head 0 --gpu-replay 0 2>/dev/null > "$W/gen_off.txt"
    RUN -m "$W/$tv.vklm" --draft-model "$W/df_$v.draft" -t 2 --prompt-ids "$W/prompt_$tv.txt" -n 50 --quiet $o --gpu -1 --gpu-device 0 --draft-gpu-layers 1 2>/dev/null > "$W/gen_on.txt"
    cmp -s "$W/gen_off.txt" "$W/gen_on.txt" && echo "   $v, $o, output head on the GPU: same answer" || { echo "   $v $o: the GPU output head gives a DIFFERENT answer"; exit 1; }
  done
  # DFlash + GPU: the target's logits and the draft's block logits against the CPU run (skipped without a Vulkan device)
  rc=0; "$PY" tests/test_dflash_gpu.py "$EXE" "$W/$tv.vklm" "$W/df_${v}_f32.draft" "$W/ids_$tv.txt" --gpu-device 0 || rc=$?
  [ "$rc" = 0 ] || [ "$rc" = 77 ] || { echo "   $v: DFlash + GPU differs from the CPU"; exit 1; }
done

if [ "${ARM:-0}" = 1 ]; then
  echo "== 6. ARM64 build (run with qemu)"
  aarch64-linux-gnu-gcc -O2 -march=armv8.2-a+dotprod -static -Isrc tests/test_kernels.c src/kernels.c src/kernels_x86.c \
    src/kernels_arm.c src/platform.c -lm -lpthread -o "$W/test_kernels_arm" && qemu-aarch64 "$W/test_kernels_arm"
  aarch64-linux-gnu-gcc -O2 -march=armv8.2-a+dotprod -static -std=c11 -Isrc -Isrc/third_party -o "$W/vkllm-arm64" \
    src/main.c src/model.c src/kernels.c src/kernels_x86.c src/kernels_arm.c src/tokenizer.c src/platform.c \
    src/vision.c src/tools.c src/third_party/cJSON.c src/gpu_none.c -lm -lpthread
  for v in $VARIANTS; do
    qemu-aarch64 "$W/vkllm-arm64" --config "$W/empty.ini" -m "$W/$v.vklm" -b 7 -t 2 --logits-test "$W/ids_$v.txt" "$W/out.bin"
    compare "$W/tiny_$v/reference.json" "$W/out.bin" logits "$v on ARM64"
  done
  for v in qwen35 qwen4; do   # two-step word scoring vs full scoring, both on ARM
    qemu-aarch64 "$W/vkllm-arm64" --config "$W/empty.ini" -m "$W/${v}_q4.vklm" -t 2 --logits-test "$W/ids_$v.txt" "$W/full.bin"
    qemu-aarch64 "$W/vkllm-arm64" --config "$W/empty.ini" -m "$W/${v}_q4.vklm" -t 2 --fast-scores-always \
      --logits-test "$W/ids_$v.txt" "$W/fast.bin"
    "$PY" - "$W/full.bin" "$W/fast.bin" "$v" <<'PY'
import sys, numpy as np
f = np.fromfile(sys.argv[1], np.float32).reshape(-1, 512); g = np.fromfile(sys.argv[2], np.float32).reshape(-1, 512)
fin = np.isfinite(g); same = (f.argmax(1) == g.argmax(1)).mean(); diff = np.abs(f[fin] - g[fin]).max()
print("   %-9s two-step scoring on ARM64: same top token %.3f, candidates within %.1e" % (sys.argv[3], same, diff))
sys.exit(0 if same == 1 and diff < 1e-4 * np.abs(f).max() else 1)
PY
  done
  for sk in 0.001 0.5; do   # input skipping with 8-bit column copies (NEON kernel) vs the same on x86
    qemu-aarch64 "$W/vkllm-arm64" --config "$W/empty.ini" -m "$W/qwen35_cols8.vklm" -t 2 -b 1 --skip-inputs $sk --skip-all \
      --logits-test "$W/ids_qwen35.txt" "$W/arm.bin"
    RUN -m "$W/qwen35_cols8.vklm" -t 2 -b 1 --skip-inputs $sk --skip-all --logits-test "$W/ids_qwen35.txt" "$W/x86.bin"
    close "$W/x86.bin" "$W/arm.bin" "input skipping $sk, ARM64 vs x86" 0.02
  done
fi

if [ -n "${VISION_HF:-}" ]; then
  echo "== 7. image encoder vs Hugging Face"
  [ -f "$W/vision.vklm" ] || "$PY" tools/convert.py --hf-dir "$VISION_HF" "$W/vision.vklm" >/dev/null
  "$PY" tests/test_vision.py "$EXE" "$W/vision.vklm" "$VISION_HF"
fi
echo "all tests passed"
