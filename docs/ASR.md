# Georgian speech recognition

vkllm runs the Georgian FastConformer encoder and greedy RNN-T decoder in native code. The CLI and HTTP service share the same recognizer. Both packages use float32 and the v5 VKLLM001 tensor directory.

| AI-Guide checkpoint | Native package | Request selection | Audio limit |
| --- | --- | --- | --- |
| [lukab/ka-fastconformer](https://huggingface.co/lukab/ka-fastconformer/tree/d2fecea799013991d77b8cbefe9140f6a8807f52) | AS01 | model ka-fastconformer, mode full-context | 30 seconds |
| [NVIDIA Georgian FastConformer final](https://huggingface.co/nvidia/stt_ka_fastconformer_hybrid_large_pc/tree/bdfd7871e0574001e650e741d6201d40205db6bb) | AS02 | model nvidia-fastconformer, mode realtime, final utterance | 20 seconds |

Use PCM16 WAV input with one or two channels and an 8–96 kHz sample rate. Audio preparation converts it to 16 kHz mono and applies the AI-Guide speech gain. Quiet or very short utterances yield empty text. HTTP also accepts raw little-endian mono PCM16 at 16 kHz through audio/pcm.

The [native listener](NATIVE_SERVICES.md#compare-speech-with-ai-guide) also applies the AI-Guide upload caps. AS01 accepts WAV up to 12,000,000 bytes and raw PCM up to 960,000 bytes. AS02 accepts WAV up to 3,900,000 bytes and raw PCM up to 640,000 bytes. For example, 20 seconds of 96 kHz stereo exceeds the AS02 HTTP limit. Use a 16 kHz mono recording for direct comparisons.

## Conversion

Use Python 3.11 or later with NumPy and SentencePiece installed. Pass the original .nemo from the pinned model directory. The converter checks the archive's size and SHA-256 before reading it, then writes the .vklm atomically. It reads the training checkpoint's tensor records with the existing restricted state-dictionary reader. Leave room for the approximately 459 MB temporary checkpoint and the approximately 459 MB output.

~~~powershell
python tools/convert_asr.py C:\models\ka-conversation\ka-fastconformer.nemo -o C:\models\ka-conversation.vklm
python tools/convert_asr.py C:\models\ka-final\stt_ka_fastconformer_hybrid_large_pc.nemo -o C:\models\ka-final.vklm
~~~

Both packages share the same expected tensor names and dimensions. The converter packs the float32 RNN-T weights, preprocessor window and mel filterbank alongside a UTF-8 table derived from the pinned SentencePiece vocabulary.

## CLI and HTTP

Select CPU with --gpu 0, require a checked Vulkan device with --gpu -1, or use the default --gpu auto. Vulkan accelerates eligible dense projections. Spectral features, depthwise convolutions, relative-position attention scores, and the recurrent decoding loop run on CPU.

The console reports CPU and Vulkan projection counts. A shape without a suitable kernel uses the reference implementation. On a failed or numerically inconsistent GPU projection, unpinned Auto drops the device and starts the utterance again on CPU before returning text. A pinned device failure returns an error. Cancellation does not trigger a retry.

~~~powershell
.\vkllm.exe --transcribe -m C:\models\ka-conversation.vklm --language ka --audio C:\audio\ka.wav --gpu 0
.\vkllm.exe --transcribe -m C:\models\ka-conversation.vklm --language ka --audio C:\audio\ka.wav --gpu -1
.\vkllm.exe --transcribe -m C:\models\ka-conversation.vklm --language ka --serve --port 8092
~~~

~~~powershell
curl.exe -H "Content-Type: audio/wav" --data-binary "@C:\audio\ka.wav" "http://127.0.0.1:8092/v1/audio/transcriptions?language=ka&model=ka-fastconformer&mode=full-context"
~~~

The CLI and HTTP response include text, language, and model. Configure VKLLM_SPEECH_TOKEN before starting the server to require bearer authentication. To serve AS02, select ka-final.vklm, model=nvidia-fastconformer, and mode=realtime. Each server process selects one checkpoint at startup.

## Reference comparison

Use the existing AI-Guide NeMo worker for the same input and checkpoint. For AS01 request a Georgian conversational decode. For AS02 request a final Georgian decode. The CPU, Vulkan, and reference commands should return Georgian text with punctuation for the same clear utterance. Compare text and, when instrumenting the reference, valid feature count, subsampled frame count and raw decoder token IDs before comparing timing. The frontend follows NeMo 2.5's centered, zero-padded 512-point STFT. It processes floor(samples / 160) valid mel frames and rounds their count up through three stride-two subsampling stages.

The native source and conversion script have had static checks. Conversion of full checkpoints, transcript parity, device placement, and runtime measurements need owner verification.

## Current scope

The shared graph is the 17-layer Georgian FastConformer with an eight-head relative-position encoder and one-layer LSTM transducer. The streaming NVIDIA Georgian checkpoint needs a separate cache-aware encoder lifecycle. CTC selection and partial Georgian results are unsupported by this path.

The pinned [GigaAM Multilingual v2 config](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/blob/c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8/config.json) uses a different three-stack, 25-layer Zapformer. A native port needs its causal subsampling and multirate stack wiring, the trained language conditioning and late fusion, and binding for its formatted RNN-T head. The Georgian converter accepts the two checkpoints listed above.
