# Georgian OmniVoice synthesis

vkllm includes a native Georgian OmniVoice voice-design path using the pinned checkpoint and Higgs Audio V2 decoder. The graph implements one Georgian (`ka`) utterance with the default `female, young adult` voice instruction and 24 denoising steps. See [OmniVoice graph details](OMNIVOICE_GRAPH.md) and [waveform decoder details](OMNI_CODEC.md). The offline [speech converter](../tools/convert_speech.py) writes the existing versioned `.vklm` package format.

## Convert and synthesize

Use the [Georgian voice snapshot](https://huggingface.co/NMikka/omnivoice-finetuned-ka/tree/00b17ee41107cf77fb90e1be2bcbd3943126104f) and [base audio tokenizer](https://huggingface.co/k2-fsa/OmniVoice/tree/3fc979d1cd72492cd679c5ac2611e0d7ac047ba1/audio_tokenizer). The converter needs Python 3.11+ and NumPy. Keep the JSON files and original Safetensors together in each directory. Select a new destination for both the package and WAV.

~~~powershell
python tools\convert_speech.py omnivoice C:\models\voice-ka --codec C:\models\voice\audio_tokenizer -o .\omni-ka.vklm
~~~

```powershell
.\vkllm.exe --synthesize -m .\omni-ka.vklm --text "გამარჯობა!" --output .\new.wav --seed 87021
```

The seed is optional. Start a persistent HTTP listener with the same package.

```powershell
.\vkllm.exe --synthesize -m .\omni-ka.vklm --serve --port 8093
```

Use `--gpu auto` for automatic selection, `--gpu 0` for CPU or `--gpu -1` to require Vulkan setup. Use `--gpu-device N` to pin a device. Set `VKLLM_SPEECH_TOKEN` to require bearer authentication. See [HTTP and original-service comparison commands](NATIVE_SERVICES.md#native-gigaam-and-omnivoice).

Send UTF-8 JSON to `POST /v1/audio/speech`. Include `input` containing Georgian text and `language` set to `ka`. Optional fields are `model` set to `omnivoice` or null, `voice` set to `default` and `response_format` set to `wav`. The example assumes a configured bearer token.

```powershell
$body = @{ input = 'გამარჯობა!'; language = 'ka'; model = 'omnivoice'; voice = 'default'; response_format = 'wav' } | ConvertTo-Json -Compress
[System.IO.File]::WriteAllText((Join-Path (Get-Location) 'request.json'), $body, [System.Text.UTF8Encoding]::new($false))
curl.exe -fsS http://127.0.0.1:8093/v1/audio/speech -H "Authorization: Bearer $env:VKLLM_SPEECH_TOKEN" -H "Content-Type: application/json; charset=utf-8" --data-binary "@request.json" -o .\response.wav
```

The output is a 24 kHz mono PCM16 WAV. CLI and HTTP produce one utterance with the default voice. Voice cloning, custom voice instructions and multilingual synthesis remain unsupported.

## Compare output

Compare the native WAV with output from the pinned OmniVoice 0.2.1 reference using the same Georgian text and seed where the reference supports it. Check that the output decodes, listen for pronunciation and timing, and record duration and elapsed time divided by audio duration. For decoder investigations, compare the frame-major eight-code sequence and intermediate activations described in [OMNI_CODEC.md](OMNI_CODEC.md). Treat this as a scoped single-utterance voice-design comparison: reference conditioning, cloning, chunking and upstream optional text normalization are outside the native path. These examples and parity have not been validated here; no quality or performance result is implied.
