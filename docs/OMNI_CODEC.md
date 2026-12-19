# Native OmniVoice waveform decoder

`omni_codec_decode` accepts one utterance with eight code IDs per frame in `[frames, 8]` order. Each ID is in `0..1023`. The caller receives `960 * frames` mono F32 samples at 24 kHz. This path implements the decoder from the pinned OmniVoice audio tokenizer using the shared speech projection for CPU and Vulkan. [Pinned codec configuration](https://huggingface.co/k2-fsa/OmniVoice/blob/3fc979d1cd72492cd679c5ac2611e0d7ac047ba1/audio_tokenizer/config.json)

| Source tensors | Native computation |
| --- | --- |
| `quantizer.quantizers.{0..7}.codebook.embed` and `.project_out.{weight,bias}` | Look up a width-64 vector in each codebook. Project each vector to width 1024, add its bias and sum the eight results in codebook order. |
| `fc2.{weight,bias}` | Project the sum to the 256-channel acoustic latent. |
| `acoustic_decoder.conv1` | Apply a seven-tap, zero-padded convolution to reach 1024 channels. |
| `acoustic_decoder.block.{0..4}` | Apply Snake, then transpose convolution with strides `8, 5, 4, 2, 3`. Each block halves the channel width and applies three residual units with dilation `1, 3, 9`. |
| `acoustic_decoder.snake1.alpha` and `.conv2` | Apply Snake and a seven-tap, zero-padded convolution to produce the raw mono waveform. |

The `.vklm` directory prefixes these 136 F32 tensors with `codec.`. Conversion packs the five `conv_t1.weight` tensors from `[in, out, tap]` to `[tap, out, in]` for direct use by the shared row-major projection. Other tensor axes follow the source checkpoint. The transpose convolution scatters each tap into `input_frame * stride + tap - ceil(stride / 2)`. Higgs sets `output_padding` to `stride % 2`, so the output extent is `input_frames * stride`, including for the odd strides. Its final convolution feeds directly into the raw PCM. [HiggsAudioV2 tokenizer decode](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/higgs_audio_v2_tokenizer/modeling_higgs_audio_v2_tokenizer.py) · [DAC decoder blocks](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/dac/modeling_dac.py)

The quantizer lookup, Snake, padding, transpose-convolution scatter and residual schedule are specific to this codec. The semantic and acoustic encoders are required for reference-audio conditioning and are outside this decoder.

## Owner comparison

- Feed identical code IDs to native decode and to the pinned Transformers decoder in `[1, 8, frames]` order. Compare raw float samples before normalization, PCM conversion or silence processing. Record maximum and RMS error, length, sample rate and any timing offset.
- If the waveforms diverge, compare the summed width-1024 quantizer output, the 256-channel `fc2` output, and each block output. Convert reference activations from channel-major `[1, channels, frames]` to frame-major before comparing.
- Use a single-frame input with edge code IDs `0` and `1023`, a 33-frame sequence to cross a 256-row decoder tile after the first upsampling block, and a captured Georgian utterance. Compare CPU and Vulkan with the same input and check the boundaries of both odd-stride blocks. Listen to the rendered utterance for timing and pronunciation.
