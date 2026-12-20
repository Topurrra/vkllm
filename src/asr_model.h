#pragma once
#include "operations/public/speech_projection.h"

typedef struct Gpu Gpu;
typedef struct AsrFastConformer AsrFastConformer;
/* No transcript was published. An unpinned caller can retry on CPU. */
enum { ASR_DEVICE_FAILED = -2 };

/* Full-context FastConformer on a single 16 kHz mono waveform (up to 30 s).
   Each call owns its activation buffers. Serialize calls sharing a GPU context.
   A supplied GPU is an existing private gpu_ops_open_checked handle. Release
   it before closing the model. The caller frees successful *text. */
AsrFastConformer *asr_fastconformer_open(const char *model_path, char *err, int errn);
void asr_fastconformer_close(AsrFastConformer *model);
int asr_fastconformer_conversational(const AsrFastConformer *model);
int asr_fastconformer_transcribe(AsrFastConformer *model, const float *pcm, int samples,
                                Gpu *gpu,const SpeechProjectionOps *ops,char **text, char *err, int errn,
                                int (*cancel)(void *),void *ctx);
