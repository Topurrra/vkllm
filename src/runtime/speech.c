/* One explicitly selected model and optional private GPU context per session. */
#include "runtime/public/speech.h"
#include "speech_gpu.h"
#include "asr_model.h"
#include "speech_graph.h"
#include "speech_synthesis.h"
#include "gigaam.h"
#include "models/public/tinyasr.h"
#include "formats/public/tinyasr_io.h"
#include "media_pcm.h"
#include "auto.h"
#include "gpu.h"
#include "gpu_evidence.h"
#include "operations/public/cpu_caps.h"
#include "platform.h"
#include "cJSON.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    TasrTaskFn fn;
    void      *ctx;
} TasrPoolCtx;

static void tasr_pool_trampoline(void *arg, int idx, int tid) {
    (void)tid;
    TasrPoolCtx *p = (TasrPoolCtx *)arg;
    p->fn(p->ctx, (size_t)idx);
}

static void tasr_pool_parallel(void *user, size_t count, TasrTaskFn fn, void *ctx) {
    (void)user;
    if (!fn || count == 0) return;
    if (count == 1) { fn(ctx, 0); return; }
    TasrPoolCtx p = { fn, ctx };
    pool_run(tasr_pool_trampoline, &p, (int)count);
}

static void dir_of_path(const char *path, char *out, size_t cap) {
    if (!out || !cap) return;
    out[0] = 0;
    if (!path) return;
    const char *s1 = strrchr(path, '/');
    const char *s2 = strrchr(path, '\\');
    const char *sep = (!s1 || (s2 && s2 > s1)) ? s2 : s1;
    if (!sep) return;
    size_t len = (size_t)(sep - path);
    if (len >= cap) len = cap - 1;
    memcpy(out, path, len);
    out[len] = 0;
}

static int speech_file_exists(const char *path) {
    if (!path || !path[0]) return 0;
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static int find_companion(const char *dir, const char *env_key, const char *n1, const char *n2,
                          char *out, size_t cap) {
    if (!out || !cap) return 0;
    out[0] = 0;
    if (env_key && env_key[0]) {
        const char *ev = getenv(env_key);
        if (ev && ev[0] && speech_file_exists(ev)) {
            snprintf(out, cap, "%s", ev);
            return 1;
        }
    }
    if (!dir || !dir[0]) return 0;
    const char *names[2] = { n1, n2 };
    for (int i = 0; i < 2; i++) {
        if (!names[i]) continue;
        snprintf(out, cap, "%s/%s", dir, names[i]);
        if (speech_file_exists(out)) return 1;
    }
    out[0] = 0;
    return 0;
}

struct SpeechSession {
    SpeechSessionInfo info;
    AsrFastConformer *ka;
    TasrModels       *tasr;
    TasrLid          *lid;
    char              tasr_lang_buf[32];
    char              tasr_dir[1024];
    char              tasr_vad_path[1024];
    char              tasr_para_path[1024];
    char             *ctx_bias;
    int               beam;
    int               threads;
    SpeechFamily      family;
    SpeechGraph      *graph;
    unsigned          seed;
    Gpu              *gpu;
    int               allow_fallback;
};

SpeechSession *speech_session_open(const SpeechOptions *options, char *err, int cap) {
    double start = now_sec();
    *err = 0;
    SpeechSession *s = calloc(1, sizeof *s);
    if (!s) {
        snprintf(err, cap, "cannot allocate speech session");
        return NULL;
    }
    const char *model = options->model, *language = options->language;
    int tts = options->synthesis, gpu = options->gpu, device = options->device, threads = options->threads;
    s->seed = options->seed;
    s->beam = options->beam > 0 ? options->beam : 4;
    s->threads = threads > 0 ? threads : cpu_count();
    if (s->threads < 1) s->threads = 1;
    if (options->context_bias && options->context_bias[0]) {
        size_t cl = strlen(options->context_bias);
        s->ctx_bias = (char *)malloc(cl + 1);
        if (s->ctx_bias) memcpy(s->ctx_bias, options->context_bias, cl + 1);
    }

    if (!tts && model && tasr_peek_tzf_file(model)) {
        kernels_init();
        pool_init(s->threads);
        dir_of_path(model, s->tasr_dir, sizeof s->tasr_dir);
        char vad_p[1024] = "", para_p[1024] = "", lid_p[1024] = "";
        find_companion(s->tasr_dir, "VKLLM_VAD_MODEL", "silero_vad.onnx.gz", "silero_vad.onnx", vad_p, sizeof vad_p);
        find_companion(s->tasr_dir, "VKLLM_PARA_MODEL", "tinypar.tpar.gz", "tinypar.tpar", para_p, sizeof para_p);
        find_companion(s->tasr_dir, "VKLLM_LID_MODEL", "tinylid.bin.gz", "tinylid.bin", lid_p, sizeof lid_p);
        snprintf(s->tasr_vad_path, sizeof s->tasr_vad_path, "%s", vad_p);
        snprintf(s->tasr_para_path, sizeof s->tasr_para_path, "%s", para_p);

        s->tasr = tasr_models_open(model, vad_p[0] ? vad_p : NULL, para_p[0] ? para_p : NULL,
                                   tasr_pool_parallel, NULL, s->threads, err, (size_t)cap);
        if (!s->tasr) goto failed;
        if (lid_p[0]) {
            char lerr[256] = "";
            s->lid = tasr_lid_open(lid_p, vad_p[0] ? vad_p : NULL,
                                   tasr_pool_parallel, NULL, s->threads, lerr, sizeof lerr);
            if (!s->lid && lerr[0])
                fprintf(stderr, "speech: tinylid optional load skipped (%s)\n", lerr);
        }
        const char *req_lang = (language && language[0]) ? language : "auto";
        if (strcmp(req_lang, "auto") != 0 && !tasr_models_has_lang(s->tasr, req_lang)) {
            snprintf(err, cap, "language '%s' is not supported by this TinyASR model", req_lang);
            goto failed;
        }
        snprintf(s->tasr_lang_buf, sizeof s->tasr_lang_buf, "%s", req_lang);
        s->info = (SpeechSessionInfo){
            .model = "tinyasr",
            .language = s->tasr_lang_buf,
            .synthesis = 0,
            .full_context = 1,
            .auto_language = 1,
            .partial = 1,
            .is_tinyasr = 1
        };
        fprintf(stderr, "speech: tinyasr (%s, %u langs, vad=%s, lid=%s, para=%s), CPU %d thr, load %.3f s\n",
                s->tasr_lang_buf, tasr_models_lang_count(s->tasr),
                tasr_models_has_vad(s->tasr) ? "silero" : "energy",
                s->lid ? "on" : "off",
                tasr_models_has_para(s->tasr) ? "on" : "off",
                s->threads, now_sec() - start);
        sys_memory_report("speech", "load");
        return s;
    }

    s->info = (SpeechSessionInfo){ .language = language, .model = "ka-fastconformer", .synthesis = tts };
    s->family = sg_identify(model);
    if (s->family == SG_UNKNOWN || tts != (s->family == SG_OMNIVOICE)) {
        snprintf(err, cap, "cannot open a supported %s package (.vklm or .tzf[.gz])", tts ? "synthesis" : "recognition");
        goto failed;
    }
    if (!language || !language[0]) {
        snprintf(err, cap, "missing --language for this .vklm speech package");
        goto failed;
    }
    if (strcmp(language, "ka") && (s->family != SG_GIGAAM || (strcmp(language, "en") && strcmp(language, "ru")))) {
        snprintf(err, cap, "unsupported language for this package. Select ka, or en or ru for GigaAM");
        goto failed;
    }
    if (s->family == SG_FASTCONFORMER) {
        s->ka = asr_fastconformer_open(model, err, cap);
        if (!s->ka) goto failed;
        s->info.auto_language = 1;
        s->info.full_context = asr_fastconformer_conversational(s->ka);
        if (!s->info.full_context) s->info.model = "nvidia-fastconformer";
    } else {
        s->graph = sg_open(model, s->family, err, cap);
        if (!s->graph) goto failed;
        s->info.full_context = s->family == SG_GIGAAM;
        s->info.model = tts ? "omnivoice" : "gigaam";
    }
    s->allow_fallback = gpu == 1 && device < 0;
    if (gpu) {
        AutoGpuCollection evidence = {0};
        int i = auto_ops_candidate(device, &evidence);
        if (i < 0 || gpu_ops_open_checked(i, &evidence.result.devices.dev[i], &s->gpu, 0, err, cap)) {
            if (!*err) snprintf(err, cap, "Vulkan unavailable. %.420s", evidence.diagnostic);
            if (gpu < 0 || device >= 0) goto failed;
            fprintf(stderr, "speech: CPU fallback (%s)\n", err);
            err[0] = 0;
        }
    }
    kernels_init();
    pool_init(s->threads);
    fprintf(stderr, "speech: %s (%s), %s, load %.3f s\n", s->info.model, language,
            s->gpu ? gpu_name(s->gpu) : "CPU", now_sec() - start);
    if (sys_memory_reporting()) gpu_evidence_print(stderr, "speech", "load", s->gpu);
    sys_memory_report("speech", "load");
    return s;

failed:
    speech_session_close(s);
    return NULL;
}

void speech_session_close(SpeechSession *s) {
    if (!s) return;
    if (s->gpu) gpu_close(s->gpu);
    sg_close(s->graph);
    if (s->ka) asr_fastconformer_close(s->ka);
    if (s->tasr) tasr_models_close(s->tasr);
    if (s->lid) tasr_lid_close(s->lid);
    free(s->ctx_bias);
    free(s);
}

const SpeechSessionInfo *speech_session_info(const SpeechSession *s) {
    return &s->info;
}

void speech_session_report_turn_end(const SpeechSession *s) {
    if (sys_memory_reporting()) gpu_evidence_print(stderr, "speech", "turn-end", s->gpu);
    sys_memory_report("speech", "turn-end");
}

int speech_synthesis_input_valid(const char *text) {
    return speech_synth_text_valid(text);
}

SpeechResult speech_session_synthesize(SpeechSession *s, const char *text, unsigned char **wav, size_t *bytes,
                                       char *err, int cap, SpeechCancel cancel, void *ctx) {
    sg_begin(s->graph, &s->gpu, speech_runtime_projection_ops(), s->allow_fallback, cancel, ctx, err, cap);
    int status = speech_synthesize(s->graph, text, s->seed, wav, bytes);
    int failed = sg_end(s->graph);
    if (cancel && cancel(ctx)) return SPEECH_CANCELLED;
    if (status == -2) return SPEECH_INVALID_TEXT;
    return (failed || status) ? SPEECH_INFERENCE_FAILED : SPEECH_OK;
}

static int add_span(cJSON *o, const char *text, int count, const char *hint) {
    const char *labels[] = {"ka", "en", "ru"};
    int hits[3] = {0};
    for (const char *p = text; *p;) {
        int c = sg_utf8_next(&p);
        if (c < 0) return -1;
        if ((c >= 0x10d0 && c <= 0x10f0) || (c >= 0x1c90 && c <= 0x1cbf)) hits[0]++;
        else if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) hits[1]++;
        else if ((c >= 0x410 && c <= 0x44f) || c == 0x401 || c == 0x451) hits[2]++;
    }
    cJSON *langs = cJSON_AddArrayToObject(o, "languages"), *spans = cJSON_AddArrayToObject(o, "segments");
    if (!langs || !spans) return -1;
    const char *primary = hint;
    for (int i = 0; i < 3; i++) {
        int k = 0;
        for (int j = 1; j < 3; j++) if (hits[j] > hits[k]) k = j;
        if (!hits[k]) break;
        if (!i) primary = labels[k];
        cJSON *label = cJSON_CreateString(labels[k]);
        if (!label || !cJSON_AddItemToArray(langs, label)) { cJSON_Delete(label); return -1; }
        hits[k] = 0;
    }
    if (!*text) return 0;
    cJSON *span = cJSON_CreateObject();
    if (!span || !cJSON_AddItemToArray(spans, span)) { cJSON_Delete(span); return -1; }
    return cJSON_AddNumberToObject(span, "start", 0) && cJSON_AddNumberToObject(span, "end", count / 16000.0) &&
           cJSON_AddStringToObject(span, "text", text) && cJSON_AddStringToObject(span, "language", primary) ? 0 : -1;
}

static void pick_tinyasr_lang(SpeechSession *s, const float *samples, int count,
                              char *lang_out, size_t lang_cap, float *lid_prob_out) {
    if (lid_prob_out) *lid_prob_out = 0.0f;
    if (strcmp(s->tasr_lang_buf, "auto") != 0) {
        snprintf(lang_out, lang_cap, "%s", s->tasr_lang_buf);
        return;
    }
    uint32_t nl = tasr_models_lang_count(s->tasr);
    if (nl == 1) {
        const char *c0 = tasr_models_lang(s->tasr, 0);
        snprintf(lang_out, lang_cap, "%s", c0 ? c0 : "en");
        return;
    }
    if (s->lid && nl > 1) {
        char cands[512] = "";
        size_t pos = 0;
        for (uint32_t i = 0; i < nl; i++) {
            const char *c = tasr_models_lang(s->tasr, i);
            if (!c) continue;
            int n = snprintf(cands + pos, sizeof cands - pos, "%s%s", i ? "," : "", c);
            if (n > 0 && pos + (size_t)n < sizeof cands) pos += (size_t)n;
        }
        float p = 0.0f;
        int rc = tasr_lid_detect(s->lid, samples, (size_t)count, cands, lang_out, lang_cap, &p);
        if (rc == 1 && lang_out[0] && tasr_models_has_lang(s->tasr, lang_out)) {
            if (lid_prob_out) *lid_prob_out = p;
            return;
        }
    }
    const char *fallback = tasr_models_lang(s->tasr, 0);
    snprintf(lang_out, lang_cap, "%s", fallback ? fallback : "en");
}

static SpeechResult transcribe(SpeechSession *s, const void *audio, size_t n, int partial, int wav,
                               char **json, char *err, int cap, SpeechCancel cancel, void *ctx) {
    char *text = NULL;
    *json = NULL;
    if (cancel && cancel(ctx)) {
        snprintf(err, cap, "request cancelled");
        return SPEECH_CANCELLED;
    }
    int count = 0;
    int seconds = s->tasr ? 3600 : (s->info.full_context ? 30 : 20);
    float *samples = NULL;
    MediaPcmStatus st = (wav ? media_pcm_wav_16k : media_pcm_raw_16k)(audio, n, seconds, &samples, &count);
    if (st != MEDIA_PCM_OK) {
        snprintf(err, cap, "could not prepare PCM16 audio (%d seconds maximum)", seconds);
        return st == MEDIA_PCM_INVALID ? SPEECH_INVALID_AUDIO : SPEECH_INFERENCE_FAILED;
    }
    if (cancel && cancel(ctx)) {
        free(samples);
        snprintf(err, cap, "request cancelled");
        return SPEECH_CANCELLED;
    }

    if (s->tasr) {
        char det_lang[32] = "";
        float lid_p = 0.0f;
        pick_tinyasr_lang(s, samples, count, det_lang, sizeof det_lang, &lid_p);
        TasrWord *words = NULL;
        size_t n_words = 0;
        float eou_p = -1.0f;
        int rc = tasr_transcribe_pcm(s->tasr, det_lang, s->beam, s->ctx_bias, partial,
                                     samples, (size_t)count, &words, &n_words, &eou_p,
                                     cancel, ctx, err, (size_t)cap);
        free(samples);
        if (cancel && cancel(ctx)) {
            tasr_words_free(words, n_words);
            snprintf(err, cap, "request cancelled");
            return SPEECH_CANCELLED;
        }
        if (rc != 0) {
            tasr_words_free(words, n_words);
            return SPEECH_INFERENCE_FAILED;
        }
        text = tasr_words_join(words, n_words);
        cJSON *o = cJSON_CreateObject();
        if (o && text &&
            cJSON_AddStringToObject(o, "text", text) &&
            cJSON_AddStringToObject(o, "language", det_lang) &&
            cJSON_AddStringToObject(o, "model", s->info.model) &&
            cJSON_AddNumberToObject(o, "duration", (double)count / 16000.0)) {
            if (lid_p > 0.0f) cJSON_AddNumberToObject(o, "language_prob", (double)lid_p);
            if (eou_p >= 0.0f) cJSON_AddNumberToObject(o, "eou", (double)eou_p);
            cJSON *warr = cJSON_AddArrayToObject(o, "words");
            if (warr) {
                for (size_t i = 0; i < n_words; i++) {
                    cJSON *wo = cJSON_CreateObject();
                    if (!wo) continue;
                    cJSON_AddStringToObject(wo, "word", words[i].text ? words[i].text : "");
                    cJSON_AddNumberToObject(wo, "start", (double)words[i].start);
                    cJSON_AddNumberToObject(wo, "end", (double)words[i].end);
                    if (words[i].join) cJSON_AddBoolToObject(wo, "join", 1);
                    cJSON_AddItemToArray(warr, wo);
                }
            }
            cJSON *segs = cJSON_AddArrayToObject(o, "segments");
            if (segs && text[0]) {
                cJSON *seg = cJSON_CreateObject();
                if (seg) {
                    double s0 = n_words ? (double)words[0].start : 0.0;
                    double s1 = n_words ? (double)words[n_words - 1].end : ((double)count / 16000.0);
                    cJSON_AddNumberToObject(seg, "start", s0);
                    cJSON_AddNumberToObject(seg, "end", s1);
                    cJSON_AddStringToObject(seg, "text", text);
                    cJSON_AddStringToObject(seg, "language", det_lang);
                    cJSON_AddItemToArray(segs, seg);
                }
            }
            *json = cJSON_PrintUnformatted(o);
        }
        cJSON_Delete(o);
        free(text);
        tasr_words_free(words, n_words);
        if (!*json) { snprintf(err, cap, "could not serialize transcript"); return SPEECH_INFERENCE_FAILED; }
        return SPEECH_OK;
    }

    if (s->family == SG_GIGAAM && count < 320) {
        free(samples);
        snprintf(err, cap, "GigaAM requires at least 20 ms of audio");
        return SPEECH_INVALID_AUDIO;
    }
    int rc = 0;
    if (!media_pcm_speech_gain(samples, count)) text = calloc(1, 1);
    else if (s->family == SG_GIGAAM) {
        sg_begin(s->graph, &s->gpu, speech_runtime_projection_ops(), s->allow_fallback, cancel, ctx, err, cap);
        rc = gigaam_transcribe(s->graph, samples, count, s->info.language, &text);
        if (sg_end(s->graph)) rc = -1;
        if (!rc && text) {
            size_t first = 0, last = strlen(text);
            while (first < last && isspace((unsigned char)text[first])) ++first;
            while (last > first && isspace((unsigned char)text[last - 1])) --last;
            memmove(text, text + first, last - first);
            text[last - first] = 0;
        }
    } else if (s->ka) {
        rc = asr_fastconformer_transcribe(s->ka, samples, count, s->gpu, speech_runtime_projection_ops(), &text, err, cap, cancel, ctx);
        if (rc == ASR_DEVICE_FAILED && s->allow_fallback && !gpu_failed(s->gpu) && (!cancel || !cancel(ctx))) {
            if (sys_memory_reporting()) gpu_evidence_print(stderr, "speech", "abandon", s->gpu);
            fprintf(stderr, "speech: Vulkan projection failed, retrying this utterance on CPU\n");
            gpu_close(s->gpu);
            s->gpu = NULL;
            rc = asr_fastconformer_transcribe(s->ka, samples, count, NULL, speech_runtime_projection_ops(), &text, err, cap, cancel, ctx);
        }
    } else {
        rc = -1;
        snprintf(err, cap, "no active recognition backend");
    }
    free(samples);
    if (cancel && cancel(ctx)) {
        free(text);
        snprintf(err, cap, "request cancelled");
        return SPEECH_CANCELLED;
    }
    if (rc) { free(text); return SPEECH_INFERENCE_FAILED; }
    cJSON *o = cJSON_CreateObject();
    if (o && text && cJSON_AddStringToObject(o, "text", text) &&
        cJSON_AddStringToObject(o, "language", s->info.language) && cJSON_AddStringToObject(o, "model", s->info.model) &&
        (s->family != SG_GIGAAM || !add_span(o, text, count, s->info.language)))
        *json = cJSON_PrintUnformatted(o);
    cJSON_Delete(o);
    free(text);
    if (!*json) { snprintf(err, cap, "could not serialize transcript"); return SPEECH_INFERENCE_FAILED; }
    return SPEECH_OK;
}

SpeechResult speech_session_transcribe(SpeechSession *s, const void *audio, size_t n, int partial, int wav,
                                       char **json, char *err, int cap, SpeechCancel cancel, void *ctx) {
    SpeechResult result = transcribe(s, audio, n, partial, wav, json, err, cap, cancel, ctx);
    speech_session_report_turn_end(s);
    return result;
}

void speech_transcript_free(char *json) {
    cJSON_free(json);
}

int speech_asr_selftest(const char *models_dir, char *err, int cap) {
    kernels_init();
    int thr = cpu_count();
    if (thr < 1) thr = 1;
    pool_init(thr);
    return tasr_selftest(models_dir, tasr_pool_parallel, NULL, thr, err, (size_t)cap);
}
