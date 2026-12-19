#pragma once

#include <math.h>
#include <stddef.h>
#include <string.h>

typedef int (*SpeechRnntProject)(void *ctx, const float *input, float *output,
                                 int rows, int in, int out, const float *weight, const float *bias);
typedef int (*SpeechRnntEmit)(void *ctx, int token);

typedef struct { const float *weight, *bias; } SpeechRnntMatrix;

typedef struct {
    int hidden, joint, classes, blank, max_symbols;
    const float *embedding;
    SpeechRnntMatrix input_gates, recurrent_gates, prediction, logits;
} SpeechRnnt;

#define SPEECH_RNNT_FLOATS(hidden, joint, classes) (11 * (hidden) + 2 * (joint) + (classes))

static inline float speech_sigmoid(float value) {
    return 1.0f / (1.0f + expf(-value));
}

static inline int speech_rnnt_predict(const SpeechRnnt *m, SpeechRnntProject project,
                                      void *ctx, const float *embedding, float *hidden,
                                      float *cell, float *gates, float *recurrent, float *prediction) {
    int n = m->hidden;
    if (project(ctx, embedding, gates, 1, n, 4 * n, m->input_gates.weight, m->input_gates.bias) ||
        project(ctx, hidden, recurrent, 1, n, 4 * n, m->recurrent_gates.weight, m->recurrent_gates.bias)) return -1;
    for (int i = 0; i < 4 * n; ++i) gates[i] += recurrent[i];
    /* PyTorch packs gates in input, forget, cell candidate, output order. */
    for (int i = 0; i < n; ++i) {
        float input = speech_sigmoid(gates[i]), forget = speech_sigmoid(gates[n + i]);
        float candidate = tanhf(gates[2 * n + i]), output = speech_sigmoid(gates[3 * n + i]);
        cell[i] = forget * cell[i] + input * candidate;
        hidden[i] = output * tanhf(cell[i]);
    }
    return project(ctx, hidden, prediction, 1, n, m->joint, m->prediction.weight, m->prediction.bias);
}

/* encoded has already passed through the encoder-side joint projection.
   Both callbacks report zero on success. Workspace holds SPEECH_RNNT_FLOATS floats. */
static inline int speech_rnnt_decode(const SpeechRnnt *m, SpeechRnntProject project, void *project_ctx,
                                     SpeechRnntEmit emit, void *emit_ctx, const float *encoded,
                                     int rows, float *workspace) {
    int n = m->hidden;
    float *hidden = workspace, *cell = hidden + n, *zeros = cell + n;
    float *gates = zeros + n, *recurrent = gates + 4 * n, *prediction = recurrent + 4 * n;
    float *joined = prediction + m->joint, *logits = joined + m->joint;
    memset(workspace, 0, (size_t)3 * n * sizeof *workspace);
    if (speech_rnnt_predict(m, project, project_ctx, zeros, hidden, cell, gates, recurrent, prediction)) return -1;
    for (int t = 0; t < rows; ++t) {
        const float *frame = encoded + (size_t)t * m->joint;
        for (int repeat = 0; repeat < m->max_symbols; ++repeat) {
            for (int i = 0; i < m->joint; ++i) {
                float sum = frame[i] + prediction[i];
                joined[i] = sum > 0.0f ? sum : 0.0f;
            }
            if (project(project_ctx, joined, logits, 1, m->joint, m->classes,
                        m->logits.weight, m->logits.bias)) return -1;
            int token = 0;
            for (int i = 1; i < m->classes; ++i) if (logits[i] > logits[token]) token = i;
            if (token == m->blank) break;
            if (emit(emit_ctx, token) ||
                speech_rnnt_predict(m, project, project_ctx, m->embedding + (size_t)token * n,
                                    hidden, cell, gates, recurrent, prediction)) return -1;
        }
    }
    return 0;
}
