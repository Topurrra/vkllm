/* Validated dimension indices. The storage order is part of the v1/v2 ABI. */
#pragma once
enum {
    C_HIDDEN, C_LAYERS, C_VOCAB, C_HEADS, C_KV_HEADS, C_HEAD_DIM, C_ROT_DIM,
    C_LIN_NK, C_LIN_NV, C_LIN_DK, C_LIN_DV, C_CONV_K,
    C_EXPERTS, C_TOPK, C_MOE_INTER, C_SHARED_INTER,
    C_HC, C_HC_RANK,
    C_PLE_LAYER, C_PLE_DIM, C_NGRAM, C_HEADS_PER_NGRAM, C_PLE_CONV_K, C_EOS,
    C_IDX_HEADS, C_IDX_DIM, C_IDX_BUDGET, C_IDX_RATIO,
    C_OUT_GATE_SIGMOID, C_NORM_TOPK,
    /* version 2 */
    C_INTER,                           /* dense MLP width (models without experts) */
    C_MROPE_T, C_MROPE_H, C_MROPE_W,   /* multimodal RoPE sections (interleaved) */
    C_MTP_LAYERS,                      /* multi-token-prediction layers stored in the file */
    C_FAMILY,                          /* 0 = Qwen4, 1 = Qwen3.5/3.6, 2 = MiniCPM5 (chat template differences) */
    C_IMG_TOKEN, C_VIS_START, C_VIS_END,
    C_V_DEPTH, C_V_HIDDEN, C_V_HEADS, C_V_INTER, C_V_PATCH, C_V_TPATCH, C_V_MERGE, C_V_NPOS, C_V_OUT, C_V_THETA,
    C_THINK_DEFAULT,                   /* the model's own thinking default: 1 = on, 2 = off, 0 = not stored */
    C_ROUTER,                          /* expert scores: 0 = softmax (Qwen), 1 = sigmoid, chosen with a bias (MiniCPM5) */
    C_ROUTE_SCALE,                     /* expert weights times this / 10000 (0 = 1) */
    /* JEV decision models (tools/convert.py packs head.safetensors as "jev.*" tensors; 0 = not a JEV file) */
    C_JEV_SLOTS,                       /* decision head outputs (24) */
    C_JEV_TEMPLATE,                    /* prompt template: 1 = "bare-v1" */
    C_JEV_SOFTCAP,                     /* logit soft-cap * 10000 (0 = none) */
    /* Inkling-2 (looped MoE, tools/convert.py --gguf; more parameters are floats in the "ink.params" tensor) */
    C_INK_LOOP_START, C_INK_LOOP_END,  /* layers [start, end) are the loop core */
    C_INK_PASSES,                      /* passes through the core (each pass has its own KV cache / conv state) */
    C_INK_GATE_RANK,                   /* width of the loop controllers */
    C_INK_BLOCK,                       /* attention-residual block size (layers) */
    C_INK_SWA,                         /* sliding window of the local attention layers */
    C_INK_NREL, C_INK_EXTENT,          /* learned relative-position bias: values per head, distances covered */
    C_INK_LOG_FLOOR,                   /* position scaling of global attention: 1 + alpha*log(max(1, (pos+1)/floor)) */
    C_COUNT
};
enum { CVEC_PROJECT = 0, CVEC_ADD = 1 };
#define CVEC_MAXK 4     /* most directions per layer in a control vector */
#define SPEC_MAX 16     /* most draft tokens verified in one step (a DFlash block needs 16) */
#define MAX_LAYERS 256
#define RING_EXTRA (SPEC_MAX + 4)   /* extra history slots so undone draft tokens never clobber needed ones */
