#include "runtime/nl_gpu_head.h"
#include "gpu_evidence.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { Gpu *gpu; } NLGpuHead;

static int project_head(void *ctx, const float *input, float *output,
                        char *err, size_t cap) {
    NLGpuHead *head = ctx;
    return !head || gpu_projection_run(head->gpu, input, output, err, (int)cap);
}

static void destroy_head(void *ctx) {
    NLGpuHead *head = ctx;
    if (!head) return;
    gpu_close(head->gpu);
    free(head);
}

int runtime_nl_gpu_head_enable(NLModel *model, const GpuCatalogDevice *device,
                               char *err, size_t cap) {
    if (!model || !device) return -1;
    NLHeadView view;
    if (nl_head_view(model, &view)) return -1;
    NLGpuHead *head = calloc(1, sizeof *head);
    if (!head) return -1;
    if (gpu_projection_open_checked(device->raw_index, device, &head->gpu, err, (int)cap)) {
        free(head);
        return -1;
    }
    GpuNvfp4Matrix matrix = {
        view.rows, view.cols, view.data, view.blocks,
        view.packed_bytes, view.scale_bytes, view.scales
    };
    int rc = gpu_projection_setup_nvfp4(head->gpu, &matrix, err, (int)cap);
    if (rc == GPU_PROBE_UNSUPPORTED) {
        fprintf(stderr, "Lightning: packed Vulkan projection unavailable, using expanded FP32 Vulkan head\n");
        rc = gpu_nl_head_setup(head->gpu, view.rows, view.cols, nl_head_rows,
                               model, err, (int)cap);
    }
    if (rc || nl_head_bind_backend(model, head, project_head, destroy_head)) {
        destroy_head(head);
        return -1;
    }
    return 0;
}

typedef struct {
    Gpu *gpu;
    NLModel *model;
    float *embed_batch;
} NLGpuFullCtx;

static int nl_cold_bridge(void *ud, int moe_idx, const float *x,
                          const int *ids, const float *weights,
                          int count, float *accum_out) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    return (!ctx || !ctx->model) ? -1 : nl_eval_experts_cpu(ctx->model, moe_idx, x, ids, weights, count, accum_out);
}

static int nl_cold_batch_bridge(void *ud, int moe_idx, const float *x,
                                int n_tokens, const int *tok_ids,
                                const int *ex_ids, const float *weights,
                                int count, float *accum_out) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    return (!ctx || !ctx->model) ? -1 :
           nl_eval_experts_cpu_batch(ctx->model, moe_idx, x, n_tokens, tok_ids, ex_ids, weights, count, accum_out);
}

static int nl_full_step_bridge(void *ud, int id, int pos, float *logits, char *err, size_t cap) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx || !ctx->gpu || !ctx->model) return -1;
    float emb[2688];
    nl_embed_token(ctx->model, id, emb);
    return gpu_nl_full_step(ctx->gpu, emb, pos, logits != NULL, logits, nl_cold_bridge, ctx, err, (int)cap);
}

static int nl_full_step_pick_bridge(void *ud, int id, int pos, int mask_chat, int *out_id,
                                    char *err, size_t cap) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx || !ctx->gpu || !ctx->model || !out_id) return -1;
    float emb[2688];
    nl_embed_token(ctx->model, id, emb);
    return gpu_nl_full_step_pick(ctx->gpu, emb, pos, mask_chat, out_id, nl_cold_bridge, ctx, err, (int)cap);
}

enum { NL_GPU_PREFILL_BRIDGE_MAX = 512 };

static int nl_full_prefill_bridge(void *ud, const int *ids, int pos0, int count,
                                  float *logits, char *err, size_t cap) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx || !ctx->gpu || !ctx->model || !ctx->embed_batch || !ids || count < 1) return -1;
    int off = 0;
    while (off < count) {
        int chunk = count - off;
        if (chunk > NL_GPU_PREFILL_BRIDGE_MAX) chunk = NL_GPU_PREFILL_BRIDGE_MAX;
        float *want = (off + chunk == count) ? logits : NULL;
        if (chunk == 1) {
            if (nl_full_step_bridge(ctx, ids[off], pos0 + off, want, err, cap) != 0) return -1;
        } else {
            nl_embed_tokens(ctx->model, ids + off, chunk, ctx->embed_batch);
            if (gpu_nl_full_prefill(ctx->gpu, ctx->embed_batch, pos0 + off, chunk,
                                    want != NULL, want, nl_cold_batch_bridge, ctx,
                                    err, (int)cap) != 0)
                return -1;
        }
        off += chunk;
    }
    return 0;
}

static int nl_full_prefill_pick_bridge(void *ud, const int *ids, int pos0, int count,
                                       int mask_chat, int *out_id, char *err, size_t cap) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx || !ctx->gpu || !ctx->model || !ctx->embed_batch || !ids || !out_id || count < 1) return -1;
    int off = 0;
    while (off < count) {
        int chunk = count - off;
        if (chunk > NL_GPU_PREFILL_BRIDGE_MAX) chunk = NL_GPU_PREFILL_BRIDGE_MAX;
        int is_last = (off + chunk == count);
        if (chunk == 1) {
            if (is_last) {
                if (nl_full_step_pick_bridge(ctx, ids[off], pos0 + off, mask_chat, out_id, err, cap) != 0)
                    return -1;
            } else {
                if (nl_full_step_bridge(ctx, ids[off], pos0 + off, NULL, err, cap) != 0)
                    return -1;
            }
        } else {
            nl_embed_tokens(ctx->model, ids + off, chunk, ctx->embed_batch);
            if (is_last) {
                if (gpu_nl_full_prefill_pick(ctx->gpu, ctx->embed_batch, pos0 + off, chunk,
                                             mask_chat, out_id, nl_cold_batch_bridge, ctx,
                                             err, (int)cap) != 0)
                    return -1;
            } else {
                if (gpu_nl_full_prefill(ctx->gpu, ctx->embed_batch, pos0 + off, chunk,
                                        0, NULL, nl_cold_batch_bridge, ctx,
                                        err, (int)cap) != 0)
                    return -1;
            }
        }
        off += chunk;
    }
    return 0;
}

static int nl_full_spec_cap_bridge(void *ud) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    return (ctx && ctx->gpu) ? gpu_nl_full_spec_cap(ctx->gpu) : 0;
}

static int nl_full_verify_bridge(void *ud, const int *ids, int pos0, int count,
                                 float *logits, char *err, size_t cap) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx || !ctx->gpu || !ctx->model || !ctx->embed_batch || !ids || !logits ||
        count < 2 || count > 64)
        return -1;
    nl_embed_tokens(ctx->model, ids, count, ctx->embed_batch);
    return gpu_nl_full_verify(ctx->gpu, ctx->embed_batch, pos0, count, logits,
                              nl_cold_batch_bridge, ctx, err, (int)cap);
}

static int nl_full_verify_pick_bridge(void *ud, const int *ids, int pos0, int count,
                                      int mask_chat, int *out_ids, char *err, size_t cap) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx || !ctx->gpu || !ctx->model || !ctx->embed_batch || !ids || !out_ids ||
        count < 2 || count > 64)
        return -1;
    nl_embed_tokens(ctx->model, ids, count, ctx->embed_batch);
    return gpu_nl_full_verify_pick(ctx->gpu, ctx->embed_batch, pos0, count, mask_chat,
                                   out_ids, nl_cold_batch_bridge, ctx, err, (int)cap);
}

static int nl_full_commit_bridge(void *ud, int accepted, char *err, size_t cap) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx || !ctx->gpu) return -1;
    return gpu_nl_full_commit(ctx->gpu, accepted, err, (int)cap);
}

static int nl_full_ss_draft_bridge(void *ud, const float *embed_rows8, int pos0,
                                   float *out_hidden7, int *out_top20_ids, float *out_top20_lp,
                                   char *err, size_t cap) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx || !ctx->gpu) return -1;
    return gpu_nl_full_solospec_draft(ctx->gpu, embed_rows8, pos0, out_hidden7,
                                      out_top20_ids, out_top20_lp,
                                      nl_cold_batch_bridge, ctx, err, (int)cap);
}

static int nl_full_ss_verify_tree_bridge(void *ud, const float *embed_rows, int pos0,
                                         int n_nodes, const int *parents, int mask_chat,
                                         int *out_best_ids, float *out_logits,
                                         int *out_top8_ids, float *out_top8_vals,
                                         char *err, size_t cap) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx || !ctx->gpu) return -1;
    return gpu_nl_full_solospec_verify_tree(ctx->gpu, embed_rows, pos0, n_nodes, parents, mask_chat,
                                            out_best_ids, out_logits, out_top8_ids, out_top8_vals,
                                            nl_cold_batch_bridge, ctx, err, (int)cap);
}

static int nl_full_state_save_bridge(void *ud, int pos, void *mamba_dst, void *kv_dst,
                                     char *err, size_t cap) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx || !ctx->gpu) return -1;
    return gpu_nl_full_state_save(ctx->gpu, pos, mamba_dst, kv_dst, err, (int)cap);
}

static int nl_full_state_load_bridge(void *ud, int pos, const void *mamba_src, const void *kv_src,
                                     char *err, size_t cap) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx || !ctx->gpu) return -1;
    return gpu_nl_full_state_load(ctx->gpu, pos, mamba_src, kv_src, err, (int)cap);
}

static int nl_full_ss_commit_tree_bridge(void *ud, int pos0, const int *accepted_nodes, int n_keep,
                                         char *err, size_t cap) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx || !ctx->gpu) return -1;
    return gpu_nl_full_solospec_commit_tree(ctx->gpu, pos0, accepted_nodes, n_keep, err, (int)cap);
}

static void nl_full_reset_bridge(void *ud) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (ctx && ctx->gpu) gpu_nl_full_reset(ctx->gpu);
}

static void nl_full_destroy_bridge(void *ud) {
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)ud;
    if (!ctx) return;
    gpu_close(ctx->gpu);
    free(ctx->embed_batch);
    free(ctx);
}

int runtime_nl_gpu_full_enable(NLModel *model, const GpuCatalogDevice *device,
                               int context, int cache_mib, char *err, size_t cap) {
    if (!model || !device) return -1;
    const char *env = getenv("VKLLM_NL_GPU");
    if (env && !strcmp(env, "0")) {
        fprintf(stderr, "Lightning: VKLLM_NL_GPU=0 set, falling back to Vulkan output head\n");
        return runtime_nl_gpu_head_enable(model, device, err, cap);
    }
    NLModelView *mv = (NLModelView *)calloc(1, sizeof *mv);
    GpuNLModelDesc *desc = (GpuNLModelDesc *)calloc(1, sizeof *desc);
    NLGpuFullCtx *ctx = (NLGpuFullCtx *)calloc(1, sizeof *ctx);
    if (!mv || !desc || !ctx) {
        free(mv); free(desc); free(ctx);
        if (err && cap) snprintf(err, cap, "out of memory preparing Lightning Vulkan descriptor");
        return -1;
    }
    if (nl_model_view(model, mv) != 0) {
        free(mv); free(desc); free(ctx);
        return -1;
    }
    desc->schedule = mv->schedule;
    desc->e4 = mv->e4;
    desc->final_gamma = mv->final_gamma;
    for (int i = 0; i < NL_VIEW_LAYERS; ++i) desc->gamma[i] = mv->gamma[i];
    for (int i = 0; i < NL_VIEW_MAMBAS; ++i) {
        desc->mamba[i].in  = (GpuNLFp8Mat){ mv->mamba[i].in.data,  mv->mamba[i].in.rows,  mv->mamba[i].in.cols,  mv->mamba[i].in.input_scale,  mv->mamba[i].in.lut };
        desc->mamba[i].out = (GpuNLFp8Mat){ mv->mamba[i].out.data, mv->mamba[i].out.rows, mv->mamba[i].out.cols, mv->mamba[i].out.input_scale, mv->mamba[i].out.lut };
        desc->mamba[i].taps = mv->mamba[i].taps;
        desc->mamba[i].bias = mv->mamba[i].bias;
        desc->mamba[i].a_log = mv->mamba[i].a_log;
        desc->mamba[i].d = mv->mamba[i].d;
        desc->mamba[i].dt_bias = mv->mamba[i].dt_bias;
        desc->mamba[i].gamma = mv->mamba[i].gamma;
    }
    for (int i = 0; i < NL_VIEW_MOES; ++i) {
        desc->moe[i].gate = mv->moe[i].gate;
        desc->moe[i].correction = mv->moe[i].correction;
        for (int e = 0; e <= NL_VIEW_EXPERTS; ++e) {
            desc->moe[i].up[e]   = (GpuNLNvfp4Mat){ mv->moe[i].up[e].data,   mv->moe[i].up[e].blocks,   mv->moe[i].up[e].rows,   mv->moe[i].up[e].cols,   mv->moe[i].up[e].lut };
            desc->moe[i].down[e] = (GpuNLNvfp4Mat){ mv->moe[i].down[e].data, mv->moe[i].down[e].blocks, mv->moe[i].down[e].rows, mv->moe[i].down[e].cols, mv->moe[i].down[e].lut };
        }
    }
    for (int i = 0; i < NL_VIEW_ATTNS; ++i) {
        desc->attn[i].q = (GpuNLBf16Mat){ mv->attn[i].q.data, mv->attn[i].q.rows, mv->attn[i].q.cols };
        desc->attn[i].k = (GpuNLBf16Mat){ mv->attn[i].k.data, mv->attn[i].k.rows, mv->attn[i].k.cols };
        desc->attn[i].v = (GpuNLBf16Mat){ mv->attn[i].v.data, mv->attn[i].v.rows, mv->attn[i].v.cols };
        desc->attn[i].o = (GpuNLBf16Mat){ mv->attn[i].o.data, mv->attn[i].o.rows, mv->attn[i].o.cols };
        desc->attn[i].k_scale = mv->attn[i].k_scale;
        desc->attn[i].v_scale = mv->attn[i].v_scale;
        desc->attn[i].k_lut = mv->attn[i].k_lut;
        desc->attn[i].v_lut = mv->attn[i].v_lut;
    }
    desc->head = (GpuNLNvfp4Mat){ mv->head.data, mv->head.blocks, mv->head.rows, mv->head.cols, mv->head.lut };
    for (int i = 0; i < NL_VIEW_LAYERS; ++i) {
        desc->cvec[i] = mv->cvec[i];
        desc->cvec_k[i] = mv->cvec_k[i];
    }
    desc->cvec_mode = mv->cvec_mode;
    desc->cvec_scale = mv->cvec_scale;

    ctx->model = model;
    ctx->embed_batch = (float *)malloc((size_t)NL_GPU_PREFILL_BRIDGE_MAX * 2688 * sizeof(float));
    if (!ctx->embed_batch) {
        free(mv); free(desc); free(ctx);
        if (err && cap) snprintf(err, cap, "out of memory allocating Lightning batch embedding buffer");
        return -1;
    }
    char lerr[256] = "";
    int rc = gpu_nl_full_open_checked(device->raw_index, device, &ctx->gpu, lerr, sizeof lerr);
    int cache_slots = 0;
    if (!rc) rc = gpu_nl_full_setup(ctx->gpu, desc, context, cache_mib, &cache_slots, lerr, sizeof lerr);
    free(mv);
    free(desc);
    if (rc) {
        nl_full_destroy_bridge(ctx);
        if (rc == GPU_PROBE_ALLOCATION || rc == GPU_PROBE_UNSUPPORTED) {
            fprintf(stderr, "Lightning: full Vulkan unavailable (%s), falling back to Vulkan output head\n", lerr);
            return runtime_nl_gpu_head_enable(model, device, err, cap);
        }
        if (err && cap) snprintf(err, cap, "%s", lerr[0] ? lerr : "Lightning Vulkan setup failed");
        return -1;
    }
    if (nl_step_bind_backend(model, ctx, nl_full_step_bridge, nl_full_reset_bridge, nl_full_destroy_bridge) ||
        nl_prefill_bind_backend(model, nl_full_prefill_bridge) ||
        nl_verify_bind_backend(model, nl_full_spec_cap_bridge, nl_full_verify_bridge, nl_full_commit_bridge) ||
        nl_pick_bind_backend(model, nl_full_step_pick_bridge, nl_full_prefill_pick_bridge, nl_full_verify_pick_bridge) ||
        nl_state_bind_backend(model, nl_full_state_save_bridge, nl_full_state_load_bridge)) {
        nl_full_destroy_bridge(ctx);
        return -1;
    }
    int ss_gpu_active = 0;
    if (nl_has_solospec(model)) {
        NLSoloSpecView sv;
        if (nl_solospec_view(model, &sv) == 0) {
            GpuNLSoloSpecDesc sdesc;
            memset(&sdesc, 0, sizeof(sdesc));
            memcpy(sdesc.skip, sv.skip, sizeof(sdesc.skip));
            for (int i = 0; i < NL_VIEW_MAMBAS; ++i) {
                for (int j = 0; j < 2; ++j)
                    sdesc.mamba[i][j] = (GpuNLLoraPair){ sv.mamba[i][j].a, sv.mamba[i][j].b, sv.mamba[i][j].rows, sv.mamba[i][j].cols };
            }
            for (int i = 0; i < NL_VIEW_ATTNS; ++i) {
                for (int j = 0; j < 4; ++j)
                    sdesc.attn[i][j] = (GpuNLLoraPair){ sv.attn[i][j].a, sv.attn[i][j].b, sv.attn[i][j].rows, sv.attn[i][j].cols };
            }
            char serr[256] = "";
            int src = gpu_nl_full_solospec_setup(ctx->gpu, &sdesc, serr, sizeof(serr));
            if (src == GPU_PROBE_OK) {
                if (nl_solospec_bind_backend(model, nl_full_ss_draft_bridge,
                                             nl_full_ss_verify_tree_bridge,
                                             nl_full_ss_commit_tree_bridge) == 0) {
                    ss_gpu_active = 1;
                }
            } else if (src == GPU_PROBE_ALLOCATION || src == GPU_PROBE_UNSUPPORTED) {
                fprintf(stderr, "Lightning: Vulkan SoloSpec unavailable (%s), continuing with standard Vulkan decode\n",
                        serr[0] ? serr : "insufficient VRAM");
            } else {
                if (err && cap) snprintf(err, cap, "%s", serr[0] ? serr : "Lightning Vulkan SoloSpec setup failed");
                return -1;
            }
        }
    }
    int scap = gpu_nl_full_spec_cap(ctx->gpu);
    fprintf(stderr, "Lightning: full 52-layer Vulkan active on %s (context %d, %d hot NVFP4 expert slots%s%s)\n",
            gpu_name(ctx->gpu), context, cache_slots,
            scap > 0 ? ", spec verify T<=4" : "",
            ss_gpu_active ? ", SoloSpec 8-node tree active" : "");
    return 0;
}

void runtime_nl_gpu_evidence(const NLModel *model, const char *boundary) {
    int is_full = 0;
    void *ctx = nl_backend_handle(model, &is_full);
    if (!ctx) return;
    const Gpu *gpu = is_full ? ((const NLGpuFullCtx *)ctx)->gpu
                             : ((const NLGpuHead *)ctx)->gpu;
    if (gpu) gpu_evidence_print(stderr, is_full ? "target" : "projection", boundary, gpu);
}
