/* One-command model download (--pull REPO[:FILE]): Hugging Face repos of .vklm models. No networking code of its own: it runs
   the Hugging Face CLI (hf) if there is one, else curl (which Windows 10+, macOS and Linux ship). */
#pragma once
#include <stddef.h>
#include "auto.h"

typedef struct {
    const char *spec;      /* "owner/name" or "owner/name:file.vklm" (or a huggingface.co URL of the repo) */
    const char *dir;       /* where model folders go (default "models", or $VKLLM_MODELS); the files land in <dir>/<name>/ */
    int dry;               /* only say what would be done */
    int want_draft;        /* also fetch the repo's DFlash draft model (.dflash2 / .dflash) */
} PullOptions;
/* 0 = the model is there (model_path = its file, draft_path = the draft file or ""), else 1 (the reason is printed) */
int pull_model(const PullOptions *o, const Hardware *hw, char *model_path, size_t mcap, char *draft_path, size_t dcap);
