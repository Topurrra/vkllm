/* One-command model download (--pull REPO[:FILE]): Hugging Face repos of .vklm models. No networking code of its own: it runs
   the Hugging Face CLI (hf) if there is one, else curl (which Windows 10+, macOS and Linux ship). */
#pragma once
#include <stddef.h>
#include "auto.h"
#include "model_meta.h"

typedef struct {
    const char *spec;      /* "owner/name" or "owner/name:file.vklm" (or a huggingface.co URL of the repo) */
    const char *dir;       /* where model folders go (default "models", or $VKLLM_MODELS); the files land in <dir>/<name>/ */
    int dry;               /* only say what would be done */
    int want_draft;        /* also fetch the repo's DFlash draft model (.dflash2 / .dflash) */
} PullOptions;
/* Catalog operations never download weights. fetch() invokes curl for a listing;
   parse() accepts a caller-supplied HF API response (len excludes NUL). Only
   UNAVAILABLE permits the wrapper's legacy hf + explicit filename fallback;
   malformed/oversize catalogs must not silently turn into unlisted pulls. */
typedef enum { PULL_OK, PULL_UNAVAILABLE, PULL_INVALID, PULL_LIMIT, PULL_NOMEM, PULL_IO } PullStatus;
typedef struct PullCatalog PullCatalog;
typedef struct PullPreview PullPreview;
typedef enum { PULL_MODEL_FILE, PULL_CONFIG_FILE, PULL_DRAFT_FILE } PullRole;
typedef struct {
    char name[256], path[1100];          /* repo-relative name, local destination */
    uint64_t size, local_size;            /* bytes; size meaningful iff size_known */
    int size_known, local_known, local_present, local_ready; /* local_known=0: stat unavailable; local_ready is size/presence ONLY */
} PullFile;
typedef struct {
    const char *repo, *directory;        /* borrowed from the preview */
    int catalog_known, gated, explicit_file, draft_requested;
} PullPreviewInfo;

typedef enum {
    PULL_META_NON_MODEL, PULL_META_MISSING, PULL_META_SIZE_MISMATCH,
    PULL_META_VALID, PULL_META_UNSUPPORTED, PULL_META_MALFORMED,
    PULL_META_IO, PULL_META_NOMEM
} PullMetaState;
typedef struct {
    PullMetaState state;
    char detail[192]; /* diagnostic or explanation; owned by this structure */
} PullModelInspection;

/* Opaque outputs are set to NULL on failure; free functions accept NULL.
   Errors can be captured in the optional err[cap]. Catalog cap: 4 MiB, 4096
   siblings, 64 model variants. Absent/non-exact sizes are never guessed. */
PullStatus pull_catalog_parse(const char *spec, const char *json, size_t len,
                             PullCatalog **out, char *err, size_t cap);
PullStatus pull_catalog_fetch(const char *spec, PullCatalog **out, char *err, size_t cap);
/* Parse a local copy of the listing within the same byte/entry limits. */
PullStatus pull_catalog_read(const char *spec, const char *path, PullCatalog **out, char *err, size_t cap);
void pull_catalog_free(PullCatalog *catalog);

/* Read-only local checks: stat candidates; inspect only the selected, apparently
   complete local .vklm/.q4pc directory. No process, network, mkdir or downloads.
   catalog may be NULL only with an explicit filename. hw is required only for
   automatic selection among multiple model variants; its eligibility is the
   caller's responsibility. Each preview owns its choices and strings. To
   select an alternate variant reuse the catalog and pass repo:filename.
   Returned file pointers remain valid until pull_preview_free(). */
PullStatus pull_preview_select(const PullOptions *o, const Hardware *hw, const PullCatalog *catalog,
                              PullPreview **out, char *err, size_t cap);
/* Same selection, plus one optional owned selected metadata view if valid.
   No second directory open is needed to compare the selected model. */
PullStatus pull_preview_select_view(const PullOptions *o, const Hardware *hw, const PullCatalog *catalog,
                                   PullPreview **out, ModelMeta **view, char *err, size_t cap);
size_t pull_preview_count(const PullPreview *p);
int pull_preview_info(const PullPreview *p, PullPreviewInfo *info); /* 0 on success */
const PullFile *pull_preview_variant(const PullPreview *p, size_t index);
const PullFile *pull_preview_file(const PullPreview *p, PullRole role); /* NULL for absent roles */
/* Borrowed snapshot from selection. Status is independent of catalog membership
   and size. VALID verifies directory structure, not payload authenticity, model
   architecture compatibility, or readiness for inference. */
const PullModelInspection *pull_preview_selected_meta(const PullPreview *p);
/* Re-stat and optionally read just one variant's local header/directory now;
   never download or alter the preview. Returns 0 for a classified observation
   (including missing/unsupported); nonzero for an invalid request. Optional
   *view receives a NEW owned ModelMeta only for VALID; free via model_meta_free.
   Never pass a view slot containing a live object. */
int pull_preview_inspect_variant(const PullPreview *p, size_t index, PullModelInspection *out,
                                 ModelMeta **view);
void pull_preview_free(PullPreview *p);
/* Execute only this preview's files (or just print if dry); no relisting or
   reranking. Local availability is rechecked. Paths must fit before any writes. */
int pull_preview_execute(const PullPreview *p, int dry, char *model_path, size_t mcap,
                         char *draft_path, size_t dcap);
/* 0 = the model is there (model_path = its file, draft_path = the draft file or ""), else 1 (the reason is printed) */
int pull_model(const PullOptions *o, const Hardware *hw, char *model_path, size_t mcap, char *draft_path, size_t dcap);
