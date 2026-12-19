/* Read-only format dispatch. An identity is never a validated directory or
   permission to execute. All strings are static; no borrowed file data. */
#pragma once
#include <stdint.h>
#include <stddef.h>

enum { PACKAGE_PREFIX = 16 };
typedef enum {
    PKG_RECOGNIZED, PKG_UNSUPPORTED, PKG_INVALID, PKG_ABSENT, PKG_IO
} PackageStatus;
typedef enum {
    PKG_UNKNOWN, PKG_CLASSIC, PKG_DENSE_PILOT, PKG_TEXT, PKG_GGUF,
    PKG_ANIMATION, PKG_TRANSCRIPTION, PKG_SYNTHESIS, PKG_LOOPRES
} PackageKind;
typedef struct {
    PackageStatus status;
    PackageKind kind;
    const char *format, *family, *hint;
    uint32_t version;
    int text_family;       /* TP_* for PKG_TEXT */
    int legacy;
} PackageIdentity;

/* Shared policy gate. Header identity classifies a candidate; it does not
   validate a package or grant execution. */
typedef enum {
    PKG_INTENT_ADVISE, PKG_INTENT_PULL, PKG_INTENT_SETUP,
    PKG_INTENT_PROFILE, PKG_INTENT_AUTO, PKG_INTENT_EXECUTE
} PackageIntent;
typedef enum {
    PKG_DECISION_REJECT, PKG_DECISION_ALLOW, PKG_DECISION_ROUTE
} PackageDisposition;
typedef enum {
    PKG_REASON_NONE, PKG_REASON_UNKNOWN, PKG_REASON_UNSUPPORTED,
    PKG_REASON_INVALID, PKG_REASON_MISSING, PKG_REASON_IO,
    PKG_REASON_CAPABILITY, PKG_REASON_VALIDATION_REQUIRED,
    PKG_REASON_MANUAL_ONLY
} PackageReason;
enum {
    PKG_MODE_CPU = 1u << 0, PKG_MODE_VULKAN = 1u << 1,
    PKG_MODE_RAW = 1u << 2, PKG_MODE_TEXT = 1u << 3,
    PKG_MODE_PULL = 1u << 4,
    /* Candidate roles only. The family checks identity, layout, recovery and
       placement before use. A resident head is not decoder offload. */
    PKG_MODE_DRAFT = 1u << 5, PKG_MODE_SOLOSPEC = 1u << 6,
    PKG_MODE_CONTROL = 1u << 7, PKG_MODE_VOCAB_HEAD = 1u << 8
};
typedef struct {
    PackageDisposition disposition;
    PackageReason reason;
    uint32_t allowed_modes;
    const char *route;
} PackageDecision;

PackageDecision package_decide(PackageIdentity id, PackageIntent intent);

/* Reuse the reader's own handle or mapped prefix when validation follows. */
PackageIdentity package_header(const void *data, size_t bytes);
PackageIdentity package_identify(const char *path);
const char *package_status_name(PackageStatus status);
