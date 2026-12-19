#pragma once

/* Server replay retains exact prompt IDs with the generated span. */
#define SRV_SPANS 32
#define SRV_SPAN_BYTES (512u * 1024u)

/* Operations the loaded runtime can represent. Callers must still validate
   the particular position, input, active lease and checkpoint identity.
   Exclusive access is required. Flags never imply concurrent execution. */
enum {
    SESSION_RESET    = 1u << 0,
    SESSION_SNAPSHOT = 1u << 1, /* private in-memory capture */
    SESSION_RESTORE  = 1u << 2, /* matching private capture */
    SESSION_TRUNCATE = 1u << 3, /* plain history rewind */
    SESSION_PREFIX   = 1u << 4, /* reuse of committed prompt state */
    SESSION_COMMIT   = 1u << 5, /* checked speculative commit */
    SESSION_DISK     = 1u << 6, /* keyed serialized state */
    SESSION_SCOPED   = 1u << 7, /* scope-checked CPU checkpoints */
    SESSION_CONTINUE = 1u << 8  /* interactive conversation */
};
