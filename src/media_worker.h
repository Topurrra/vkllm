#pragma once

typedef struct media_worker media_worker;
typedef int (*media_worker_poll_fn)(void *ctx);

typedef enum {
    MEDIA_WORKER_OK,
    MEDIA_WORKER_ERROR,
    MEDIA_WORKER_TIMEOUT,
    MEDIA_WORKER_CANCELLED
} media_worker_result;

/* One serialized owner. Path pointers remain valid through destroy. */
media_worker *media_worker_create(void);
void media_worker_destroy(media_worker *worker);
const char *media_worker_exe_path(const media_worker *worker);
const char *media_worker_input_path(const media_worker *worker);
const char *media_worker_audio_path(const media_worker *worker);
const char *media_worker_avi_path(const media_worker *worker);
const char *media_worker_mp4_path(const media_worker *worker);
int media_worker_remove(const char *path); /* missing file is success */
int media_worker_clear_files(media_worker *worker); /* 0 success */
int media_worker_segments_left(media_worker *worker); /* 1 present, 0 empty, -1 error */

/* argv includes the owned executable path and --worker. The caller supplies
   input files before this call. Identical argv may reuse a persistent child.
   Deadline is absolute in now_sec() units; poll returns nonzero to cancel.
   The renderer's poll may synchronously encode finalized segments using a
   separate poll callback for encoder cancellation and an equal or earlier deadline. */
media_worker_result media_worker_render(media_worker *worker, const char *const argv[],
                                       unsigned seed, int persistent, double deadline,
                                       media_worker_poll_fn poll, void *ctx);
media_worker_result media_worker_encode(media_worker *worker, const char *ffmpeg,
                                       const char *avi_input, double deadline,
                                       media_worker_poll_fn poll, void *ctx);
