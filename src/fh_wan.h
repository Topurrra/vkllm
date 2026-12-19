#pragma once

#include "flashhead.h"

/* Native Wan 2.1 VAE used by FlashHead Pro.
   RGB and latent buffers are row-major channels-last:
     RGB:    [frames, 512, 512, 3], values in [-1, 1]
     latent: [ceil(frames / 4), 64, 64, 16], normalized posterior mean
   Encode accepts a causal clip length of 1 + 4*n frames (up to 33).
   Decode emits 1 + 4*(latent_frames - 1) RGB frames in [-1, 1]. */
int fh_wan_encode(FH *f, const float *rgb, int frames, float *latent);
/* Encode one portrait repeated across the full 33-frame reference clip. */
int fh_wan_reference(FH *f, const float *portrait, float *latent);
int fh_wan_decode(FH *f, const float *latent, float *rgb);

/* Shared Wan spatial self-attention operation, used by encoder/decoder middle blocks. */
int fh_wan_attention(FH *f, float *data, int frames, int side, int channels,
                     const char *base);
int fh_wan_normalize(FH *f, float *data, size_t rows, int channels,
                     const char *name, int ndim, int silu);
