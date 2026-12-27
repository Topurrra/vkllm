/* Image input: decodes a picture, cuts it into 16x16-pixel patches and runs the model's
   vision encoder (a ViT), producing one vector per 2x2 group of patches. Those vectors are
   put into the conversation in place of <|image_pad|> tokens. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "models/public/tensor_source.h"
#include "operations/public/matrix.h"

typedef struct Vision Vision;

/* NULL if the model file has no vision encoder. max_pixels limits the image size
   (bigger pictures are scaled down; each 32x32-pixel block becomes one token). */
Vision *vision_load(Model *m, int max_pixels);
void    vision_free(Vision *v);
/* Encodes an image from in-memory bytes (JPEG, PNG, BMP, GIF, ...). On success returns the
   number of tokens and sets *emb (malloc'ed, tokens x hidden floats) and (rows, cols).
   Returns -1 (with a message in err) on failure. */
int     vision_encode_memory(Vision *v, const uint8_t *data, size_t size, float **emb, int *rows, int *cols, char *err, int errcap);
/* Encodes an image file (JPEG, PNG, BMP, GIF, ...). On success returns the number of tokens
   and sets *emb (malloc'ed, tokens x hidden floats) and the token grid size (rows, cols).
   Returns -1 (with a message in err) on failure. */
int     vision_encode_file(Vision *v, const char *path, float **emb, int *rows, int *cols, char *err, int errcap);
/* Same, from patches already preprocessed exactly like the reference code
   (gh*gw rows of 3*2*16*16 values). Used by the tests. */
int     vision_encode_patches(Vision *v, const float *patches, int gh, int gw, float **emb);
