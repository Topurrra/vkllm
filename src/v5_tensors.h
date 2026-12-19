/* VKLLM001 v5 named tensor directories. Families supply their exact
   schema and precision policy. Payload pointers borrow the caller's map. */
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int ndim, shape[6];
    size_t n;
    const void *data; /* F32 or F16 */
    int half;
} V5Tensor;

int v5_directory(const uint8_t *h, uint64_t size, const char family[4],
                 int count, uint64_t schema, int allow_mixed, V5Tensor *tensors);
int v5_directory_limit(const uint8_t *h,uint64_t size,const char family[4],
                       int count,uint64_t schema,int allow_mixed,V5Tensor *tensors,size_t max_elements);
const V5Tensor *v5_lookup(const uint8_t *h, const V5Tensor *tensors, int count, const char *name);
