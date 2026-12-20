/* A host memory hint only, never a read dependency. */
#pragma once
#include <stddef.h>
/* ask the CPU to start loading n bytes at p into cache */
#if defined(_MSC_VER) && (defined(_M_ARM64) || defined(_M_ARM64EC))
#include <intrin.h>
static inline void prefetch_lines(const void *p, size_t n) { for (size_t o = 0; o < n; o += 64) __prefetch((const char *)p + o); }
#elif defined(_MSC_VER)
#include <xmmintrin.h>
static inline void prefetch_lines(const void *p, size_t n) { for (size_t o = 0; o < n; o += 64) _mm_prefetch((const char *)p + o, _MM_HINT_T0); }
#else
static inline void prefetch_lines(const void *p, size_t n) { for (size_t o = 0; o < n; o += 64) __builtin_prefetch((const char *)p + o, 0, 3); }
#endif
