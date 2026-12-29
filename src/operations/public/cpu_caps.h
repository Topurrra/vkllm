/* Portable startup and capability queries. No architecture intrinsics. */
#pragma once
void kernels_init(void);
/* the instruction set the row kernel uses (e.g. "AVX2 + AVX-VNNI") */
const char *kernels_isa(void);
/* NULL if this CPU can run the kernels, else a message saying what is missing. */
const char *kernels_cpu_check(void);
#if defined(__x86_64__) || defined(_M_X64)
#ifndef VKLLM_EXPERIMENT_RP4_Q4_PREFILL8
#define VKLLM_EXPERIMENT_RP4_Q4_PREFILL8 1
#endif
#if VKLLM_EXPERIMENT_RP4_Q4_PREFILL8
int kernels_rp4_q4_prefill8_available(void); /* AVX2 / AVX-VNNI / AVX512-VNNI 8-token RP-Q4 prefill */
#endif
#endif
