/* Internal CPU backend declarations for Phase L0-L3 LUT kernels. */
#pragma once
#include "operations/public/lut_plan.h"

void lut_act_build_ref_ex(const float *x, int x_stride, int cols, int nt, int prec, int act_kind, LutActTable *dst);
void lut_act_build_ref(const float *x, int x_stride, int cols, int nt, int prec, LutActTable *dst);

#if defined(__x86_64__) || defined(_M_X64)
void lut_act_build_x86_ex(const float *x, int x_stride, int cols, int nt, int prec, int act_kind, LutActTable *dst);
void lut_act_build_x86(const float *x, int x_stride, int cols, int nt, int prec, LutActTable *dst);
void lut_dot_rows_x86(const QMat *W0, int64_t r0, int nrows,
                      const LutActTable *act, float *out, int out_stride);
void lut_dot_rows_compiled_x86(const QMat *W0, const LutTensorView *compiled, int64_t r0, int nrows,
                               const LutActTable *act, float *out, int out_stride);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
void lut_act_build_arm_ex(const float *x, int x_stride, int cols, int nt, int prec, int act_kind, LutActTable *dst);
void lut_act_build_arm(const float *x, int x_stride, int cols, int nt, int prec, LutActTable *dst);
void lut_dot_rows_arm(const QMat *W0, int64_t r0, int nrows,
                      const int8_t *xq, const float *xd, int x_cols,
                      const LutActTable *act, float *out, int out_stride);
void lut_dot_rows_compiled_arm(const QMat *W0, const LutTensorView *compiled, int64_t r0, int nrows,
                               const int8_t *xq, const float *xd, int x_cols,
                               const LutActTable *act, float *out, int out_stride);
#endif
