/* The row kernel (dot products of quantized weight rows with 1-4 token rows), included by
   kernels_x86.c once per instruction set: VARIANT names it, ATTR is the function attribute
   that lets the compiler use the extra instructions, DPBUSD(acc, u8, s8) (if defined) is the
   VNNI multiply-add: acc += four u8 x s8 products per 32-bit lane, in one instruction. */
#define VCAT2(a, b) a##_##b
#define VCAT(a, b) VCAT2(a, b)
#define V(name) VCAT(name, VARIANT)

/* the 8 block sums of a group: unsigned weights (<= 15) x int8 activations */
FORCE_INLINE ATTR __m256i V(gsum_u)(const __m256i w[8], const int8_t *y) {
    const __m256i *Y = (const __m256i *)y;
#define L(r) _mm256_loadu_si256(Y + r)
#ifdef DPBUSD
    __m256i z = _mm256_setzero_si256();   /* two chains of 4, for the instruction's latency */
    __m256i s0 = DPBUSD(DPBUSD(DPBUSD(DPBUSD(z, w[0], L(0)), w[2], L(2)), w[4], L(4)), w[6], L(6));
    __m256i s1 = DPBUSD(DPBUSD(DPBUSD(DPBUSD(z, w[1], L(1)), w[3], L(3)), w[5], L(5)), w[7], L(7));
    return _mm256_add_epi32(s0, s1);
#else
    /* the pair sums of maddubs stay within 8 * 2 * 15 * 127 = 30480: added as int16, widened once */
#define M(r) _mm256_maddubs_epi16(w[r], L(r))
    __m256i s = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(M(0), M(1)), _mm256_add_epi16(M(2), M(3))),
                                 _mm256_add_epi16(_mm256_add_epi16(M(4), M(5)), _mm256_add_epi16(M(6), M(7))));
#undef M
    return _mm256_madd_epi16(s, _mm256_set1_epi16(1));
#endif
}
/* signed weights (Q8): |w| * (y with the sign of w) */
FORCE_INLINE ATTR __m256i V(gsum_s)(const __m256i w[8], const int8_t *y) {
    const __m256i *Y = (const __m256i *)y;
#define A(r) _mm256_sign_epi8(w[r], w[r])
#define S(r) _mm256_sign_epi8(L(r), w[r])
#ifdef DPBUSD
    __m256i z = _mm256_setzero_si256();
    __m256i s0 = DPBUSD(DPBUSD(DPBUSD(DPBUSD(z, A(0), S(0)), A(2), S(2)), A(4), S(4)), A(6), S(6));
    __m256i s1 = DPBUSD(DPBUSD(DPBUSD(DPBUSD(z, A(1), S(1)), A(3), S(3)), A(5), S(5)), A(7), S(7));
    return _mm256_add_epi32(s0, s1);
#else
    /* these pair sums can reach 32512, so each is widened before adding */
    const __m256i ones = _mm256_set1_epi16(1);
#define M(r) _mm256_madd_epi16(_mm256_maddubs_epi16(A(r), S(r)), ones)
    return _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(M(0), M(1)), _mm256_add_epi32(M(2), M(3))),
                            _mm256_add_epi32(_mm256_add_epi32(M(4), M(5)), _mm256_add_epi32(M(6), M(7))));
#undef M
#endif
#undef A
#undef S
}
#undef L

/* Q3 (mode 3) and Q2A (mode 4) rows: [dsc, dmn][sc8][mn8][groups]; value = dsc*sc8*q - dmn*mn8, so per block
   xd * (dsc*sc8 * sum(q x) - dmn*mn8 * sum(x)), the block sums of x being the second half of xd */
FORCE_INLINE ATTR void V(dot_asym)(const uint8_t *row, int nb, const int8_t *xq, const float *xd, int cols, float *res, const int mode, const int NT) {
    const __m256 vd = _mm256_set1_ps(f16_to_f32(((const uint16_t *)row)[0])), vm = _mm256_set1_ps(f16_to_f32(((const uint16_t *)row)[1]));
    const uint8_t *sc8 = row + 4, *mn8 = row + 4 + nb, *q = row + 4 + 2 * nb;
    const size_t xr = XD_ROW(nb), G = mode == 3 ? 96 : 64;
    __m256 acc[4];
    for (int t = 0; t < NT; t++) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b + 8 <= nb; b += 8) {
        __m256i w[8];
        if (mode == 3) group_q3(q + (size_t)(b >> 3) * G, w); else group_q2(q + (size_t)(b >> 3) * G, w);
        __m256 dw = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(sc8 + b)))));
        __m256 mw = _mm256_mul_ps(vm, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(mn8 + b)))));
        for (int t = 0; t < NT; t++) {
            const int8_t *y = xq + (size_t)t * cols + (size_t)b * QBLOCK;
            const float *dx = xd + t * xr + b;
            __m256 v = _mm256_fnmadd_ps(mw, _mm256_loadu_ps(dx + nb), _mm256_mul_ps(dw, _mm256_cvtepi32_ps(V(gsum_u)(w, y))));
            acc[t] = _mm256_fmadd_ps(v, _mm256_loadu_ps(dx), acc[t]);
        }
    }
    for (int t = 0; t < NT; t++) res[t] = hsum256(acc[t]);
}

/* WT_TQ2 (mode 10, I2_S-style VNNI/AVX2): [f32 row_d][f16 sc[nb]][u8 q[nb*8]]. */
FORCE_INLINE ATTR void V(dot_tq2)(const uint8_t *row, int nb, const int8_t *xq, const float *xd, int cols, float *res, const int NT) {
    float row_d;
    memcpy(&row_d, row, 4u);
    const uint16_t *sc = (const uint16_t *)(row + 4u);
    const uint8_t *q = row + 4u + (size_t)nb * 2u;
    const size_t xr = XD_ROW(nb);
    const int nb8 = nb & ~7;
    __m256 acc[4];
    for (int t = 0; t < NT; t++) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb8; b += 8) {
        __m256i w[8];
        group_tq2(q + (size_t)b * 8u, w);
        __m256 dw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sc + b)));
        for (int t = 0; t < NT; t++) {
            const int8_t *y = xq + (size_t)t * cols + (size_t)b * QBLOCK;
            const float *dx = xd + t * xr + b;
            __m256 v = _mm256_sub_ps(_mm256_cvtepi32_ps(V(gsum_u)(w, y)), _mm256_loadu_ps(dx + nb));
            acc[t] = _mm256_fmadd_ps(v, _mm256_mul_ps(dw, _mm256_loadu_ps(dx)), acc[t]);
        }
    }
    float r[4];
    for (int t = 0; t < NT; t++) r[t] = hsum256(acc[t]);
    for (int b = nb8; b < nb; b++) {
        __m256i w = unpack_tq2(q + (size_t)b * 8u);
        float dw = f16_to_f32(sc[b]);
        for (int t = 0; t < NT; t++) {
            __m256i p = dot_i8_block(w, _mm256_loadu_si256((const __m256i *)(xq + (size_t)t * cols + (size_t)b * QBLOCK)));
            r[t] += dw * xd[t * xr + b] * (float)hsum_epi32(p);
        }
    }
    for (int t = 0; t < NT; t++) res[t] = row_d * r[t];
}

/* NT token rows (1..4) at once: each group of weights is put in order once and used NT times. */
FORCE_INLINE ATTR void V(dot_g)(const uint8_t *row, int nb, const int8_t *xq, const float *xd, int cols, float *res, const int mode, const int NT) {
    if (mode == 3 || mode == 4) { V(dot_asym)(row, nb, xq, xd, cols, res, mode, NT); return; }
    if (mode == KQ_TQ2) { V(dot_tq2)(row, nb, xq, xd, cols, res, NT); return; }
    const int sgn = mode == 0 || mode == 5 || mode == 6;   /* signed weights (Q8, IQ4_NL, KF4); the others are unsigned with an offset */
    const uint16_t *sc = (const uint16_t *)row;
    const uint8_t *q = row + (size_t)nb * 2;
    const size_t xr = XD_ROW(nb);
    const int nb8 = nb & ~7;
    const __m256 off = _mm256_set1_ps(mode == 1 ? 8.0f : 2.0f);   /* unsigned weights: value + off */
    __m256 acc[4];
    for (int t = 0; t < NT; t++) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb8; b += 8) {
        __m256i w[8];
        if (mode == 1) group_q4(q + (size_t)b * 16, w);
        else if (mode == 2) group_q2(q + (size_t)b * 8, w);
        else if (mode == 5) group_iq4nl(q + (size_t)b * 16, w);
        else if (mode == 6) group_kf4(q + (size_t)b * 16, w);
        else group_q8(q + (size_t)b * QBLOCK, w);
        __m256 dw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sc + b)));
        for (int t = 0; t < NT; t++) {
            const int8_t *y = xq + (size_t)t * cols + (size_t)b * QBLOCK;
            const float *dx = xd + t * xr + b;
            __m256 v = _mm256_cvtepi32_ps(sgn ? V(gsum_s)(w, y) : V(gsum_u)(w, y));
            if (!sgn) v = _mm256_fnmadd_ps(off, _mm256_loadu_ps(dx + nb), v);
            acc[t] = _mm256_fmadd_ps(v, _mm256_mul_ps(dw, _mm256_loadu_ps(dx)), acc[t]);
        }
    }
    float r[4];
    for (int t = 0; t < NT; t++) r[t] = hsum256(acc[t]);
    for (int b = nb8; b < nb; b++) {   /* after the last whole group: plain order, signed weights */
        __m256i w = load_w(q, b, mode);
        float dw = f16_to_f32(sc[b]);
        for (int t = 0; t < NT; t++) {
            __m256i p = dot_i8_block(w, _mm256_loadu_si256((const __m256i *)(xq + (size_t)t * cols + (size_t)b * QBLOCK)));
            r[t] += dw * xd[t * xr + b] * (float)hsum_epi32(p);
        }
    }
    for (int t = 0; t < NT; t++) res[t] = r[t];
}

static ATTR void V(kq_dot)(const uint8_t *row, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode) {
    /* the mode and the row count are constants inside each call: every case gets its own loop */
#define KQ_MODE(M) \
    switch (nt) { \
    case 1: V(dot_g)(row, nb, xq, xd, cols, res, M, 1); break; \
    case 2: V(dot_g)(row, nb, xq, xd, cols, res, M, 2); break; \
    case 3: V(dot_g)(row, nb, xq, xd, cols, res, M, 3); break; \
    default: V(dot_g)(row, nb, xq, xd, cols, res, M, 4); break; \
    }
    if (mode == 1) { KQ_MODE(1) } else if (mode == 2) { KQ_MODE(2) } else if (mode == 3) { KQ_MODE(3) } else if (mode == 4) { KQ_MODE(4) } else if (mode == 5) { KQ_MODE(5) } else if (mode == 6) { KQ_MODE(6) } else if (mode == KQ_TQ2) { KQ_MODE(KQ_TQ2) } else { KQ_MODE(0) }
#undef KQ_MODE
}

/* The 4-row versions of the group sums: a half-group is the 4 vectors 2i+h (i = 0..3) for
   one h, so 4 activation vectors + 4 weight vectors fit in registers together with the
   accumulators, and each xq block is loaded once per (half-group, token row) and used for
   all 4 weight rows. The two halves of the group act on disjoint weight bytes. */
FORCE_INLINE ATTR __m256i V(gsum4_u)(const __m256i w[4], const __m256i Y[4]) {
#ifdef DPBUSD
    __m256i z = _mm256_setzero_si256();
    __m256i s0 = DPBUSD(DPBUSD(z, w[0], Y[0]), w[2], Y[2]);
    __m256i s1 = DPBUSD(DPBUSD(z, w[1], Y[1]), w[3], Y[3]);
    return _mm256_add_epi32(s0, s1);
#else
    /* the pair sums of 4 maddubs stay within 4 * 2 * 15 * 127 = 15240: added as int16 */
#define M(r) _mm256_maddubs_epi16(w[r], Y[r])
    __m256i s = _mm256_add_epi16(_mm256_add_epi16(M(0), M(1)), _mm256_add_epi16(M(2), M(3)));
#undef M
    return _mm256_madd_epi16(s, _mm256_set1_epi16(1));
#endif
}
/* signed weights (Q8, IQ4_NL, KF4): |w| * (y with the sign of w) */
FORCE_INLINE ATTR __m256i V(gsum4_s)(const __m256i w[4], const __m256i Y[4]) {
#define A(r) _mm256_sign_epi8(w[r], w[r])
#define S(r) _mm256_sign_epi8(Y[r], w[r])
#ifdef DPBUSD
    __m256i z = _mm256_setzero_si256();
    __m256i s0 = DPBUSD(DPBUSD(z, A(0), S(0)), A(2), S(2));
    __m256i s1 = DPBUSD(DPBUSD(z, A(1), S(1)), A(3), S(3));
    return _mm256_add_epi32(s0, s1);
#else
    /* these pair sums can reach 32512, so each is widened before adding */
    const __m256i ones = _mm256_set1_epi16(1);
#define M(r) _mm256_madd_epi16(_mm256_maddubs_epi16(A(r), S(r)), ones)
    return _mm256_add_epi32(_mm256_add_epi32(M(0), M(1)), _mm256_add_epi32(M(2), M(3)));
#undef M
#endif
#undef A
#undef S
}

/* 4 WT_TQ2 weight rows x NT token rows (I2_S-style VNNI/AVX2 prefill & baseline). */
FORCE_INLINE ATTR void V(dot_tq2_4)(const uint8_t *row, size_t row_bytes, int nb, const int8_t *xq, const float *xd, int cols, float *res, const int NT) {
    const size_t xr = XD_ROW(nb);
    const int nb8 = nb & ~7;
    float row_d[4];
    for (int i = 0; i < 4; i++) memcpy(&row_d[i], row + (size_t)i * row_bytes, 4u);
    __m256 acc[16];
    for (int i = 0; i < 4 * NT; i++) acc[i] = _mm256_setzero_ps();
    for (int b = 0; b < nb8; b += 8) {
        for (int i = 0; i < 4; i++) {
            const uint8_t *ri = row + (size_t)i * row_bytes;
            const uint16_t *sc = (const uint16_t *)(ri + 4u);
            const uint8_t *qi = ri + 4u + (size_t)nb * 2u;
            __m256i w[8];
            group_tq2(qi + (size_t)b * 8u, w);
            __m256 dw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sc + b)));
            for (int t = 0; t < NT; t++) {
                const int8_t *y = xq + (size_t)t * cols + (size_t)b * QBLOCK;
                const float *dx = xd + t * xr + b;
                __m256 v = _mm256_sub_ps(_mm256_cvtepi32_ps(V(gsum_u)(w, y)), _mm256_loadu_ps(dx + nb));
                acc[i * NT + t] = _mm256_fmadd_ps(_mm256_mul_ps(dw, _mm256_loadu_ps(dx)), v, acc[i * NT + t]);
            }
        }
    }
    float ac[16];
    for (int t = 0; t < NT; t++)
        for (int i = 0; i < 4; i++) ac[i * NT + t] = hsum256(acc[i * NT + t]);
    for (int b = nb8; b < nb; b++) {
        for (int i = 0; i < 4; i++) {
            const uint8_t *ri = row + (size_t)i * row_bytes;
            const uint16_t *sc = (const uint16_t *)(ri + 4u);
            const uint8_t *qi = ri + 4u + (size_t)nb * 2u;
            __m256i w = unpack_tq2(qi + (size_t)b * 8u);
            float dw = f16_to_f32(sc[b]);
            for (int t = 0; t < NT; t++) {
                __m256i p = dot_i8_block(w, _mm256_loadu_si256((const __m256i *)(xq + (size_t)t * cols + (size_t)b * QBLOCK)));
                ac[i * NT + t] += dw * xd[t * xr + b] * (float)hsum_epi32(p);
            }
        }
    }
    for (int t = 0; t < NT; t++)
        for (int i = 0; i < 4; i++) res[i * NT + t] = row_d[i] * ac[i * NT + t];
}

/* 4 weight rows (row_bytes apart) x NT token rows (1..4) at once, for the shared-block
   types (Q8 / Q4 / IQ4_NL / KF4; the repacked copies stream one pointer through dot_rp4 below).
   Each weight row's 8-block group is unpacked ONCE and reused across all NT tokens. */
FORCE_INLINE ATTR void V(dot_g4)(const uint8_t *row, size_t row_bytes, int nb, const int8_t *xq, const float *xd, int cols, float *res, const int mode, const int NT) {
    if (mode == KQ_TQ2) { V(dot_tq2_4)(row, row_bytes, nb, xq, xd, cols, res, NT); return; }
    const int sgn = mode == 0 || mode == 5 || mode == 6;
    const size_t xr = XD_ROW(nb);
    const int nb8 = nb & ~7;
    const __m256 off = _mm256_set1_ps(mode == 1 ? 8.0f : 2.0f);
    __m256 acc[16];
    for (int i = 0; i < 4 * NT; i++) acc[i] = _mm256_setzero_ps();
    for (int b = 0; b < nb8; b += 8) {
        for (int i = 0; i < 4; i++) {
            const uint8_t *ri = row + i * row_bytes, *qi = ri + (size_t)nb * 2;
            __m256i w[8];
            if (mode == 1) {
                group_q4(qi + (size_t)b * 16, w);
            } else if (mode == 5) {
                group_iq4nl(qi + (size_t)b * 16, w);
            } else if (mode == 6) {
                group_kf4(qi + (size_t)b * 16, w);
            } else {
                group_q8(qi + (size_t)b * QBLOCK, w);
            }
            __m256 dw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)((const uint16_t *)ri + b)));
            for (int t = 0; t < NT; t++) {
                const int8_t *y = xq + (size_t)t * cols + (size_t)b * QBLOCK;
                const float *dx = xd + t * xr + b;
                __m256 v = _mm256_cvtepi32_ps(sgn ? V(gsum_s)(w, y) : V(gsum_u)(w, y));
                if (!sgn) v = _mm256_fnmadd_ps(off, _mm256_loadu_ps(dx + nb), v);
                acc[i * NT + t] = _mm256_fmadd_ps(_mm256_mul_ps(dw, _mm256_loadu_ps(dx)), v, acc[i * NT + t]);
            }
        }
    }
    float ac[16];
    for (int t = 0; t < NT; t++)
        for (int i = 0; i < 4; i++) ac[i * NT + t] = hsum256(acc[i * NT + t]);
    for (int b = nb8; b < nb; b++) {   /* blocks after the last whole group: plain order (never reached for repacked) */
        for (int i = 0; i < 4; i++) {
            const uint8_t *ri = row + i * row_bytes;
            __m256i w = load_w(ri + (size_t)nb * 2, b, mode);
            float dw = f16_to_f32(((const uint16_t *)ri)[b]);
            for (int t = 0; t < NT; t++) {
                __m256i p = dot_i8_block(w, _mm256_loadu_si256((const __m256i *)(xq + (size_t)t * cols + (size_t)b * QBLOCK)));
                ac[i * NT + t] += dw * xd[t * xr + b] * (float)hsum_epi32(p);
            }
        }
    }
    for (int t = 0; t < NT; t++)
        for (int i = 0; i < 4; i++) res[i * NT + t] = ac[i * NT + t];
}

/* Q3 (mode 3) / Q2A (mode 4): the 4-row version of dot_asym: 4 weight rows (row_bytes apart) x
   NT token rows, groups in the two half-groups of dot_g4 so the activation vectors stay in
   registers across the 4 weight rows. Each row's per-block scale x minimum terms take its two
   half-group sums the way dot_asym takes the full group, so per block (and per output)
   xdb * (dsc * sc8 * sum(q x) - dmn * mn8 * sum(x)) comes out within a float reassociation of
   the single-row kernel (hsum products per half instead of per-lane fmadd). */
/* 2-row subtile for Q3/Q2A when NT >= 2: cuts live accumulators from 4*NT (8..16 YMMs)
   to 2*NT (4..8 YMMs), eliminating stack spills during MTP/DFlash verification while
   keeping every per-row reduction bit-identical to dot_asym4. */
#if defined(_MSC_VER)
#define ASYM_NOINLINE __declspec(noinline)
#else
#define ASYM_NOINLINE __attribute__((noinline))
#endif
static ATTR ASYM_NOINLINE void V(dot_asym_pair)(const uint8_t *row, size_t row_bytes, int nb,
                                                const int8_t *xq, const float *xd, int cols,
                                                float *res, const int mode, const int NT) {
    const size_t xr = XD_ROW(nb), G = mode == 3 ? 96 : 64;
    __m256 acc[8];
    for (int i = 0; i < 2 * NT; i++) acc[i] = _mm256_setzero_ps();
    for (int b = 0; b + 8 <= nb; b += 8) {
        for (int i = 0; i < 2; i++) {
            const uint8_t *ri = row + i * row_bytes;
            __m256i w[8];
            if (mode == 3) group_q3(ri + 4 + (size_t)2 * nb + (size_t)(b >> 3) * G, w);
            else group_q2(ri + 4 + (size_t)2 * nb + (size_t)(b >> 3) * G, w);
            __m256 dw = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32(((const uint16_t *)ri)[0])),
                                      _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ri + 4 + b)))));
            __m256 mw = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32(((const uint16_t *)ri)[1])),
                                      _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ri + 4 + nb + b)))));
            for (int t = 0; t < NT; t++) {
                const int8_t *y = xq + (size_t)t * cols + (size_t)b * QBLOCK;
                const float *dx = xd + t * xr + b;
                __m256 v = _mm256_fnmadd_ps(mw, _mm256_loadu_ps(dx + nb), _mm256_mul_ps(dw, _mm256_cvtepi32_ps(V(gsum_u)(w, y))));
                acc[i * NT + t] = _mm256_fmadd_ps(v, _mm256_loadu_ps(dx), acc[i * NT + t]);
            }
        }
    }
    for (int t = 0; t < NT; t++)
        for (int i = 0; i < 2; i++) res[i * NT + t] = hsum256(acc[i * NT + t]);
}
#undef ASYM_NOINLINE

FORCE_INLINE ATTR void V(dot_asym4)(const uint8_t *row, size_t row_bytes, int nb, const int8_t *xq, const float *xd, int cols, float *res, const int mode, const int NT) {
    if (NT >= 2) {
        V(dot_asym_pair)(row, row_bytes, nb, xq, xd, cols, res, mode, NT);
        V(dot_asym_pair)(row + 2 * row_bytes, row_bytes, nb, xq, xd, cols, res + 2 * NT, mode, NT);
        return;
    }
    const size_t G = mode == 3 ? 96 : 64;
    __m256 acc[4];
    for (int i = 0; i < 4; i++) acc[i] = _mm256_setzero_ps();
    for (int b = 0; b + 8 <= nb; b += 8) {
        for (int i = 0; i < 4; i++) {
            const uint8_t *ri = row + i * row_bytes;
            __m256i w[8];
            if (mode == 3) group_q3(ri + 4 + (size_t)2 * nb + (size_t)(b >> 3) * G, w);
            else group_q2(ri + 4 + (size_t)2 * nb + (size_t)(b >> 3) * G, w);
            __m256 dw = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32(((const uint16_t *)ri)[0])),
                                      _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ri + 4 + b)))));
            __m256 mw = _mm256_mul_ps(_mm256_set1_ps(f16_to_f32(((const uint16_t *)ri)[1])),
                                      _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ri + 4 + nb + b)))));
            const int8_t *y = xq + (size_t)b * QBLOCK;
            const float *dx = xd + b;
            __m256 v = _mm256_fnmadd_ps(mw, _mm256_loadu_ps(dx + nb), _mm256_mul_ps(dw, _mm256_cvtepi32_ps(V(gsum_u)(w, y))));
            acc[i] = _mm256_fmadd_ps(v, _mm256_loadu_ps(dx), acc[i]);
        }
    }
    for (int i = 0; i < 4; i++) res[i] = hsum256(acc[i]);
}

/* the mode and the row count are constants inside each call: every case gets its own loop */
static ATTR void V(kq_dot_asym4)(const uint8_t *row, size_t row_bytes, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode) {
#define KQ_MODE4(M) \
    switch (nt) { \
    case 1: V(dot_asym4)(row, row_bytes, nb, xq, xd, cols, res, M, 1); break; \
    case 2: V(dot_asym4)(row, row_bytes, nb, xq, xd, cols, res, M, 2); break; \
    case 3: V(dot_asym4)(row, row_bytes, nb, xq, xd, cols, res, M, 3); break; \
    default: V(dot_asym4)(row, row_bytes, nb, xq, xd, cols, res, M, 4); break; \
    }
    if (mode == 3) { KQ_MODE4(3) } else { KQ_MODE4(4) }
#undef KQ_MODE4
}


/* the mode and the row count are constants inside each call: every case gets its own loop */
static ATTR void V(kq_dot4)(const uint8_t *row, size_t row_bytes, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode) {
#define KQ_MODE4(M) \
    switch (nt) { \
    case 1: V(dot_g4)(row, row_bytes, nb, xq, xd, cols, res, M, 1); break; \
    case 2: V(dot_g4)(row, row_bytes, nb, xq, xd, cols, res, M, 2); break; \
    case 3: V(dot_g4)(row, row_bytes, nb, xq, xd, cols, res, M, 3); break; \
    default: V(dot_g4)(row, row_bytes, nb, xq, xd, cols, res, M, 4); break; \
    }
    if (mode == 0) { KQ_MODE4(0) } else if (mode == 1) { KQ_MODE4(1) } else if (mode == 5) { KQ_MODE4(5) } else if (mode == KQ_TQ2) { KQ_MODE4(KQ_TQ2) } else { KQ_MODE4(6) }
#undef KQ_MODE4
}

/* Task 4.7.1: one repacked block of 4 rows x whole groups, streamed through ONE pointer. Per
   8-block group a cell holds [row0..row3 f16 block scales (4 x 16 B = 64 B)][row0..row3 weight
   bytes (wbr per row: 256 B Q8 / 128 B compact Q4-KF4)]; the cells sit contiguously, so p
   advances 64 + 4*wbr per group and the 4 rows come from fixed offsets of the SAME cell - no
   per-row stride, one contiguous run per core (no power-of-2 cache-set aliasing between 4 row
   pointers). The cell bytes are the Task 4.6.3 transposition (same bytes, same order per row;
   Q4/KF4 stay 4-bit compact, KF4 mapped through KF4_VALUES nibble-wise, which is independent of
   each row's place in the cell), so every w[] vector - and thus every float - is bit-identical
   to the per-row repack and to `repack = off`. */
FORCE_INLINE ATTR void V(dot_rp4)(const uint8_t *p, int nb, const int8_t *xq, const float *xd, int cols, float *res, const int mode, const int NT) {
    const int q8 = mode == KQ_RPQ8, kf = mode == KQ_RPKF4;   /* the mode is a constant in each call: these fold away */
    const int sgn = q8 || kf;
    const size_t xr = XD_ROW(nb);
    const __m256 off = _mm256_set1_ps(mode == KQ_RPQ4 ? 8.0f : 2.0f);
    const int wbr = q8 ? 256 : 128;   /* weight bytes of one row of one cell */
    __m256 acc[16];
    for (int i = 0; i < 4 * NT; i++) acc[i] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b += 8) {   /* nb % 8 == 0: the repack cols%256 gate */
        for (int i = 0; i < 4; i++) {
            __m256i w[8];
            if (q8) {
                const uint8_t *q = p + 64 + (size_t)i * wbr;
                for (int j = 0; j < 8; j++) w[j] = _mm256_loadu_si256((const __m256i *)(q + (size_t)j * 32));
            } else {
                const __m256i m4 = _mm256_set1_epi8(0x0F);
                const uint8_t *q = p + 64 + (size_t)i * wbr;
                for (int j = 0; j < 4; j++) {
                    __m256i u = _mm256_loadu_si256((const __m256i *)(q + (size_t)j * 32));
                    w[2 * j]     = _mm256_and_si256(u, m4);
                    w[2 * j + 1] = _mm256_and_si256(_mm256_srli_epi16(u, 4), m4);
                }
                if (kf) {
                    const __m256i lut = kf4_table();
                    for (int j = 0; j < 8; j++) w[j] = _mm256_shuffle_epi8(lut, w[j]);
                }
            }
            __m256 dw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p + (size_t)i * 16)));
            for (int t = 0; t < NT; t++) {
                const int8_t *y = xq + (size_t)t * cols + (size_t)b * QBLOCK;
                const float *dx = xd + t * xr + b;
                __m256 v = _mm256_cvtepi32_ps(sgn ? V(gsum_s)(w, y) : V(gsum_u)(w, y));
                if (!sgn) v = _mm256_fnmadd_ps(off, _mm256_loadu_ps(dx + nb), v);
                acc[i * NT + t] = _mm256_fmadd_ps(_mm256_mul_ps(dw, _mm256_loadu_ps(dx)), v, acc[i * NT + t]);
            }
        }
        p += 64 + 4 * wbr;   /* next cell: the 4 rows' scales, then the 4 rows' weights */
    }
    for (int t = 0; t < NT; t++)
        for (int i = 0; i < 4; i++) res[i * NT + t] = hsum256(acc[i * NT + t]);
}

#if !defined(DPBUSD) && VKLLM_EXPERIMENT_RP4_Q4_NT1
/* Keep the four accumulators, but consume each activation pair across
   all four rows before advancing. A row needs only one packed weight
   register instead of a live eight-vector nibble expansion. */
FORCE_INLINE void V(dot_rp4_q4_nt1)(const uint8_t *p, int nb, const int8_t *xq,
                                    const float *xd, float *res) {
    const __m256i mask = _mm256_set1_epi8(15);
    const __m256 bias = _mm256_set1_ps(8.0f);
    __m256 acc[4];
    for (int i = 0; i < 4; ++i) acc[i] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b += 8, p += 64 + 4 * 128) {
        const int8_t *y = xq + (size_t)b * QBLOCK;
        __m256i sum[4];
        for (int i = 0; i < 4; ++i) sum[i] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            __m256i a = _mm256_loadu_si256((const __m256i *)(y + 64*j));
            __m256i z = _mm256_loadu_si256((const __m256i *)(y + 64*j + 32));
            for (int i = 0; i < 4; ++i) {
                __m256i q = _mm256_loadu_si256((const __m256i *)(p + 64 + 128*i + 32*j));
                __m256i lo = _mm256_maddubs_epi16(_mm256_and_si256(q, mask), a);
                __m256i hi = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q,4), mask), z);
                /* 8 * 2 * 15 * 128 <= INT16_MAX. Widen once, as in gsum_u. */
                sum[i] = _mm256_add_epi16(sum[i], _mm256_add_epi16(lo, hi));
            }
        }
        for (int i = 0; i < 4; ++i) {
            __m256 dw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p + 16*i)));
            __m256 v = _mm256_cvtepi32_ps(_mm256_madd_epi16(sum[i], _mm256_set1_epi16(1)));
            v = _mm256_fnmadd_ps(bias, _mm256_loadu_ps(xd + nb + b), v);
            acc[i] = _mm256_fmadd_ps(_mm256_mul_ps(dw, _mm256_loadu_ps(xd + b)), v, acc[i]);
        }
    }
    for (int i = 0; i < 4; ++i) res[i] = hsum256(acc[i]);
}
#endif

/* Task 4.11.3d: baseline AVX2 only. Compute a two-output-row subtile of
   the original four-row cells, then make a second pass for the other two
   rows. Reduces live accumulators from 4*NT to 2*NT; reloads activations
   and may revisit the same scale cacheline, but reads each row's weight
   bytes only once. No change to Q4 layout, nibble unpack, sums or FMA order. */
#if !defined(DPBUSD) && (VKLLM_EXPERIMENT_RP4_Q4_NT2 || VKLLM_EXPERIMENT_RP4_Q4_NT3 || VKLLM_EXPERIMENT_RP4_Q4_NT4)
FORCE_INLINE void V(dot_rp4_q4_pair)(const uint8_t *p, int nb, const int8_t *xq,
                                    const float *xd, int cols, float *res,
                                    int r0, const int NT) {
    const size_t xr = XD_ROW(nb);
    const __m256 off = _mm256_set1_ps(8.0f);
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc[8];   /* at most two output rows times four prompt rows */
    for (int j = 0; j < 2 * NT; j++) acc[j] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b += 8, p += 576) {
        for (int i = 0; i < 2; i++) {
            int r = r0 + i;
            const uint8_t *q = p + 64 + (size_t)r * 128;
            __m256i w[8];
            for (int j = 0; j < 4; j++) {
                __m256i u = _mm256_loadu_si256((const __m256i *)(q + (size_t)j * 32));
                w[2*j] = _mm256_and_si256(u, m4);
                w[2*j + 1] = _mm256_and_si256(_mm256_srli_epi16(u, 4), m4);
            }
            __m256 dw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p + (size_t)r * 16)));
            for (int t = 0; t < NT; t++) {
                const int8_t *y = xq + (size_t)t * cols + (size_t)b * QBLOCK;
                const float *dx = xd + (size_t)t * xr + b;
                __m256 v = _mm256_cvtepi32_ps(V(gsum_u)(w, y));
                v = _mm256_fnmadd_ps(off, _mm256_loadu_ps(dx + nb), v);
                acc[i*NT + t] = _mm256_fmadd_ps(_mm256_mul_ps(dw, _mm256_loadu_ps(dx)), v, acc[i*NT + t]);
            }
        }
    }
    for (int i = 0; i < 2; i++)
        for (int t = 0; t < NT; t++) res[i*NT + t] = hsum256(acc[i*NT + t]);
}

#if defined(_MSC_VER)
#define KQ_NOINLINE __declspec(noinline)
#else
#define KQ_NOINLINE __attribute__((noinline))
#endif
/* Keep a named, independently disassemblable subtile and prevent the two
   passes from being fused back into a four-row register-pressure problem. */
#define KQ_PAIR(NT) \
static KQ_NOINLINE void V(dot_rp4_q4_pair_nt##NT)(const uint8_t *p, int nb, \
    const int8_t *xq, const float *xd, int cols, float *res, int r0) { \
    V(dot_rp4_q4_pair)(p, nb, xq, xd, cols, res, r0, NT); \
}
#if VKLLM_EXPERIMENT_RP4_Q4_NT2
KQ_PAIR(2)
#endif
#if VKLLM_EXPERIMENT_RP4_Q4_NT3
KQ_PAIR(3)
#endif
#if VKLLM_EXPERIMENT_RP4_Q4_NT4
KQ_PAIR(4)
#endif
#undef KQ_PAIR
#undef KQ_NOINLINE
#endif

#if KERNEL_RP4_Q4_PREFILL8
/* Width-eight W4A8 projection across AVX2, AVX-VNNI, and AVX512-VNNI: consume an
   eight-token tile while one output row's packed nibbles/scales are live. Each row
   loads/unpacks its weights once instead of twice for two legacy NT=4 calls while
   keeping group order, affine offset, FMA and horizontal reduction bit-exact with dot_rp4. */
#if defined(_MSC_VER)
#define RP8_NOINLINE __declspec(noinline)
#else
#define RP8_NOINLINE __attribute__((noinline))
#endif
static ATTR RP8_NOINLINE void V(dot_rp4_q4_one8)(const uint8_t *p, int nb, const int8_t *xq,
                                                 const float *xd, int cols, float *out, int r) {
    const size_t xr = XD_ROW(nb);
    const __m256 off = _mm256_set1_ps(8.0f);
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc[8];
    for (int t = 0; t < 8; t++) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b += 8, p += 576) {
        const uint8_t *q = p + 64 + (size_t)r * 128;
        __m256i w[8];
        for (int j = 0; j < 4; j++) {
            __m256i u = _mm256_loadu_si256((const __m256i *)(q + 32 * j));
            w[2 * j] = _mm256_and_si256(u, m4);
            w[2 * j + 1] = _mm256_and_si256(_mm256_srli_epi16(u, 4), m4);
        }
        __m256 dw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p + (size_t)r * 16)));
        for (int t = 0; t < 8; t++) {
            const int8_t *y = xq + (size_t)t * cols + (size_t)b * QBLOCK;
            const float *dx = xd + t * xr + b;
            __m256 v = _mm256_cvtepi32_ps(V(gsum_u)(w, y));
            v = _mm256_fnmadd_ps(off, _mm256_loadu_ps(dx + nb), v);
            acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(dw, _mm256_loadu_ps(dx)), v, acc[t]);
        }
    }
    for (int t = 0; t < 8; t++) out[t] = hsum256(acc[t]);
}
#undef RP8_NOINLINE

ATTR void V(kq_rp4_q4_prefill8)(const uint8_t *row, int nb, const int8_t *xq,
                                const float *xd, int cols, float *out) {
    for (int r = 0; r < 4; r++) V(dot_rp4_q4_one8)(row, nb, xq, xd, cols, out + 8 * r, r);
}
#endif

/* the mode and the row count are constants inside each call: every case gets its own loop */
static ATTR void V(kq_rp4)(const uint8_t *row, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode) {
#if !defined(DPBUSD) && VKLLM_EXPERIMENT_RP4_Q4_NT1
    if (mode == KQ_RPQ4 && nt == 1) {
        V(dot_rp4_q4_nt1)(row, nb, xq, xd, res);
        return;
    }
#endif
    /* Numeric compile-time selectors, independent and off when undefined/0. */
#if !defined(DPBUSD) && VKLLM_EXPERIMENT_RP4_Q4_NT2
    if (mode == KQ_RPQ4 && nt == 2) {
        V(dot_rp4_q4_pair_nt2)(row, nb, xq, xd, cols, res, 0);
        V(dot_rp4_q4_pair_nt2)(row, nb, xq, xd, cols, res + 4, 2);
        return;
    }
#endif
#if !defined(DPBUSD) && VKLLM_EXPERIMENT_RP4_Q4_NT3
    if (mode == KQ_RPQ4 && nt == 3) {
        V(dot_rp4_q4_pair_nt3)(row, nb, xq, xd, cols, res, 0);
        V(dot_rp4_q4_pair_nt3)(row, nb, xq, xd, cols, res + 6, 2);
        return;
    }
#endif
#if !defined(DPBUSD) && VKLLM_EXPERIMENT_RP4_Q4_NT4
    if (mode == KQ_RPQ4 && nt == 4) {
        V(dot_rp4_q4_pair_nt4)(row, nb, xq, xd, cols, res, 0);
        V(dot_rp4_q4_pair_nt4)(row, nb, xq, xd, cols, res + 8, 2);
        return;
    }
#endif
#define KQ_RPMODE4(M) \
    switch (nt) { \
    case 1: V(dot_rp4)(row, nb, xq, xd, cols, res, M, 1); break; \
    case 2: V(dot_rp4)(row, nb, xq, xd, cols, res, M, 2); break; \
    case 3: V(dot_rp4)(row, nb, xq, xd, cols, res, M, 3); break; \
    default: V(dot_rp4)(row, nb, xq, xd, cols, res, M, 4); break; \
    }
    if (mode == KQ_RPQ8) { KQ_RPMODE4(KQ_RPQ8) } else if (mode == KQ_RPQ4) { KQ_RPMODE4(KQ_RPQ4) } else { KQ_RPMODE4(KQ_RPKF4) }
#undef KQ_RPMODE4
}

#undef V
#undef VCAT
#undef VCAT2
#undef VARIANT
#undef ATTR
#undef DPBUSD
