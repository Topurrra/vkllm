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

/* NT token rows (1..4) at once: each group of weights is put in order once and used NT times. */
FORCE_INLINE ATTR void V(dot_g)(const uint8_t *row, int nb, const int8_t *xq, const float *xd, int cols, float *res, const int mode, const int NT) {
    if (mode == 3 || mode == 4) { V(dot_asym)(row, nb, xq, xd, cols, res, mode, NT); return; }
    const int sgn = mode == 0 || mode == 5;   /* signed weights (Q8, IQ4_NL); the others are unsigned with an offset */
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
    if (mode == 1) { KQ_MODE(1) } else if (mode == 2) { KQ_MODE(2) } else if (mode == 3) { KQ_MODE(3) } else if (mode == 4) { KQ_MODE(4) } else if (mode == 5) { KQ_MODE(5) } else { KQ_MODE(0) }
#undef KQ_MODE
}

#undef V
#undef VCAT
#undef VCAT2
#undef VARIANT
#undef ATTR
#undef DPBUSD
