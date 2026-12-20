        U32 W = U32(p.w);
        bool q4 = p.type == 50;
        uint bytes = q4 ? 144u : 210u, blocks = uint(p.cols) / 256u;
        for (int c = (lane + 32 * g0) * 8; c < p.cols; c += 256 * gs) {
            vec4 w0[NR], w1[NR];
            for (int r = 0; r < NR; r++) {
                uint block = (wr[r] * blocks + uint(c) / 256u) * bytes;
                uint col = uint(c) % 256u;
                w0[r] = k_weights(W, block, col, q4);
                w1[r] = k_weights(W, block, col + 4u, q4);
            }
            for (int k = 0; k < nt; k++) {
                uint xo = uint((xrow0 + k) * p.xs + c) / 4u;
                vec4 x0 = XV.v[xo], x1 = XV.v[xo + 1u];
                for (int r = 0; r < NR; r++) { ADDACC(r, k, dot(w0[r], x0) + dot(w1[r], x1)); }
            }
        }
