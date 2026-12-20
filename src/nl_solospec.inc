/* Private Lightning CPU recipe. Included by nl_model.c to keep package,
 * projection and sequence-state access local to the family. */
enum { SS_MASK_ID = 18, SS_TENSORS = 140 };

static const struct {
    const char *name, *sha256;
    uint64_t bytes;
} ss_release[] = {
    {"adapter_config.json", "95add979173f61b5517c2dcdd32f5787cc48efbf97daa3551892531214d550c8", 1209},
    {"solospec_config.json", "170fb03e745aadddc46a6779d034a288874d38927b8702bcfbc8f47867fde69c", 887},
#ifdef _WIN32
    {"tree_head\\model.safetensors",
#else
    {"tree_head/model.safetensors",
#endif
     "d1725e29e3c245a0f58fe89258920977f3fe2176bed3f71bc6d07a9bc0010afd", 18022160},
    {"adapter_model.safetensors", "9790ef6b8ccc42b70e22ef8f7564dc792d60cba3aa5123636eecfca91353f891", 1170622968},
};

static int ss_error(char *err, size_t cap, const char *reason, const char *item)
{
    if (err && cap) snprintf(err, cap, "%s%s", reason, item);
    return -1;
}

/* All digests below are fixed lowercase hexadecimal literals. */
static void ss_digest(const char *hex, uint8_t digest[32])
{
    for (int i = 0; i < 32; ++i) {
        unsigned a = (unsigned)(hex[2 * i] <= '9' ? hex[2 * i] - '0' : hex[2 * i] - 'a' + 10);
        unsigned b = (unsigned)(hex[2 * i + 1] <= '9' ? hex[2 * i + 1] - '0' : hex[2 * i + 1] - 'a' + 10);
        digest[i] = (uint8_t)((a << 4) | b);
    }
}

static int ss_hash_stop(void *unused)
{
    (void)unused;
    return ctrlc_pressed();
}

static int ss_map(const char *dir, size_t index, MappedFile *map)
{
    const char *name = ss_release[index].name;
    size_t len = strlen(dir), leaf = strlen(name);
    int need_separator = dir[len - 1] != '/';
#ifdef _WIN32
    need_separator = need_separator && dir[len - 1] != '\\';
#endif
    if (len > SIZE_MAX - leaf - 2) return 0;
    char *path = malloc(len + leaf + 2);
    if (!path) return 0;
    memcpy(path, dir, len);
    if (need_separator) {
#ifdef _WIN32
        path[len++] = '\\';
#else
        path[len++] = '/';
#endif
    }
    memcpy(path + len, name, leaf + 1);
    int mapped = map_file(path, map) == 0;
    free(path);
    if (!mapped) return 0;
    uint8_t expected[32], actual[32];
    ss_digest(ss_release[index].sha256, expected);
    if (map->size == ss_release[index].bytes &&
        !model_sha256(map, actual, ss_hash_stop, NULL) &&
        memcmp(actual, expected, sizeof(actual)) == 0) return 1;
    unmap_file(map);
    return 0;
}

typedef struct { size_t start, end; } SSRange;
typedef struct {
    const cJSON *header;
    const uint8_t *data;
    size_t bytes;
    SSRange range[SS_TENSORS];
    int used;
} SSDirectory;

static int ss_json_size(const cJSON *item, size_t max, size_t *value)
{
    if (!cJSON_IsNumber(item) || !isfinite(item->valuedouble) ||
        item->valuedouble < 0 || item->valuedouble > (double)max) return 0;
    *value = (size_t)item->valuedouble;
    return (double)*value == item->valuedouble;
}

static const float *ss_tensor(SSDirectory *d, const char *name, size_t rows, size_t cols)
{
    const cJSON *tensor = cJSON_GetObjectItemCaseSensitive(d->header, name);
    if (!cJSON_IsObject(tensor) || cJSON_GetArraySize(tensor) != 3 || d->used >= SS_TENSORS)
        return NULL;
    const cJSON *dtype = cJSON_GetObjectItemCaseSensitive(tensor, "dtype");
    const cJSON *shape = cJSON_GetObjectItemCaseSensitive(tensor, "shape");
    const cJSON *offsets = cJSON_GetObjectItemCaseSensitive(tensor, "data_offsets");
    size_t r, c, start, end;
    if (!cJSON_IsString(dtype) || strcmp(dtype->valuestring, "F32") != 0 ||
        !cJSON_IsArray(shape) || cJSON_GetArraySize(shape) != 2 ||
        !ss_json_size(cJSON_GetArrayItem(shape, 0), rows, &r) || r != rows ||
        !ss_json_size(cJSON_GetArrayItem(shape, 1), cols, &c) || c != cols ||
        !cJSON_IsArray(offsets) || cJSON_GetArraySize(offsets) != 2 ||
        !ss_json_size(cJSON_GetArrayItem(offsets, 0), d->bytes, &start) ||
        !ss_json_size(cJSON_GetArrayItem(offsets, 1), d->bytes, &end) ||
        start % _Alignof(float) || end < start || end - start != rows * cols * sizeof(float))
        return NULL;
    d->range[d->used++] = (SSRange){start, end};
    return (const float *)(d->data + start);
}

static int ss_bind_projection(SSDirectory *d, int layer, const char *name,
                              const Matrix *base, NLLora *out)
{
    char key[128];
    const char *fmt = "base_model.model.model.layers.%d.mixer.%s.lora_%c.weight";
    snprintf(key, sizeof(key), fmt, layer, name, 'A');
    out->a = ss_tensor(d, key, SS_RANK, (size_t)base->cols);
    snprintf(key, sizeof(key), fmt, layer, name, 'B');
    out->b = ss_tensor(d, key, (size_t)base->rows, SS_RANK);
    out->rows = base->rows;
    out->cols = base->cols;
    return out->a && out->b;
}

static int ss_extent_order(const void *a, const void *b)
{
    size_t x = ((const SSRange *)a)->start, y = ((const SSRange *)b)->start;
    return (x > y) - (x < y);
}

static int ss_bind_inventory(const NLModel *m, NLAdapter *adapter, SSDirectory *d)
{
    int nm = 0, na = 0;
    for (int layer = 0; layer < LAYERS; ++layer) {
        if (schedule[layer] == 'M') {
            const Mamba *w = &m->mamba[nm];
            NLLora *delta = adapter->mamba[nm++];
            if (!ss_bind_projection(d, layer, "in_proj", &w->in, delta) ||
                !ss_bind_projection(d, layer, "out_proj", &w->out, delta + 1)) return 0;
        } else if (schedule[layer] == 'A') {
            const Attention *w = &m->attention[na];
            NLLora *delta = adapter->attention[na++];
            if (!ss_bind_projection(d, layer, "q_proj", &w->q, delta) ||
                !ss_bind_projection(d, layer, "k_proj", &w->k, delta + 1) ||
                !ss_bind_projection(d, layer, "v_proj", &w->v, delta + 2) ||
                !ss_bind_projection(d, layer, "o_proj", &w->o, delta + 3)) return 0;
        }
    }
    if (d->used != SS_TENSORS) return 0;
    qsort(d->range, SS_TENSORS, sizeof(d->range[0]), ss_extent_order);
    size_t end = 0;
    for (int i = 0; i < d->used; ++i) {
        if (d->range[i].start != end) return 0;
        end = d->range[i].end;
    }
    return end == d->bytes;
}

static int ss_bind_adapter(const NLModel *m, NLAdapter *adapter)
{
    const MappedFile *map = &adapter->map;
    uint64_t header_bytes = 0;
    if (map->size < 8 || map->size > SIZE_MAX) return 0;
    for (int i = 0; i < 8; ++i) header_bytes |= (uint64_t)map->base[i] << (8 * i);
    if (!header_bytes || header_bytes > 65536 || header_bytes > map->size - 8 ||
        header_bytes % _Alignof(float)) return 0;
    const char *begin = (const char *)map->base + 8, *end = begin + (size_t)header_bytes;
    const char *parsed = NULL;
    cJSON *header = cJSON_ParseWithLengthOpts(begin, (size_t)header_bytes, &parsed, 0);
    if (!header) return 0;
    while (parsed < end && *parsed == ' ') ++parsed;
    const cJSON *metadata = cJSON_GetObjectItemCaseSensitive(header, "__metadata__");
    SSDirectory d = {.header = header, .data = (const uint8_t *)end,
                     .bytes = (size_t)(map->size - 8 - header_bytes)};
    int ok = parsed == end && cJSON_IsObject(header) && (!metadata || cJSON_IsObject(metadata)) &&
             cJSON_GetArraySize(header) == SS_TENSORS + (metadata != NULL) &&
             ss_bind_inventory(m, adapter, &d);
    cJSON_Delete(header);
    return ok;
}

static int ss_load_adapter(const NLModel *m, const char *dir, NLAdapter *adapter,
                           char *err, size_t cap)
{
    if (!dir || !*dir) return ss_error(err, cap, "Missing SoloSpec artifact directory", "");
    size_t count = sizeof(ss_release) / sizeof(ss_release[0]);
    for (size_t i = 0; i < count; ++i) {
        MappedFile file = {0};
        if (!ss_map(dir, i, &file))
            return ss_error(err, cap, "Missing, changed or cancelled SoloSpec file: ", ss_release[i].name);
        if (i + 1 == count) adapter->map = file;
        else unmap_file(&file);
    }
    if (ctrlc_pressed() || !ss_bind_adapter(m, adapter))
        return ss_error(err, cap, "Invalid SoloSpec adapter tensor inventory", "");
    uint8_t base[32];
    ss_digest("f5ba01963fb8435f05c827875caab6559741c7369da1d8d1162f772ca0850a3c", base);
    if (!tp_matches_sha256(m->pack, UINT64_C(18901328448), base))
        return ss_error(err, cap, "Changed or cancelled SoloSpec base (including its tokenizer)", "");
    return 0;
}

int nl_solospec_check_file(const char *base, const char *dir, char *err, size_t cap)
{
    if (!base || !*base) return ss_error(err, cap, "Missing Lightning base path", "");
    TextPack *pack = tp_open(base, 0, err, cap);
    if (!pack) return -1;
    NLModel *m = nl_open(pack, NL_SOLOSPEC_WIDTH, err, cap);
    NLAdapter adapter = {0};
    int rc = m ? ss_load_adapter(m, dir, &adapter, err, cap) : -1;
    if (adapter.map.base) unmap_file(&adapter.map);
    nl_close(m);
    tp_close(pack);
    return rc;
}

int nl_solospec_attach(NLModel *m, const char *dir, char *err, size_t cap)
{
    if (!m || m->ss || m->pos || m->context < NL_SOLOSPEC_WIDTH || m->head_project)
        return ss_error(err, cap, "SoloSpec attachment requires an idle CPU-only Lightning target", "");
    const uint64_t available = sys_ram_avail();
    const size_t adapter = sizeof(ss_release) / sizeof(ss_release[0]) - 1;
    if (!available || available < ss_release[adapter].bytes + sizeof(NLSoloSpec))
        return ss_error(err, cap, "Unable to budget host memory for SoloSpec", "");
    NLSoloSpec *ss = calloc(1, sizeof(*ss));
    if (!ss) return ss_error(err, cap, "Cannot allocate Lightning SoloSpec state", "");
    if (ss_load_adapter(m, dir, &ss->adapter, err, cap)) {
        if (ss->adapter.map.base) unmap_file(&ss->adapter.map);
        free(ss);
        return -1;
    }
    m->ss = ss;
    return 0;
}

static int ss_ready(const NLModel *m)
{
    return m && m->ss && !m->ss->verify_count && !m->ss->failed && !m->head_project &&
           !ctrlc_pressed();
}

static int ss_valid_carry(const NLSoloSpecCarry *carry, int count)
{
    if (count < 0 || count >= NL_SOLOSPEC_WIDTH || (count && !carry)) return 0;
    for (int row = 0; row < count; ++row) {
        const NLSoloSpecCarry *c = &carry[row];
        if (c->count < 1 || c->count > NL_SOLOSPEC_CARRY) return 0;
        float sum = 0;
        for (int i = 0; i < c->count; ++i) {
            if (c->id[i] < 0 || c->id[i] >= VOCAB || !isfinite(c->weight[i]) ||
                c->weight[i] < 0 || c->weight[i] > 1) return 0;
            for (int j = 0; j < i; ++j)
                if (c->id[i] == c->id[j]) return 0;
            sum += c->weight[i];
        }
        if (fabsf(sum - 1.0f) > 1e-5f) return 0;
    }
    return 1;
}

static void ss_seed(NLModel *m, int known, const NLSoloSpecCarry *carry, int count)
{
    float (*residual)[NL_HIDDEN] = m->ss->residual;
    load_embedding(m, known, residual[0]);
    for (int row = 1; row <= count; ++row) {
        const NLSoloSpecCarry *c = &carry[row - 1];
        memset(residual[row], 0, sizeof(residual[row]));
        for (int i = 0; i < c->count; ++i) {
            load_embedding(m, c->id[i], m->x);
            axpy_f32(residual[row], c->weight[i], m->x, NL_HIDDEN);
        }
    }
    for (int row = count + 1; row < NL_SOLOSPEC_WIDTH; ++row)
        load_embedding(m, SS_MASK_ID, residual[row]);
}

static int ss_draft_mamba(NLModel *m, int layer, int mixer)
{
    NLSoloSpec *ss = m->ss;
    memcpy(&ss->draft_state, &m->bank[m->pos & 1][mixer], sizeof(ss->draft_state));
    for (int row = 0; row < NL_SOLOSPEC_WIDTH; ++row) {
        if (!normalize_row(ss->residual[row], m->gamma[layer], m->x) ||
            !mamba_mix(m, &m->mamba[mixer], &ss->draft_state, ss->adapter.mamba[mixer]) ||
            !add_residual(ss->residual[row], m->y)) return 0;
    }
    return 1;
}

static int ss_draft_attention(NLModel *m, int layer, int mixer)
{
    NLSoloSpec *ss = m->ss;
    const Attention *w = &m->attention[mixer];
    const NLLora *lora = ss->adapter.attention[mixer];
    for (int row = 0; row < NL_SOLOSPEC_WIDTH; ++row) {
        if (!normalize_row(ss->residual[row], m->gamma[layer], m->x) ||
            !attention_qkv(m, w, lora, ss->draft_q[row], ss->draft_kv + row * 2 * KV_WIDTH))
            return 0;
    }
    const uint8_t *prefix = layer_kv(m, mixer);
    for (int row = 0; row < NL_SOLOSPEC_WIDTH; ++row) {
        if (!attention_mix(m, w, lora + 3, prefix, ss->draft_kv,
                           m->pos + NL_SOLOSPEC_WIDTH, ss->draft_q[row]) ||
            !add_residual(ss->residual[row], m->y)) return 0;
    }
    return 1;
}

/* Stable ranking with ascending expert IDs on equal scores. */
static unsigned ss_best_expert(float score[NL_EXPERTS])
{
    unsigned best = 0;
    for (unsigned i = 1; i < NL_EXPERTS; ++i)
        if (score[i] > score[best]) best = i;
    score[best] = -INFINITY;
    return best;
}

static int ss_draft_moe(NLModel *m, int layer, const Moe *w)
{
    static const float row_weight[NL_SOLOSPEC_WIDTH] = {0, 10, 8, 7, 6, 5, 4, 3};
    static const unsigned reserve[][2] = {{1, 2}, {0, 2}, {2, 1}, {3, 1}};
    NLSoloSpec *ss = m->ss;
    float logprob[NL_SOLOSPEC_WIDTH][NL_EXPERTS], pooled[NL_EXPERTS] = {0};
    float bonus[NL_EXPERTS] = {0}, score[NL_EXPERTS];
    for (int row = 0; row < NL_SOLOSPEC_WIDTH; ++row) {
        float *lp = logprob[row];
        if (!normalize_row(ss->residual[row], m->gamma[layer], ss->normalized[row])) return 0;
        moe_logits(w, ss->normalized[row], lp);
        if (!finite_vector(lp, NL_EXPERTS)) return 0;
        for (int i = 0; i < NL_EXPERTS; ++i) {
            float x = lp[i];
            lp[i] = fminf(x, 0.0f) - log1pf(expf(-fabsf(x)));
            pooled[i] += (row_weight[row] / 43.0f) * expf(lp[i]);
        }
    }
    /* Higher-priority reservations overwrite lower-priority bonuses. */
    int reserves = (int)(sizeof(reserve) / sizeof(reserve[0]));
    for (int p = reserves - 1; p >= 0; --p) {
        for (int i = 0; i < NL_EXPERTS; ++i)
            score[i] = expf(logprob[reserve[p][0]][i]) + w->correction[i];
        for (unsigned i = 0; i < reserve[p][1]; ++i)
            bonus[ss_best_expert(score)] = 100.0f * (float)(reserves - p);
    }
    for (int i = 0; i < NL_EXPERTS; ++i) score[i] = pooled[i] + w->correction[i] + bonus[i];
    nl_route route;
    for (int k = 0; k < NL_TOP_K; ++k) route.id[k] = ss_best_expert(score);
    for (int row = 0; row < NL_SOLOSPEC_WIDTH; ++row) {
        float peak = -INFINITY, sum = 0;
        for (int k = 0; k < NL_TOP_K; ++k) {
            route.weight[k] = 0.8f * logprob[row][route.id[k]];
            peak = fmaxf(peak, route.weight[k]);
        }
        for (int k = 0; k < NL_TOP_K; ++k) {
            route.weight[k] = expf(route.weight[k] - peak);
            sum += route.weight[k];
        }
        for (int k = 0; k < NL_TOP_K; ++k) route.weight[k] = route.weight[k] / sum * 2.5f;
        if (!moe_mix(m, w, ss->normalized[row], &route) ||
            !add_residual(ss->residual[row], m->y)) return 0;
    }
    return 1;
}

int nl_solospec_draft_block(NLModel *m, int known, const NLSoloSpecCarry *carry,
                            int ncarry, float *logits, float *hidden)
{
    /* Fixed suffix geometry from the pinned eager Lightning implementation.
     * The JSON block_size field describes a different serving geometry. */
    static const uint8_t skip[LAYERS] = {
        [2]=1, [3]=1, [6]=1, [8]=1, [10]=1, [15]=1, [16]=1,
        [17]=1, [20]=1, [21]=1, [23]=1, [24]=1,
    };
    if (!ss_ready(m) || !logits || known < 0 || known >= VOCAB || m->pos <= 0 ||
        m->context - m->pos < NL_SOLOSPEC_WIDTH || !ss_valid_carry(carry, ncarry)) return -1;
    ss_seed(m, known, carry, ncarry);
    int nm = 0, na = 0, ne = 0;
    for (int layer = 0; layer < LAYERS; ++layer) {
        if (ctrlc_pressed()) return -1;
        switch (schedule[layer]) {
        case 'M':
            if (!skip[layer] && !ss_draft_mamba(m, layer, nm)) return -1;
            ++nm;
            break;
        case 'A':
            if (!skip[layer] && !ss_draft_attention(m, layer, na)) return -1;
            ++na;
            break;
        case 'E':
            if (!skip[layer] && !ss_draft_moe(m, layer, &m->moe[ne])) return -1;
            ++ne;
            break;
        default:
            return -1;
        }
    }
    for (int row = 1; row < NL_SOLOSPEC_WIDTH; ++row) {
        if (!normalize_row(m->ss->residual[row], m->final_gamma, m->x) || !output_head(m))
            return -1;
        if (hidden) memcpy(hidden + (size_t)(row - 1) * NL_HIDDEN, m->x, sizeof(m->x));
        m->logits[SS_MASK_ID] = -FLT_MAX;
        memcpy(logits + (size_t)(row - 1) * VOCAB, m->logits, sizeof(m->logits));
    }
    return ctrlc_pressed() ? -1 : 0;
}

static void ss_restore(NLModel *m)
{
    const NLSoloSpec *ss = m->ss;
    m->pos = ss->verify_start;
    memcpy(m->bank[m->pos & 1], ss->verify_anchor, sizeof(ss->verify_anchor));
    /* Attention's occupied prefix was read-only. Neither ordinary decode nor
     * the draft reads the abandoned suffix before overwriting those rows. */
}

void nl_solospec_abort(NLModel *m)
{
    if (!m || !m->ss) return;
    if (m->ss->verify_count) ss_restore(m);
    m->ss->verify_count = 0;
    m->ss->failed = 1;
}

int nl_solospec_verify(NLModel *m, const int *rows, int n, float *logits)
{
    if (!ss_ready(m) || m->pos <= 0 || !rows || !logits || n < 1 ||
        n > NL_SOLOSPEC_WIDTH || n > m->context - m->pos) return -1;
    for (int i = 0; i < n; ++i)
        if (rows[i] < 0 || rows[i] >= VOCAB) return -1;
    NLSoloSpec *ss = m->ss;
    memcpy(ss->verify_rows, rows, (size_t)n * sizeof(*rows));
    memcpy(ss->verify_anchor, m->bank[m->pos & 1], sizeof(ss->verify_anchor));
    ss->verify_start = m->pos;
    ss->verify_count = n;
    for (int i = 0; i < n; ++i) {
        if (step(m, ss->verify_rows[i], logits + (size_t)i * VOCAB)) {
            nl_solospec_abort(m);
            return -1;
        }
    }
    return 0;
}

int nl_solospec_commit(NLModel *m, int accepted)
{
    if (!m || !m->ss || !m->ss->verify_count) return -1;
    NLSoloSpec *ss = m->ss;
    if (ctrlc_pressed() || accepted < 0 || accepted >= ss->verify_count) {
        nl_solospec_abort(m);
        return -1;
    }
    int keep = accepted + 1;
    if (keep != ss->verify_count) {
        ss_restore(m);
        for (int i = 0; i < keep; ++i) {
            if (step(m, ss->verify_rows[i], NULL)) {
                nl_solospec_abort(m);
                return -1;
            }
        }
    }
    ss->verify_count = 0;
    return 0;
}
