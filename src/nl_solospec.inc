/* Private Lightning CPU/GPU SoloSpec recipe. Included by nl_model.c to keep package,
 * projection and sequence-state access local to the family. */
enum {
    SS_MASK_ID = 18, SS_TENSORS = 140, SS_SCORER_TENSORS = 19,
    SS_DEPTH = 7, SS_TOPK = 20, SS_SLOTS = 21, SS_EOS = 2, SS_IM_END = 11, SS_ADDED = 1000
};

/* Fixed suffix geometry from the pinned eager Lightning implementation. */
static const uint8_t ss_skip_layers[LAYERS] = {
    [2]=1, [3]=1, [6]=1, [8]=1, [10]=1, [15]=1, [16]=1,
    [17]=1, [20]=1, [21]=1, [23]=1, [24]=1,
};

static inline float ss_bf16_round(float x)
{
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    uint32_t lsb = (u >> 16) & 1u;
    u = (u + 0x7fffu + lsb) & 0xffff0000u;
    memcpy(&x, &u, sizeof(x));
    return x;
}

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

static int ss_map(const char *dir, size_t index, int verify_hash, MappedFile *map)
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
    if (map->size != ss_release[index].bytes) {
        unmap_file(map);
        return 0;
    }
    if (!verify_hash) return 1;
    uint8_t expected[32], actual[32];
    ss_digest(ss_release[index].sha256, expected);
    if (!model_sha256(map, actual, ss_hash_stop, NULL) &&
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

static const float *ss_tensor_nd(SSDirectory *d, const char *name, int ndim,
                                 size_t s0, size_t s1, size_t s2)
{
    const cJSON *tensor = cJSON_GetObjectItemCaseSensitive(d->header, name);
    if (!cJSON_IsObject(tensor) || cJSON_GetArraySize(tensor) != 3 ||
        d->used >= SS_TENSORS || ndim < 1 || ndim > 3)
        return NULL;
    const cJSON *dtype = cJSON_GetObjectItemCaseSensitive(tensor, "dtype");
    const cJSON *shape = cJSON_GetObjectItemCaseSensitive(tensor, "shape");
    const cJSON *offsets = cJSON_GetObjectItemCaseSensitive(tensor, "data_offsets");
    size_t want[3] = {s0, s1, s2};
    size_t elems = 1, start = 0, end = 0;
    if (!cJSON_IsString(dtype) || strcmp(dtype->valuestring, "F32") != 0 ||
        !cJSON_IsArray(shape) || cJSON_GetArraySize(shape) != ndim ||
        !cJSON_IsArray(offsets) || cJSON_GetArraySize(offsets) != 2)
        return NULL;
    for (int i = 0; i < ndim; ++i) {
        size_t dim = 0;
        if (!ss_json_size(cJSON_GetArrayItem(shape, i), want[i], &dim) || dim != want[i])
            return NULL;
        elems *= dim;
    }
    if (!ss_json_size(cJSON_GetArrayItem(offsets, 0), d->bytes, &start) ||
        !ss_json_size(cJSON_GetArrayItem(offsets, 1), d->bytes, &end) ||
        start % _Alignof(float) || end < start || end - start != elems * sizeof(float))
        return NULL;
    d->range[d->used++] = (SSRange){start, end};
    return (const float *)(d->data + start);
}

static const float *ss_tensor(SSDirectory *d, const char *name, size_t rows, size_t cols)
{
    return ss_tensor_nd(d, name, 2, rows, cols, 0);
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

static int ss_bind_scorer_inventory(NLScorer *sc, SSDirectory *d)
{
    sc->M = ss_tensor_nd(d, "M.weight", 2, 512, 512, 0);
    sc->T = ss_tensor_nd(d, "T", 3, 7, 21, 20);
    sc->Wh = ss_tensor_nd(d, "Wh.weight", 2, 512, NL_HIDDEN, 0);
    sc->Wm = ss_tensor_nd(d, "Wm.weight", 2, 32, 512, 0);
    sc->Wu = ss_tensor_nd(d, "Wu.weight", 2, 512, NL_HIDDEN, 0);
    sc->Wv = ss_tensor_nd(d, "Wv.weight", 2, 512, NL_HIDDEN, 0);
    sc->alpha = ss_tensor_nd(d, "alpha", 1, 7, 0, 0);
    sc->bn = ss_tensor_nd(d, "bn", 1, 7, 0, 0);
    sc->eq = ss_tensor_nd(d, "eq", 1, 7, 0, 0);
    sc->g = ss_tensor_nd(d, "g", 2, 7, 512, 0);
    sc->gh = ss_tensor_nd(d, "gh", 2, 7, 512, 0);
    sc->log_a = ss_tensor_nd(d, "log_a", 1, 7, 0, 0);
    sc->mk_in = ss_tensor_nd(d, "mk_in.weight", 2, 512, 20, 0);
    sc->mlp0_b = ss_tensor_nd(d, "mlp.0.bias", 1, 512, 0, 0);
    sc->mlp0_w = ss_tensor_nd(d, "mlp.0.weight", 2, 512, 123, 0);
    sc->mlp2_b = ss_tensor_nd(d, "mlp.2.bias", 1, 22, 0, 0);
    sc->mlp2_w = ss_tensor_nd(d, "mlp.2.weight", 2, 22, 512, 0);
    sc->q = ss_tensor_nd(d, "q.weight", 2, 1, 42, 0);
    sc->w = ss_tensor_nd(d, "w.weight", 2, 1, NL_HIDDEN, 0);
    if (!sc->M || !sc->T || !sc->Wh || !sc->Wm || !sc->Wu || !sc->Wv ||
        !sc->alpha || !sc->bn || !sc->eq || !sc->g || !sc->gh || !sc->log_a ||
        !sc->mk_in || !sc->mlp0_b || !sc->mlp0_w || !sc->mlp2_b || !sc->mlp2_w ||
        !sc->q || !sc->w || d->used != SS_SCORER_TENSORS)
        return 0;
    qsort(d->range, SS_SCORER_TENSORS, sizeof(d->range[0]), ss_extent_order);
    size_t end = 0;
    for (int i = 0; i < d->used; ++i) {
        if (d->range[i].start != end) return 0;
        end = d->range[i].end;
    }
    if (end != d->bytes) return 0;
    /* Pinned litetree-v2 contract: alpha and mk_in are unused zero tensors. */
    for (int i = 0; i < SS_DEPTH; ++i)
        if (sc->alpha[i] != 0.0f) return 0;
    for (int i = 0; i < 512 * SS_TOPK; ++i)
        if (sc->mk_in[i] != 0.0f) return 0;
    return 1;
}

static int ss_bind_scorer(NLAdapter *adapter)
{
    const MappedFile *map = &adapter->scorer_map;
    uint64_t header_bytes = 0;
    if (!map->base || map->size < 8 || map->size > SIZE_MAX) return 0;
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
             cJSON_GetArraySize(header) == SS_SCORER_TENSORS + (metadata != NULL) &&
             ss_bind_scorer_inventory(&adapter->scorer, &d);
    cJSON_Delete(header);
    return ok;
}

static void ss_prepare_scorer(NLSoloSpec *ss)
{
    const NLScorer *sc = &ss->adapter.scorer;
    for (int i = 0; i < 512 * NL_HIDDEN; ++i) {
        ss->wh_bf16[i] = ss_bf16_round(sc->Wh[i]);
        ss->wu_bf16[i] = ss_bf16_round(sc->Wu[i]);
        ss->wv_bf16[i] = ss_bf16_round(sc->Wv[i]);
    }
    for (int i = 0; i < NL_HIDDEN; ++i)
        ss->w_bf16[i] = ss_bf16_round(sc->w[i]);
}

static int ss_load_adapter(const NLModel *m, const char *dir, int full_hash,
                           NLAdapter *adapter, char *err, size_t cap)
{
    if (!dir || !*dir) return ss_error(err, cap, "Missing SoloSpec artifact directory", "");
    size_t count = sizeof(ss_release) / sizeof(ss_release[0]);
    for (size_t i = 0; i < count; ++i) {
        MappedFile file = {0};
        /* Always SHA-256 verify JSON metadata and the 18 MB tree_head scorer;
         * only SHA-256 the 1.17 GB LoRA safetensors when full_hash is requested. */
        int hash_file = full_hash || (i + 1 < count);
        if (!ss_map(dir, i, hash_file, &file))
            return ss_error(err, cap, "Missing, changed or cancelled SoloSpec file: ", ss_release[i].name);
        if (i == 2) adapter->scorer_map = file;
        else if (i + 1 == count) adapter->map = file;
        else unmap_file(&file);
    }
    if (ctrlc_pressed() || !ss_bind_adapter(m, adapter))
        return ss_error(err, cap, "Invalid SoloSpec adapter tensor inventory", "");
    if (ctrlc_pressed() || !ss_bind_scorer(adapter))
        return ss_error(err, cap, "Invalid SoloSpec tree_head scorer tensor inventory", "");
    size_t tok_sz = 0;
    const uint8_t *tok_ptr = tp_tokenizer(m->pack, &tok_sz);
    if (!tok_ptr || memcmp(tok_ptr - 64, "bee7596271d1495f6992ae224aefde4410e816b8", 40) != 0)
        return ss_error(err, cap, "SoloSpec adapter requires pinned Nemotron 3.5 Lightning base revision", "");
    if (full_hash) {
        uint8_t base[32];
        ss_digest("f5ba01963fb8435f05c827875caab6559741c7369da1d8d1162f772ca0850a3c", base);
        if (!tp_matches_sha256(m->pack, UINT64_C(18901328448), base))
            return ss_error(err, cap, "Changed or cancelled SoloSpec base (including its tokenizer)", "");
    } else {
        if (tp_mapped(m->pack) != UINT64_C(18901328448))
            return ss_error(err, cap, "SoloSpec base package size does not match pinned Lightning release", "");
    }
    return 0;
}

int nl_solospec_check_file(const char *base, const char *dir, char *err, size_t cap)
{
    if (!base || !*base) return ss_error(err, cap, "Missing Lightning base path", "");
    TextPack *pack = tp_open(base, 0, err, cap);
    if (!pack) return -1;
    NLModel *m = nl_open(pack, NL_SOLOSPEC_WIDTH, err, cap);
    NLAdapter adapter = {0};
    int rc = m ? ss_load_adapter(m, dir, 1, &adapter, err, cap) : -1;
    if (adapter.map.base) unmap_file(&adapter.map);
    if (adapter.scorer_map.base) unmap_file(&adapter.scorer_map);
    nl_close(m);
    tp_close(pack);
    return rc;
}

int nl_solospec_enable(NLModel *m, const char *dir, int full_hash, char *err, size_t cap)
{
    if (!m || m->ss || m->pos || m->context < NL_SOLOSPEC_WIDTH || m->head_project)
        return ss_error(err, cap, "SoloSpec requires an idle Lightning model without head-only mode", "");
    const uint64_t available = sys_ram_avail();
    const uint64_t need = sizeof(NLSoloSpec);
    if (!available || available < need)
        return ss_error(err, cap, "Unable to budget host memory for SoloSpec workspace", "");
    NLSoloSpec *ss = calloc(1, sizeof(*ss));
    if (!ss) return ss_error(err, cap, "Cannot allocate Lightning SoloSpec state", "");
    if (ss_load_adapter(m, dir, full_hash, &ss->adapter, err, cap)) {
        if (ss->adapter.map.base) unmap_file(&ss->adapter.map);
        if (ss->adapter.scorer_map.base) unmap_file(&ss->adapter.scorer_map);
        free(ss);
        return -1;
    }
    ss_prepare_scorer(ss);
    m->ss = ss;
    return 0;
}

int nl_solospec_attach(NLModel *m, const char *dir, char *err, size_t cap)
{
    if (!m || m->ss || m->pos || m->context < NL_SOLOSPEC_WIDTH || m->head_project || m->step_backend)
        return ss_error(err, cap, "SoloSpec attachment requires an idle CPU-only Lightning target", "");
    const uint64_t available = sys_ram_avail();
    const size_t adapter = sizeof(ss_release) / sizeof(ss_release[0]) - 1;
    const uint64_t need = ss_release[2].bytes + ss_release[adapter].bytes + sizeof(NLSoloSpec);
    if (!available || available < need)
        return ss_error(err, cap, "Unable to budget host memory for SoloSpec", "");
    return nl_solospec_enable(m, dir, 1, err, cap);
}

int nl_has_solospec(const NLModel *m)
{
    return m && m->ss != NULL;
}

int nl_solospec_ready(const NLModel *m)
{
    if (!m || !m->ss || m->ss->failed) return 0;
    if (m->step_backend)
        return m->ss_draft_backend && m->ss_verify_tree_backend && m->ss_commit_tree_backend;
    return !m->head_project;
}

uint64_t nl_solospec_mapped_bytes(const NLModel *m)
{
    if (!m || !m->ss) return 0;
    return (uint64_t)m->ss->adapter.map.size + (uint64_t)m->ss->adapter.scorer_map.size;
}

uint64_t nl_solospec_workspace_bytes(const NLModel *m)
{
    return (m && m->ss) ? (uint64_t)sizeof(NLSoloSpec) : 0;
}

int nl_solospec_view(const NLModel *m, NLSoloSpecView *out)
{
    if (!m || !m->ss || !out) return -1;
    memset(out, 0, sizeof(*out));
    memcpy(out->skip, ss_skip_layers, sizeof(out->skip));
    for (int i = 0; i < MAMBAS; ++i) {
        for (int j = 0; j < 2; ++j) {
            const NLLora *l = &m->ss->adapter.mamba[i][j];
            out->mamba[i][j] = (NLLoraView){l->a, l->b, l->rows, l->cols};
        }
    }
    for (int i = 0; i < ATTNS; ++i) {
        for (int j = 0; j < 4; ++j) {
            const NLLora *l = &m->ss->adapter.attention[i][j];
            out->attn[i][j] = (NLLoraView){l->a, l->b, l->rows, l->cols};
        }
    }
    return 0;
}

int nl_solospec_bind_backend(NLModel *m,
                             NLSoloSpecDraftBackendFn draft_fn,
                             NLSoloSpecVerifyTreeBackendFn verify_tree_fn,
                             NLSoloSpecCommitTreeBackendFn commit_tree_fn)
{
    if (!m || !m->ss || !m->step_backend || !draft_fn || !verify_tree_fn || !commit_tree_fn || m->pos)
        return -1;
    m->ss_draft_backend = draft_fn;
    m->ss_verify_tree_backend = verify_tree_fn;
    m->ss_commit_tree_backend = commit_tree_fn;
    return 0;
}

void nl_solospec_reset_carry(NLModel *m)
{
    if (m && m->ss) m->ss->ncarry = 0;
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
    if (!ss_ready(m) || !logits || known < 0 || known >= VOCAB || m->pos <= 0 ||
        m->context - m->pos < NL_SOLOSPEC_WIDTH || !ss_valid_carry(carry, ncarry)) return -1;
    ss_seed(m, known, carry, ncarry);
    int nm = 0, na = 0, ne = 0;
    for (int layer = 0; layer < LAYERS; ++layer) {
        if (ctrlc_pressed()) return -1;
        switch (schedule[layer]) {
        case 'M':
            if (!ss_skip_layers[layer] && !ss_draft_mamba(m, layer, nm)) return -1;
            ++nm;
            break;
        case 'A':
            if (!ss_skip_layers[layer] && !ss_draft_attention(m, layer, na)) return -1;
            ++na;
            break;
        case 'E':
            if (!ss_skip_layers[layer] && !ss_draft_moe(m, layer, &m->moe[ne])) return -1;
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

int nl_solospec_extract_carry(const float *draft_logits, int n_rows, int accepted,
                              NLSoloSpecCarry *out_carry, int *out_ncarry)
{
    if (!draft_logits || !out_carry || !out_ncarry ||
        n_rows < 1 || n_rows >= NL_SOLOSPEC_WIDTH || accepted < 0 || accepted > n_rows)
        return -1;
    *out_ncarry = 0;
    int count = n_rows - 1 - accepted;
    if (count <= 0) return 0;
    for (int r = 0; r < count; ++r) {
        const float *row = draft_logits + (size_t)(accepted + 1 + r) * VOCAB;
        int best_id[NL_SOLOSPEC_CARRY];
        float best_val[NL_SOLOSPEC_CARRY];
        int filled = 0;
        for (int v = 0; v < VOCAB; ++v) {
            if (v == SS_MASK_ID) continue;
            float val = row[v];
            if (!isfinite(val)) return -1;
            if (filled == NL_SOLOSPEC_CARRY && val <= best_val[NL_SOLOSPEC_CARRY - 1])
                continue;
            int pos = filled < NL_SOLOSPEC_CARRY ? filled++ : NL_SOLOSPEC_CARRY - 1;
            while (pos > 0 && (val > best_val[pos - 1] ||
                               (val == best_val[pos - 1] && v < best_id[pos - 1]))) {
                best_val[pos] = best_val[pos - 1];
                best_id[pos] = best_id[pos - 1];
                --pos;
            }
            best_val[pos] = val;
            best_id[pos] = v;
        }
        if (filled < 1) return -1;
        float peak = best_val[0], sum = 0.0f;
        NLSoloSpecCarry *c = &out_carry[r];
        c->count = filled;
        for (int k = 0; k < filled; ++k) {
            c->id[k] = best_id[k];
            c->weight[k] = expf(best_val[k] - peak);
            sum += c->weight[k];
        }
        if (!(sum > 0.0f) || !isfinite(sum)) return -1;
        for (int k = 0; k < filled; ++k) c->weight[k] /= sum;
    }
    if (!ss_valid_carry(out_carry, count)) return -1;
    *out_ncarry = count;
    return 0;
}

int nl_solospec_verify_tree(NLModel *m, const int *tokens, const int *parents,
                            int n_nodes, int *accepted_path, int *out_accepted,
                            int *out_bonus, float *out_bonus_logits)
{
    if (!ss_ready(m) || m->pos <= 0 || !tokens || !parents || !accepted_path ||
        !out_accepted || !out_bonus || n_nodes < 1 || n_nodes > NL_SOLOSPEC_MAX_NODES ||
        parents[0] != -1 || tokens[0] < 0 || tokens[0] >= VOCAB || m->pos >= m->context)
        return -1;
    int depth[NL_SOLOSPEC_MAX_NODES];
    depth[0] = 0;
    for (int i = 1; i < n_nodes; ++i) {
        int p = parents[i];
        if (p < 0 || p >= i || tokens[i] < 0 || tokens[i] >= VOCAB) return -1;
        depth[i] = depth[p] + 1;
        if (depth[i] >= NL_SOLOSPEC_WIDTH || m->pos + depth[i] >= m->context) return -1;
    }
    float *cur_logits = (float *)malloc((size_t)VOCAB * sizeof(float));
    if (!cur_logits) return -1;
    NLSoloSpec *ss = m->ss;
    memcpy(ss->verify_anchor, m->bank[m->pos & 1], sizeof(ss->verify_anchor));
    ss->verify_start = m->pos;
    ss->verify_count = 1;
    int cur = 0, accepted = 0;
    for (;;) {
        if (step(m, tokens[cur], cur_logits)) {
            free(cur_logits);
            nl_solospec_abort(m);
            return -1;
        }
        int best = 0;
        if (!isfinite(cur_logits[0])) {
            free(cur_logits);
            nl_solospec_abort(m);
            return -1;
        }
        for (int v = 1; v < VOCAB; ++v) {
            if (!isfinite(cur_logits[v])) {
                free(cur_logits);
                nl_solospec_abort(m);
                return -1;
            }
            if (cur_logits[v] > cur_logits[best]) best = v;
        }
        int child = -1;
        for (int i = cur + 1; i < n_nodes; ++i) {
            if (parents[i] == cur && tokens[i] == best) {
                child = i;
                break;
            }
        }
        if (child < 0) {
            *out_accepted = accepted;
            *out_bonus = best;
            if (out_bonus_logits)
                memcpy(out_bonus_logits, cur_logits, (size_t)VOCAB * sizeof(float));
            ss->verify_count = 0;
            free(cur_logits);
            return 0;
        }
        accepted_path[accepted++] = best;
        cur = child;
    }
}

/* Native 19-tensor LiteTree (litetree-v2, head.py) scorer + 8-node tree growth. */
static void ss_rms_bf16(const float *x, float *out, int n)
{
    float s = sum_sq(x, n);
    float inv = 1.0f / sqrtf(s / (float)n + 1e-5f);
    for (int i = 0; i < n; ++i) out[i] = ss_bf16_round(x[i] * inv);
}

static void ss_layer_norm_512(float *v)
{
    float mean = 0.0f;
    for (int i = 0; i < 512; ++i) mean += v[i];
    mean *= (1.0f / 512.0f);
    float var = 0.0f;
    for (int i = 0; i < 512; ++i) {
        float d = v[i] - mean;
        v[i] = d;
        var += d * d;
    }
    float inv = 1.0f / sqrtf(var * (1.0f / 512.0f) + 1e-5f);
    for (int i = 0; i < 512; ++i) v[i] *= inv;
}

static void ss_proj_512_bf16(const float *w_bf16, const float *x_bf16, float *out)
{
    for (int r = 0; r < 512; r += 4) {
        float tmp[4];
        dot4_f32(w_bf16 + (size_t)r * NL_HIDDEN, NL_HIDDEN, x_bf16, NL_HIDDEN, tmp);
        for (int q = 0; q < 4; ++q) out[r + q] = ss_bf16_round(tmp[q]);
    }
}

typedef struct {
    const NLModel *m;
    NLSoloSpec *ss;
    const float (*hidden)[NL_HIDDEN];
    const int *uniq_ids;
    const uint8_t *need_wu;
    const uint8_t *need_wv;
    int n_uniq;
} SSTreeProjJob;

static void ss_tree_proj_worker(void *ctx, int task, int thread)
{
    const SSTreeProjJob *j = (const SSTreeProjJob *)ctx;
    (void)thread;
    NLSoloSpec *ss = j->ss;
    float emb[NL_HIDDEN], x_bf[NL_HIDDEN];
    if (task < j->n_uniq) {
        load_embedding(j->m, j->uniq_ids[task], emb);
        ss_rms_bf16(emb, x_bf, NL_HIDDEN);
        if (j->need_wu[task]) {
            ss_proj_512_bf16(ss->wu_bf16, x_bf, ss->tree_u_uniq[task]);
            ss_layer_norm_512(ss->tree_u_uniq[task]);
        }
        if (j->need_wv[task]) {
            ss_proj_512_bf16(ss->wv_bf16, x_bf, ss->tree_v_uniq[task]);
            ss->tree_w_uniq[task] = ss_bf16_round(dot_f32(ss->w_bf16, x_bf, NL_HIDDEN));
        }
    } else {
        int d = task - j->n_uniq;
        ss_rms_bf16(j->hidden[d], x_bf, NL_HIDDEN);
        ss_proj_512_bf16(ss->wh_bf16, x_bf, ss->tree_h[d]);
        ss_layer_norm_512(ss->tree_h[d]);
    }
}

typedef struct {
    NLSoloSpec *ss;
    int root;
    int root_u;
    const int (*top_ids)[SS_TOPK];
    const float (*top_lp)[SS_TOPK];
    const int (*top_u)[SS_TOPK];
    float absent[SS_DEPTH];
} SSTreeScoreJob;

static void ss_tree_score_worker(void *ctx, int d, int thread)
{
    const SSTreeScoreJob *j = (const SSTreeScoreJob *)ctx;
    (void)thread;
    NLSoloSpec *ss = j->ss;
    const NLScorer *sc = &ss->adapter.scorer;
    const float *hd = ss->tree_h[d];

    /* Precompute per-depth h projections: hm[32], gate[512], bias_h[512], neighbor_bonus[20]. */
    float hm[32], gate[512], bias_h[512];
    for (int r = 0; r < 32; r += 4)
        dot4_f32(sc->Wm + (size_t)r * 512, 512, hd, 512, hm + r);
    const float *gd = sc->g + (size_t)d * 512;
    const float *ghd = sc->gh + (size_t)d * 512;
    for (int r = 0; r < 512; r += 4) {
        float mh[4];
        dot4_f32(sc->M + (size_t)r * 512, 512, hd, 512, mh);
        for (int q = 0; q < 4; ++q) {
            gate[r + q] = gd[r + q] + mh[q];
            bias_h[r + q] = ghd[r + q] * hd[r + q];
        }
    }

    float q_nbr[SS_TOPK];
    for (int k = 0; k < SS_TOPK; ++k) {
        int id = j->top_ids[d][k];
        int r_next = SS_TOPK, r_prev = SS_TOPK;
        if (d + 1 < SS_DEPTH) {
            for (int r = 0; r < SS_TOPK; ++r) {
                if (j->top_ids[d + 1][r] == id) { r_next = r; break; }
            }
        }
        if (d > 0) {
            for (int r = 0; r < SS_TOPK; ++r) {
                if (j->top_ids[d - 1][r] == id) { r_prev = r; break; }
            }
        }
        q_nbr[k] = sc->q[r_next] + sc->q[SS_SLOTS + r_prev];
    }

    float base_ctx[48];
    for (int k = 0; k < SS_TOPK; ++k) {
        base_ctx[k] = j->top_lp[d][k];
        base_ctx[20 + k] = d > 0 ? j->top_lp[d - 1][k] : 0.0f;
    }
    base_ctx[40] = j->absent[d];
    for (int i = 0; i < SS_DEPTH; ++i) base_ctx[41 + i] = (i == d) ? 1.0f : 0.0f;

    const float inv_sqrt_512 = 1.0f / sqrtf(512.0f);
    for (int s = 0; s < SS_SLOTS; ++s) {
        int parent_id = (d == 0 || s == SS_TOPK) ? j->root : j->top_ids[d - 1][s];
        int parent_u  = (d == 0 || s == SS_TOPK) ? j->root_u : j->top_u[d - 1][s];
        const float *u_vec = ss->tree_u_uniq[parent_u];

        float feat[123];
        memcpy(feat, base_ctx, sizeof(base_ctx));
        memset(feat + 48, 0, 21 * sizeof(float));
        feat[48 + s] = 1.0f;
        feat[69] = (s < SS_TOPK && d > 0) ? j->top_lp[d - 1][s] : 0.0f;
        memset(feat + 70, 0, 21 * sizeof(float));
        int p_rank = SS_TOPK;
        for (int k = 0; k < SS_TOPK; ++k) {
            if (j->top_ids[d][k] == parent_id) { p_rank = k; break; }
        }
        feat[70 + p_rank] = 1.0f;
        memcpy(feat + 91, hm, sizeof(hm));

        float hid[512], mlp[22];
        for (int r = 0; r < 512; r += 4) {
            float t4[4];
            dot4_f32(sc->mlp0_w + (size_t)r * 123, 123, feat, 123, t4);
            for (int q = 0; q < 4; ++q) {
                float z = t4[q] + sc->mlp0_b[r + q];
                hid[r + q] = z / (1.0f + expf(-z));
            }
        }
        for (int r = 0; r < 20; r += 4) {
            dot4_f32(sc->mlp2_w + (size_t)r * 512, 512, hid, 512, mlp + r);
            for (int q = 0; q < 4; ++q) mlp[r + q] += sc->mlp2_b[r + q];
        }
        mlp[20] = dot_f32(sc->mlp2_w + 20u * 512u, hid, 512) + sc->mlp2_b[20];
        mlp[21] = dot_f32(sc->mlp2_w + 21u * 512u, hid, 512) + sc->mlp2_b[21];

        float query[512];
        for (int i = 0; i < 512; ++i) query[i] = u_vec[i] * gate[i] + bias_h[i];

        float scale_lp = expf(sc->log_a[d] + mlp[21]);
        const float *T_row = sc->T + ((size_t)d * SS_SLOTS + (size_t)s) * SS_TOPK;
        float logits[SS_TOPK + 1];
        float peak = -INFINITY;
        for (int k = 0; k < SS_TOPK; ++k) {
            int cu = j->top_u[d][k];
            float bi = dot_f32(query, ss->tree_v_uniq[cu], 512) * inv_sqrt_512;
            float eq_b = (parent_id == j->top_ids[d][k]) ? sc->eq[d] : 0.0f;
            float v = scale_lp * j->top_lp[d][k] + mlp[k] + T_row[k] +
                      ss->tree_w_uniq[cu] + q_nbr[k] + eq_b + bi;
            logits[k] = v;
            if (v > peak) peak = v;
        }
        logits[SS_TOPK] = j->absent[d] + sc->bn[d] + mlp[20];
        if (logits[SS_TOPK] > peak) peak = logits[SS_TOPK];
        double sum = 0.0;
        for (int k = 0; k <= SS_TOPK; ++k) sum += exp((double)(logits[k] - peak));
        float lse = (float)((double)peak + log(sum));
        for (int k = 0; k < SS_TOPK; ++k)
            ss->tree_scores[d][s][k] = logits[k] - lse;
    }
}

typedef struct {
    float neg_lp;
    int seq;
    int depth;
    int slot;
    int parent;
} SSHeapNode;

static int ss_score_tree(NLModel *m, int root, const int top_ids[SS_DEPTH][SS_TOPK],
                         const float top_lp[SS_DEPTH][SS_TOPK],
                         const float hidden[SS_DEPTH][NL_HIDDEN],
                         int out_tokens[NL_SOLOSPEC_WIDTH],
                         int out_parents[NL_SOLOSPEC_WIDTH],
                         int *out_n_nodes)
{
    NLSoloSpec *ss = m->ss;
    int uniq_ids[141];
    uint8_t need_wu[141] = {0}, need_wv[141] = {0};
    int top_u[SS_DEPTH][SS_TOPK];
    int n_uniq = 0;

    uniq_ids[n_uniq] = root;
    need_wu[n_uniq] = 1;
    int root_u = n_uniq++;

    for (int d = 0; d < SS_DEPTH; ++d) {
        for (int k = 0; k < SS_TOPK; ++k) {
            int id = top_ids[d][k];
            if (id < 0 || id >= VOCAB || !isfinite(top_lp[d][k])) return -1;
            int idx = -1;
            for (int u = 0; u < n_uniq; ++u) {
                if (uniq_ids[u] == id) { idx = u; break; }
            }
            if (idx < 0) {
                idx = n_uniq++;
                uniq_ids[idx] = id;
            }
            if (d + 1 < SS_DEPTH) need_wu[idx] = 1;
            need_wv[idx] = 1;
            top_u[d][k] = idx;
        }
    }

    SSTreeProjJob pjob = {m, ss, hidden, uniq_ids, need_wu, need_wv, n_uniq};
    pool_run(ss_tree_proj_worker, &pjob, n_uniq + SS_DEPTH);
    if (ctrlc_pressed()) return -1;

    SSTreeScoreJob sjob = {ss, root, root_u, top_ids, top_lp, top_u, {0}};
    for (int d = 0; d < SS_DEPTH; ++d) {
        double mx = (double)top_lp[d][0];
        for (int k = 1; k < SS_TOPK; ++k)
            if ((double)top_lp[d][k] > mx) mx = (double)top_lp[d][k];
        double sm = 0.0;
        for (int k = 0; k < SS_TOPK; ++k) sm += exp((double)top_lp[d][k] - mx);
        double lse = mx + log(sm);
        double p_abs = -expm1(lse < 0.0 ? lse : 0.0);
        sjob.absent[d] = (float)log(p_abs > 1e-6 ? p_abs : 1e-6);
    }
    pool_run(ss_tree_score_worker, &sjob, SS_DEPTH);
    if (ctrlc_pressed()) return -1;

    /* Min-heap best-first expansion to build up to an 8-node tree, with
     * confidence pruning past 4 nodes so uncertain rounds avoid cold-expert bloat. */
    int max_nodes = NL_SOLOSPEC_WIDTH;
    const char *n_env = getenv("VKLLM_NL_SS_NODES");
    if (n_env && *n_env) {
        int v = atoi(n_env);
        if (v >= 2 && v <= NL_SOLOSPEC_WIDTH) max_nodes = v;
    }
    int prune_on = 1;
    float min_lp = -2.4f;
    const char *lp_env = getenv("VKLLM_NL_SS_MIN_LP");
    if (lp_env && *lp_env) {
        if (!strcmp(lp_env, "off") || !strcmp(lp_env, "0")) prune_on = 0;
        else {
            char *ep = NULL;
            float parsed = strtof(lp_env, &ep);
            if (ep != lp_env && isfinite(parsed)) min_lp = parsed;
        }
    }

    SSHeapNode heap[160];
    int n_heap = 0, seq = 0;
    out_tokens[0] = root;
    out_parents[0] = -1;
    for (int k = 0; k < SS_TOPK; ++k) {
        float sc = ss->tree_scores[0][SS_TOPK][k];
        if (!isfinite(sc)) return -1;
        heap[n_heap++] = (SSHeapNode){-sc, seq++, 0, k, 0};
    }
    int n_built = 1;
    for (int node = 1; node < max_nodes && n_heap > 0; ++node) {
        int best_i = 0;
        for (int i = 1; i < n_heap; ++i) {
            if (heap[i].neg_lp < heap[best_i].neg_lp ||
                (heap[i].neg_lp == heap[best_i].neg_lp && heap[i].seq < heap[best_i].seq))
                best_i = i;
        }
        float cum_lp = -heap[best_i].neg_lp;
        if (prune_on && node >= 4 && cum_lp < min_lp) break;
        SSHeapNode cur = heap[best_i];
        heap[best_i] = heap[--n_heap];
        out_tokens[node] = top_ids[cur.depth][cur.slot];
        out_parents[node] = cur.parent;
        n_built = node + 1;
        if (cur.depth + 1 < SS_DEPTH) {
            int nd = cur.depth + 1;
            int s = cur.slot;
            for (int k = 0; k < SS_TOPK; ++k) {
                float sc = ss->tree_scores[nd][s][k];
                if (!isfinite(sc)) return -1;
                heap[n_heap++] = (SSHeapNode){-(cum_lp + sc), seq++, nd, k, node};
            }
        }
    }
    *out_n_nodes = n_built;
    return 0;
}

static int ss_top20_from_logits(const float *logits_row, int out_ids[SS_TOPK], float out_lp[SS_TOPK])
{
    double mx = -INFINITY;
    for (int v = 0; v < VOCAB; ++v) {
        if (v == SS_MASK_ID) continue;
        float val = logits_row[v];
        if (!isfinite(val)) return -1;
        if ((double)val > mx) mx = (double)val;
    }
    double sum = 0.0;
    int filled = 0;
    for (int v = 0; v < VOCAB; ++v) {
        if (v == SS_MASK_ID) continue;
        float val = logits_row[v];
        sum += exp((double)val - mx);
        if (filled == SS_TOPK && val <= out_lp[SS_TOPK - 1]) continue;
        int pos = filled < SS_TOPK ? filled++ : SS_TOPK - 1;
        while (pos > 0 && (val > out_lp[pos - 1] ||
                           (val == out_lp[pos - 1] && v < out_ids[pos - 1]))) {
            out_lp[pos] = out_lp[pos - 1];
            out_ids[pos] = out_ids[pos - 1];
            --pos;
        }
        out_lp[pos] = val;
        out_ids[pos] = v;
    }
    if (filled < SS_TOPK || !(sum > 0.0)) return -1;
    float lse = (float)(mx + log(sum));
    for (int k = 0; k < SS_TOPK; ++k) out_lp[k] -= lse;
    return 0;
}

static void ss_extract_carry_from_tree(const int *parents, int n_nodes,
                                       int cur_node,
                                       const int top8_ids[NL_SOLOSPEC_WIDTH * NL_SOLOSPEC_CARRY],
                                       const float top8_vals[NL_SOLOSPEC_WIDTH * NL_SOLOSPEC_CARRY],
                                       NLSoloSpecCarry out_carry[NL_SOLOSPEC_WIDTH - 1],
                                       int *out_ncarry)
{
    int first_child[NL_SOLOSPEC_WIDTH];
    for (int i = 0; i < n_nodes; ++i) first_child[i] = -1;
    for (int i = 1; i < n_nodes; ++i) {
        int p = parents[i];
        if (p >= 0 && p < n_nodes && first_child[p] < 0) first_child[p] = i;
    }
    int nc = 0;
    int cn = (cur_node >= 0 && cur_node < n_nodes) ? first_child[cur_node] : -1;
    while (cn >= 0 && nc < NL_SOLOSPEC_WIDTH - 1) {
        const int *ids = top8_ids + cn * NL_SOLOSPEC_CARRY;
        const float *vals = top8_vals + cn * NL_SOLOSPEC_CARRY;
        NLSoloSpecCarry *c = &out_carry[nc];
        int cnt = 0;
        float peak = -INFINITY;
        for (int k = 0; k < NL_SOLOSPEC_CARRY; ++k) {
            if (ids[k] < 0 || ids[k] >= VOCAB || ids[k] == SS_MASK_ID || !isfinite(vals[k])) continue;
            c->id[cnt] = ids[k];
            c->weight[cnt] = vals[k];
            if (vals[k] > peak) peak = vals[k];
            ++cnt;
        }
        if (cnt < 1) break;
        float sum = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            c->weight[k] = expf(c->weight[k] - peak);
            sum += c->weight[k];
        }
        if (!(sum > 0.0f) || !isfinite(sum)) break;
        for (int k = 0; k < cnt; ++k) c->weight[k] /= sum;
        c->count = cnt;
        ++nc;
        cn = first_child[cn];
    }
    *out_ncarry = ss_valid_carry(out_carry, nc) ? nc : 0;
}

int nl_solospec_step_round_ex(NLModel *m, int cur, int max_accept, int mask_chat,
                              NLSoloSpecSelectFn select_fn, void *select_ctx,
                              float *verify_logits8,
                              int out_accepted_ids[7], int *out_accepted_count,
                              int *out_next_id)
{
    if (!ss_ready(m) || !out_accepted_ids || !out_accepted_count || !out_next_id ||
        cur < 0 || cur >= VOCAB || max_accept < 1 ||
        m->pos <= 0 || m->context - m->pos < NL_SOLOSPEC_WIDTH)
        return -1;
    if (max_accept > NL_SOLOSPEC_WIDTH - 1) max_accept = NL_SOLOSPEC_WIDTH - 1;
    *out_accepted_count = 0;
    *out_next_id = -1;

    NLSoloSpec *ss = m->ss;
    int top_ids[SS_DEPTH][SS_TOPK];
    float top_lp[SS_DEPTH][SS_TOPK];
    int tree_tokens[NL_SOLOSPEC_WIDTH], tree_parents[NL_SOLOSPEC_WIDTH];
    int n_nodes = NL_SOLOSPEC_WIDTH;

    if (m->ss_draft_backend && m->ss_verify_tree_backend && m->ss_commit_tree_backend) {
        if (select_fn && !verify_logits8) return -1;
        ss_seed(m, cur, ss->carry, ss->ncarry);
        char err[256] = "";
        if (m->ss_draft_backend(m->step_ctx, &ss->residual[0][0], m->pos,
                                &ss->draft_hidden[0][0], &top_ids[0][0], &top_lp[0][0],
                                err, sizeof(err)) != 0) {
            fprintf(stderr, "Lightning SoloSpec draft failed: %s\n", *err ? err : "runtime error");
            return -1;
        }
        if (ss_score_tree(m, cur, top_ids, top_lp, ss->draft_hidden,
                          tree_tokens, tree_parents, &n_nodes) != 0)
            return -1;

        for (int i = 0; i < n_nodes; ++i)
            load_embedding(m, tree_tokens[i], ss->residual[i]);

        int best_ids[NL_SOLOSPEC_WIDTH];
        int top8_ids[NL_SOLOSPEC_WIDTH * NL_SOLOSPEC_CARRY];
        float top8_vals[NL_SOLOSPEC_WIDTH * NL_SOLOSPEC_CARRY];
        if (m->ss_verify_tree_backend(m->step_ctx, &ss->residual[0][0], m->pos,
                                      n_nodes, tree_parents, mask_chat, best_ids,
                                      select_fn ? verify_logits8 : NULL,
                                      top8_ids, top8_vals, err, sizeof(err)) != 0) {
            fprintf(stderr, "Lightning SoloSpec verify failed: %s\n", *err ? err : "runtime error");
            nl_reset(m);
            return -1;
        }
        if (!select_fn) {
            for (int i = 0; i < n_nodes; ++i) {
                if (best_ids[i] < 0 || best_ids[i] >= VOCAB) {
                    fprintf(stderr, "Lightning SoloSpec verify returned nonfinite/invalid logits\n");
                    nl_reset(m);
                    return -1;
                }
            }
        }

        int accepted_nodes[NL_SOLOSPEC_WIDTH];
        int cur_node = 0, accepted = 0, next_tok = -1;
        accepted_nodes[0] = 0;
        if (select_fn) {
            if (select_fn(select_ctx, verify_logits8, 0, &next_tok) != 0 ||
                next_tok < 0 || next_tok >= VOCAB) {
                nl_reset(m);
                return -1;
            }
        } else {
            next_tok = best_ids[0];
        }
        while (accepted < max_accept && next_tok != SS_EOS && next_tok != SS_IM_END &&
               !((mask_chat & 2) && next_tok == 13)) {
            int child = -1;
            for (int i = cur_node + 1; i < n_nodes; ++i) {
                if (tree_parents[i] == cur_node && tree_tokens[i] == next_tok) {
                    child = i;
                    break;
                }
            }
            if (child < 0) break;
            out_accepted_ids[accepted++] = next_tok;
            accepted_nodes[accepted] = child;
            cur_node = child;
            if (select_fn) {
                if (select_fn(select_ctx, verify_logits8 + (size_t)cur_node * VOCAB,
                              accepted, &next_tok) != 0 ||
                    next_tok < 0 || next_tok >= VOCAB) {
                    nl_reset(m);
                    return -1;
                }
            } else {
                next_tok = best_ids[cur_node];
            }
        }

        if (m->ss_commit_tree_backend(m->step_ctx, m->pos, accepted_nodes,
                                      accepted + 1, err, sizeof(err)) != 0) {
            fprintf(stderr, "Lightning SoloSpec commit failed: %s\n", *err ? err : "runtime error");
            nl_reset(m);
            return -1;
        }
        m->pos += accepted + 1;
        ss_extract_carry_from_tree(tree_parents, n_nodes, cur_node, top8_ids, top8_vals,
                                   ss->carry, &ss->ncarry);
        *out_accepted_count = accepted;
        *out_next_id = next_tok;
        return 0;
    }

    /* CPU reference path (only when no full Vulkan step backend is bound). */
    if (m->step_backend) return -1;
    float *draft_logits = (float *)malloc((size_t)SS_DEPTH * VOCAB * sizeof(float));
    if (!draft_logits) return -1;
    if (nl_solospec_draft_block(m, cur, ss->carry, ss->ncarry,
                                draft_logits, &ss->draft_hidden[0][0]) != 0) {
        free(draft_logits);
        return -1;
    }
    for (int d = 0; d < SS_DEPTH; ++d) {
        if (ss_top20_from_logits(draft_logits + (size_t)d * VOCAB,
                                 top_ids[d], top_lp[d]) != 0) {
            free(draft_logits);
            return -1;
        }
    }
    if (ss_score_tree(m, cur, top_ids, top_lp, ss->draft_hidden,
                      tree_tokens, tree_parents, &n_nodes) != 0) {
        free(draft_logits);
        return -1;
    }

    float *step_logits = (float *)malloc((size_t)VOCAB * sizeof(float));
    if (!step_logits) {
        free(draft_logits);
        return -1;
    }
    int cur_node = 0, accepted = 0, next_tok = -1;
    for (;;) {
        if (step(m, tree_tokens[cur_node], step_logits) != 0) {
            free(step_logits);
            free(draft_logits);
            return -1;
        }
        int best = -1;
        if (select_fn) {
            if (select_fn(select_ctx, step_logits, accepted, &best) != 0 ||
                best < 0 || best >= VOCAB) {
                free(step_logits);
                free(draft_logits);
                return -1;
            }
        } else {
            for (int v = 0; v < VOCAB; ++v) {
                if (!isfinite(step_logits[v])) {
                    free(step_logits);
                    free(draft_logits);
                    return -1;
                }
                if (mask_chat && v < SS_ADDED && v != SS_EOS && v != SS_IM_END &&
                    !((mask_chat & 2) && v == 13) &&
                    !((mask_chat & 4) && (v == 14 || v == 15)))
                    continue;
                if (best < 0 || step_logits[v] > step_logits[best]) best = v;
            }
        }
        if (best < 0) {
            free(step_logits);
            free(draft_logits);
            return -1;
        }
        next_tok = best;
        if (accepted >= max_accept || next_tok == SS_EOS || next_tok == SS_IM_END ||
            ((mask_chat & 2) && next_tok == 13))
            break;
        int child = -1;
        for (int i = cur_node + 1; i < n_nodes; ++i) {
            if (tree_parents[i] == cur_node && tree_tokens[i] == next_tok) {
                child = i;
                break;
            }
        }
        if (child < 0) break;
        out_accepted_ids[accepted++] = next_tok;
        cur_node = child;
    }
    free(step_logits);
    if (nl_solospec_extract_carry(draft_logits, SS_DEPTH, accepted,
                                  ss->carry, &ss->ncarry) != 0)
        ss->ncarry = 0;
    free(draft_logits);
    *out_accepted_count = accepted;
    *out_next_id = next_tok;
    return 0;
}

int nl_solospec_step_round(NLModel *m, int cur, int max_accept, int mask_chat,
                           int out_accepted_ids[7], int *out_accepted_count,
                           int *out_next_id)
{
    return nl_solospec_step_round_ex(m, cur, max_accept, mask_chat, NULL, NULL, NULL,
                                     out_accepted_ids, out_accepted_count, out_next_id);
}
