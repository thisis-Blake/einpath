/*
 * einpath_engine.c: fast C99 bitset tensor-network contraction path engine.
 *
 * Copyright 2026 Blake Jacobs
 * Licensed under the Apache License, Version 2.0.
 *
 * Implements:
 *   - Static hypergraph feature precomputation (double-BFS diameter/periphery,
 *     2D lazy-random-walk spectral coordinates, weighted label-propagation communities)
 *     over an O(edges) sparse adjacency (no dense n x n matrices)
 *   - Incremental 2-hop affected-neighborhood pair-feature caching (exact bitset
 *     hyperedge elimination and 1-hop lookahead, O(local_deg^2) per step)
 *   - Exact primal-graph elimination features (fill-in, simplicial merges, weighted
 *     min-degree elimination cliques) maintained incrementally inside the same cache
 *   - Frozen compact and primary nonlinear scoring rules plus arbitrary 24-weight and
 *     30-weight linear rules (the 30-weight rule also reads the primal-graph features)
 *   - Multi-start Gumbel-perturbed search with top-K=4 diverse post-DP tree selection
 *   - Exact k<=7 subset-DP local subtree reconfiguration with full SSA re-verification
 *
 * Bitsets are heap-allocated with a per-graph word width (ceil(n_indices / 64) words per
 * index mask and ceil(n_tensors / 64) words per tensor mask), so memory scales with the
 * actual network instead of a compile-time maximum. Every allocation is checked; inputs
 * beyond EINPATH_MAX_TENSORS / EINPATH_MAX_INDICES or with malformed CSR data are rejected
 * with an error code instead of being truncated.
 *
 * Work guard: before the pair cache or any rollout state is allocated, the engine counts the
 * tensor pairs that share an index and estimates the rollout work from the tensor adjacency
 * (see guard_work_estimate below). A dense hyperedge, a hub tensor touching thousands of
 * others, or thousands of disconnected pieces would otherwise cost gigabytes of pair cache or
 * hours of lookahead work, so such graphs are rejected with EINPATH_ERR_WORK_LIMIT and the
 * caller can fall back to a greedy path.
 */

/* clock_gettime/CLOCK_MONOTONIC are POSIX, not ISO C99: request them explicitly so a plain
 * `gcc -std=c99 -Wall -Wextra -Werror` build works without extra -D flags. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define EINPATH_EXPORT __declspec(dllexport)
#else
#include <time.h>
#define EINPATH_EXPORT __attribute__((visibility("default")))
#endif

#ifdef _MSC_VER
#include <intrin.h>
#define EP_RESTRICT __restrict
#define EP_ALWAYS_INLINE static __forceinline
static inline int ctz64(uint64_t x) {
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (int)idx;
}
static inline int ctz32(uint32_t x) {
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return (int)idx;
}
static inline int popcnt64(uint64_t x) {
    return (int)__popcnt64(x);
}
#else
#define EP_RESTRICT restrict
#define EP_ALWAYS_INLINE static inline __attribute__((always_inline))
static inline int ctz64(uint64_t x) { return __builtin_ctzll(x); }
static inline int ctz32(uint32_t x) { return __builtin_ctz(x); }
static inline int popcnt64(uint64_t x) { return __builtin_popcountll(x); }
#endif

#define EINPATH_ABI_VERSION   3
#define EINPATH_MAX_TENSORS   16384
#define EINPATH_MAX_INDICES   32768
#define NUM_FEATURES_V1       24
#define NUM_FEATURES          30
#define MAX_RECONF_K          7
#define TOP_K_RESTARTS        4

#define RULE_COMPACT    0
#define RULE_PRIMARY    1
#define RULE_LINEAR     2
/* Rule id 3 is reserved: it belonged to an experimental rule that was never released. */
#define RULE_LINEAR_X   4

#define MODE_SINGLE     0
#define MODE_MULTISTART 1

#define FLAG_NO_INCREMENTAL 1
/* Testing aid: validate the graph and run the work guard, then stop (no path is written). */
#define FLAG_GUARD_ONLY     2

#define EINPATH_OK               0
#define EINPATH_ERR_LIMITS       1
#define EINPATH_ERR_INVALID_TREE 2
#define EINPATH_ERR_BAD_RULE     3
#define EINPATH_ERR_OOM          4
#define EINPATH_ERR_BAD_INPUT    5
#define EINPATH_ERR_WORK_LIMIT   6

/* Work guard ceilings (see the file header). The pair ceiling keeps the pair cache under about
 * 60 MB. The work ceiling sits more than 8x above the largest estimate of any benchmark graph
 * (about 2.1e9, a 12,000-tensor sparse hypergraph); the slowest graphs it still admits take
 * roughly 20 to 30 seconds for one raw pass on a 2023 desktop CPU. */
#define EINPATH_MAX_PAIR_INCIDENCE  (UINT64_C(1) << 26) /* sum over indices of C(deg, 2) */
#define EINPATH_MAX_ADJ_PAIRS       (UINT64_C(1) << 20) /* distinct tensor pairs sharing an index */
#define EINPATH_MAX_WORK_ESTIMATE   (UINT64_C(1) << 34) /* guard_work_estimate() */

#define LOG10_2 (0.30102999566398119521)

typedef struct {
    int32_t n_tensors;
    int32_t n_indices;
    const int32_t *tensor_ptr;     /* length n_tensors + 1 */
    const int32_t *tensor_idx;     /* CSR index IDs per tensor */
    const int32_t *idx_dim;        /* length n_indices */
    const double  *idx_log2;       /* length n_indices */
    const uint8_t *idx_is_output;  /* length n_indices */
} EinpathGraphC;

typedef struct {
    int32_t err_code;
    int32_t restarts_run;
    int32_t reconf_swaps;
    int32_t valid_tree;
    double  log10_flops;
    double  log2_peak;
    double  log10_flops_raw;
    double  log2_peak_raw;
    double  mean_imbalance;
    double  mean_shared_nbr;
    double  early_peak_frac;
    double  wall_ms;
    int64_t pairs_scored;
    int64_t pairs_recomputed;
} EinpathOutC;

static inline double now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int initialized = 0;
    if (!initialized) {
        QueryPerformanceFrequency(&freq);
        initialized = 1;
    }
    LARGE_INTEGER counter;
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

/* SplitMix64 deterministic PRNG */
static inline uint64_t rng_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rng_uniform(uint64_t *state) {
    return ((double)(rng_next(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static inline double rng_gumbel(uint64_t *state) {
    double u = rng_uniform(state);
    if (u < 1e-12) u = 1e-12;
    if (u > 1.0 - 1e-12) u = 1.0 - 1e-12;
    return -log(-log(u));
}

static inline double log2_add(double a, double b) {
    if (a < -1e20) return b;
    if (b < -1e20) return a;
    if (a < b) { double t = a; a = b; b = t; }
    double d = b - a;
    if (d < -60.0) return a;
    return a + log2(1.0 + exp2(d));
}

static inline double log2_add3(double a, double b, double c) {
    return log2_add(log2_add(a, b), c);
}

/* =========================================================================
 * Checked allocation helpers
 * ========================================================================= */

static void *ep_malloc(size_t count, size_t elem) {
    if (count == 0) count = 1;
    if (elem != 0 && count > SIZE_MAX / elem) return NULL;
    return malloc(count * elem);
}

static void *ep_calloc(size_t count, size_t elem) {
    if (count == 0) count = 1;
    if (elem != 0 && count > SIZE_MAX / elem) return NULL;
    return calloc(count, elem);
}

/* =========================================================================
 * Dynamic-width bitset rows (row r of a matrix with stride nw lives at base + r * nw)
 * ========================================================================= */

static inline uint64_t *bs_row(uint64_t *base, int row, int nw) {
    return base + (size_t)row * (size_t)nw;
}

static inline const uint64_t *bs_crow(const uint64_t *base, int row, int nw) {
    return base + (size_t)row * (size_t)nw;
}

static inline void bs_zero(uint64_t *m, int nw) {
    for (int i = 0; i < nw; ++i) m[i] = 0ULL;
}

static inline void bs_copy(uint64_t *EP_RESTRICT dst, const uint64_t *EP_RESTRICT src, int nw) {
    for (int i = 0; i < nw; ++i) dst[i] = src[i];
}

static inline void bs_set(uint64_t *m, int bit) {
    m[bit >> 6] |= (1ULL << (bit & 63));
}

static inline void bs_clear(uint64_t *m, int bit) {
    m[bit >> 6] &= ~(1ULL << (bit & 63));
}

static inline int bs_test(const uint64_t *m, int bit) {
    return (int)((m[bit >> 6] >> (bit & 63)) & 1ULL);
}

static inline int bs_any_and(const uint64_t *a, const uint64_t *b, int nw) {
    uint64_t acc = 0ULL;
    for (int i = 0; i < nw; ++i) acc |= (a[i] & b[i]);
    return acc != 0ULL;
}

static inline int bs_equal(const uint64_t *a, const uint64_t *b, int nw) {
    uint64_t diff = 0ULL;
    for (int i = 0; i < nw; ++i) diff |= (a[i] ^ b[i]);
    return diff == 0ULL;
}

static inline int bs_popcount(const uint64_t *m, int nw) {
    int c = 0;
    for (int w = 0; w < nw; ++w) c += popcnt64(m[w]);
    return c;
}

static inline double bs_sum_log2(const uint64_t *m, int nw, const double *idx_log2) {
    double s = 0.0;
    for (int w = 0; w < nw; ++w) {
        uint64_t x = m[w];
        int base = w << 6;
        while (x) {
            int b = ctz64(x);
            s += idx_log2[base + b];
            x &= (x - 1ULL);
        }
    }
    return s;
}

static inline double bs_sum_log2_fast(const uint64_t *m, int nw, const double *idx_log2, int all_one) {
    if (all_one) return (double)bs_popcount(m, nw);
    return bs_sum_log2(m, nw, idx_log2);
}

static int cmp_int32_asc(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a;
    int32_t y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

/* =========================================================================
 * Static Hypergraph Feature Precomputation
 * ========================================================================= */

typedef struct {
    int32_t n;
    int32_t m;
    int32_t nw;
    int32_t ntw;
    int32_t all_log2_one;
    double  ctx_uniform_hyper;   /* uniform index dims x fraction of hyperedges (deg >= 3) */
    uint64_t *init_legs;         /* n * nw */
    uint64_t *init_adj;          /* n * ntw */
    uint64_t *output_mask;       /* nw */
    double  *init_log2_size;     /* n */
    int32_t *init_deg;           /* m (>= 1 element) */
    double  *x1;                 /* n */
    double  *x2;                 /* n */
    double  *periph;             /* n */
    double  *axis_pos;           /* n */
    int32_t *comm;               /* n */
} PrecompGraph;

static void precomp_free(PrecompGraph *pg) {
    if (!pg) return;
    free(pg->init_legs);
    free(pg->init_adj);
    free(pg->output_mask);
    free(pg->init_log2_size);
    free(pg->init_deg);
    free(pg->x1);
    free(pg->x2);
    free(pg->periph);
    free(pg->axis_pos);
    free(pg->comm);
    memset(pg, 0, sizeof(*pg));
}

static int precomp_alloc(PrecompGraph *pg, int n, int m, int nw, int ntw) {
    memset(pg, 0, sizeof(*pg));
    pg->init_legs = (uint64_t *)ep_calloc((size_t)n * (size_t)nw, sizeof(uint64_t));
    pg->init_adj = (uint64_t *)ep_calloc((size_t)n * (size_t)ntw, sizeof(uint64_t));
    pg->output_mask = (uint64_t *)ep_calloc((size_t)nw, sizeof(uint64_t));
    pg->init_log2_size = (double *)ep_malloc((size_t)n, sizeof(double));
    pg->init_deg = (int32_t *)ep_calloc((size_t)m, sizeof(int32_t));
    pg->x1 = (double *)ep_malloc((size_t)n, sizeof(double));
    pg->x2 = (double *)ep_malloc((size_t)n, sizeof(double));
    pg->periph = (double *)ep_malloc((size_t)n, sizeof(double));
    pg->axis_pos = (double *)ep_malloc((size_t)n, sizeof(double));
    pg->comm = (int32_t *)ep_malloc((size_t)n, sizeof(int32_t));
    if (!pg->init_legs || !pg->init_adj || !pg->output_mask || !pg->init_log2_size ||
        !pg->init_deg || !pg->x1 || !pg->x2 || !pg->periph || !pg->axis_pos || !pg->comm) {
        precomp_free(pg);
        return EINPATH_ERR_OOM;
    }
    return EINPATH_OK;
}

/* Rollout work estimate for the work guard, in units of roughly one 64-bit word operation.
 *  - Lookahead: a tensor with d neighbours takes part in about d merges, and each merge
 *    re-scores about d pairs whose 1-hop lookahead visits about d neighbours of up to nw words,
 *    so the estimate is the sum over tensors of d^3 * max(1, nw / 8).
 *  - Scanning: every step scores every cached pair, n * pairs.
 *  - Outer products: with c disconnected pieces the last phase scores every pair of the c
 *    remaining tensors at every step, C(c, 3) full feature evaluations of 8 * nw + 2 * ntw + 64.
 * Every term fits comfortably in 64 bits at the engine limits. `queue` and `mark` are scratch
 * arrays of n entries. The pure-Python engine computes the same integer. */
static uint64_t guard_work_estimate(int n, int nw, int ntw, const int32_t *nbr_ptr,
                                    const int32_t *nbr, int32_t *queue, int32_t *mark) {
    uint64_t wf = (uint64_t)(nw / 8);
    if (wf < 1) wf = 1;
    uint64_t look = 0;
    for (int u = 0; u < n; ++u) {
        uint64_t d = (uint64_t)(nbr_ptr[u + 1] - nbr_ptr[u]);
        look += d * d * d;
    }
    uint64_t pairs = (uint64_t)nbr_ptr[n] / 2;
    uint64_t comp = 0;
    for (int u = 0; u < n; ++u) mark[u] = 0;
    for (int s = 0; s < n; ++s) {
        if (mark[s]) continue;
        comp++;
        int qh = 0, qt = 0;
        mark[s] = 1;
        queue[qt++] = s;
        while (qh < qt) {
            int u = queue[qh++];
            for (int k = nbr_ptr[u]; k < nbr_ptr[u + 1]; ++k) {
                int v = nbr[k];
                if (!mark[v]) {
                    mark[v] = 1;
                    queue[qt++] = v;
                }
            }
        }
    }
    uint64_t outer = (comp >= 3) ? (comp * (comp - 1) * (comp - 2) / 6) : 0;
    return look * wf + (uint64_t)n * pairs + outer * (uint64_t)(8 * nw + 2 * ntw + 64);
}

static int compute_static_features(const EinpathGraphC *g, PrecompGraph *pg) {
    int n = g->n_tensors;
    int m = g->n_indices;
    int nw = (m + 63) >> 6;
    if (nw < 1) nw = 1;
    int ntw = (n + 63) >> 6;
    if (ntw < 1) ntw = 1;

    int arc = precomp_alloc(pg, n, m, nw, ntw);
    if (arc != EINPATH_OK) return arc;
    pg->n = n;
    pg->m = m;
    pg->nw = nw;
    pg->ntw = ntw;

    int all_one = 1;
    bs_zero(pg->output_mask, nw);
    for (int e = 0; e < m; ++e) {
        pg->init_deg[e] = 0;
        if (g->idx_is_output[e]) bs_set(pg->output_mask, e);
        if (g->idx_log2[e] != 1.0) all_one = 0;
    }
    pg->all_log2_one = all_one;

    int32_t total_inc = 0;
    for (int u = 0; u < n; ++u) {
        uint64_t *lu = bs_row(pg->init_legs, u, nw);
        int beg = g->tensor_ptr[u];
        int end = g->tensor_ptr[u + 1];
        for (int p = beg; p < end; ++p) {
            int e = g->tensor_idx[p];
            if (!bs_test(lu, e)) {
                bs_set(lu, e);
                pg->init_deg[e]++;
                total_inc++;
            }
        }
        pg->init_log2_size[u] = bs_sum_log2_fast(lu, nw, g->idx_log2, all_one);
    }

    /* Global regime context: uniform index dimensions x fraction of non-output hyperedges */
    {
        int uniform = (m > 0) ? 1 : 0;
        for (int e = 1; e < m; ++e) {
            if (g->idx_log2[e] != g->idx_log2[0]) { uniform = 0; break; }
        }
        int n_inner = 0, n_hyper = 0;
        for (int e = 0; e < m; ++e) {
            if (g->idx_is_output[e]) continue;
            n_inner++;
            if (pg->init_deg[e] >= 3) n_hyper++;
        }
        pg->ctx_uniform_hyper = (uniform && n_inner > 0) ? ((double)n_hyper / (double)n_inner) : 0.0;
    }

    /* Work guard, step 1: building the tensor adjacency below costs about sum_e C(deg_e, 2). */
    {
        uint64_t pair_inc = 0;
        for (int e = 0; e < m; ++e) {
            uint64_t d = (uint64_t)pg->init_deg[e];
            if (d >= 2) pair_inc += d * (d - 1) / 2;
        }
        if (pair_inc > EINPATH_MAX_PAIR_INCIDENCE) {
            precomp_free(pg);
            return EINPATH_ERR_WORK_LIMIT;
        }
    }

    int rc = EINPATH_OK;
    int32_t *inc_ptr = (int32_t *)ep_malloc((size_t)m + 1, sizeof(int32_t));
    int32_t *inc_cur = (int32_t *)ep_malloc((size_t)m + 1, sizeof(int32_t));
    int32_t *inc_ten = (int32_t *)ep_malloc((size_t)(total_inc > 0 ? total_inc : 1), sizeof(int32_t));
    double  *acc = (double *)ep_malloc((size_t)n, sizeof(double));
    int32_t *mark = (int32_t *)ep_malloc((size_t)n, sizeof(int32_t));
    int32_t *touched = (int32_t *)ep_malloc((size_t)n, sizeof(int32_t));
    int32_t *up_ptr = (int32_t *)ep_malloc((size_t)n + 1, sizeof(int32_t));
    int32_t *nbr_ptr = (int32_t *)ep_malloc((size_t)n + 1, sizeof(int32_t));
    int32_t *nbr_cur = (int32_t *)ep_malloc((size_t)n + 1, sizeof(int32_t));
    double  *work_d = (double *)ep_malloc((size_t)n * 6, sizeof(double));
    int32_t *work_i = (int32_t *)ep_malloc((size_t)n * 5, sizeof(int32_t));
    int32_t *up_nbr = NULL;
    double  *up_w = NULL;
    int32_t *nbr = NULL;
    double  *nbrw = NULL;
    size_t up_cap = 0, up_len = 0;
    if (!inc_ptr || !inc_cur || !inc_ten || !acc || !mark || !touched || !up_ptr ||
        !nbr_ptr || !nbr_cur || !work_d || !work_i) {
        rc = EINPATH_ERR_OOM;
        goto cleanup;
    }

    /* Index -> tensor incidence CSR (tensors in ascending order per index) */
    inc_ptr[0] = 0;
    for (int e = 0; e < m; ++e) {
        inc_cur[e] = inc_ptr[e];
        inc_ptr[e + 1] = inc_ptr[e] + pg->init_deg[e];
    }
    for (int u = 0; u < n; ++u) {
        const uint64_t *lu = bs_crow(pg->init_legs, u, nw);
        for (int ww = 0; ww < nw; ++ww) {
            uint64_t x = lu[ww];
            int base = ww << 6;
            while (x) {
                int b = ctz64(x);
                int e = base + b;
                inc_ten[inc_cur[e]++] = u;
                x &= (x - 1ULL);
            }
        }
    }

    /* Upper-triangular weighted adjacency rows. For every pair (u < v) the weight accumulates
     * idx_log2[e] / (deg(e) - 1) over shared indices in ascending e, exactly as a dense matrix
     * filled index-by-index would, but in O(edges) memory. */
    for (int u = 0; u < n; ++u) mark[u] = -1;
    up_cap = (size_t)n * 4 + 16;
    up_nbr = (int32_t *)ep_malloc(up_cap, sizeof(int32_t));
    up_w = (double *)ep_malloc(up_cap, sizeof(double));
    if (!up_nbr || !up_w) {
        rc = EINPATH_ERR_OOM;
        goto cleanup;
    }
    up_ptr[0] = 0;
    for (int u = 0; u < n; ++u) {
        int nt = 0;
        const uint64_t *lu = bs_crow(pg->init_legs, u, nw);
        for (int ww = 0; ww < nw; ++ww) {
            uint64_t x = lu[ww];
            int base = ww << 6;
            while (x) {
                int b = ctz64(x);
                int e = base + b;
                x &= (x - 1ULL);
                int d = pg->init_deg[e];
                if (d < 2) continue;
                double wt = g->idx_log2[e] / (double)(d - 1);
                for (int i = inc_ptr[e]; i < inc_ptr[e + 1]; ++i) {
                    int v = inc_ten[i];
                    if (v <= u) continue;
                    if (mark[v] != u) {
                        mark[v] = u;
                        acc[v] = 0.0;
                        touched[nt++] = v;
                    }
                    acc[v] += wt;
                }
            }
        }
        if (nt > 1) qsort(touched, (size_t)nt, sizeof(int32_t), cmp_int32_asc);
        if (up_len + (size_t)nt > up_cap) {
            size_t new_cap = up_cap * 2;
            while (new_cap < up_len + (size_t)nt) new_cap *= 2;
            int32_t *nn = (int32_t *)realloc(up_nbr, new_cap * sizeof(int32_t));
            if (!nn) { rc = EINPATH_ERR_OOM; goto cleanup; }
            up_nbr = nn;
            double *nwv = (double *)realloc(up_w, new_cap * sizeof(double));
            if (!nwv) { rc = EINPATH_ERR_OOM; goto cleanup; }
            up_w = nwv;
            up_cap = new_cap;
        }
        for (int k = 0; k < nt; ++k) {
            int v = touched[k];
            if (acc[v] > 0.0) {
                up_nbr[up_len] = v;
                up_w[up_len] = acc[v];
                up_len++;
            }
        }
        /* Work guard, step 2: the pair cache needs one entry per adjacent tensor pair, and that
         * count never grows during a rollout, so this also bounds the cache for the whole run. */
        if ((uint64_t)up_len > EINPATH_MAX_ADJ_PAIRS) { rc = EINPATH_ERR_WORK_LIMIT; goto cleanup; }
        if (up_len > (size_t)INT32_MAX / 2) { rc = EINPATH_ERR_LIMITS; goto cleanup; }
        up_ptr[u + 1] = (int32_t)up_len;
    }

    /* Symmetric CSR with ascending neighbor order per row */
    double  *deg_w = work_d;
    double  *v1 = work_d + (size_t)n;
    double  *v2 = work_d + (size_t)n * 2;
    double  *nxt = work_d + (size_t)n * 3;
    double  *pi = work_d + (size_t)n * 4;
    int32_t *dist_a = work_i;
    int32_t *dist_b = work_i + (size_t)n;
    int32_t *q = work_i + (size_t)n * 2;
    int32_t *tmp_d = work_i + (size_t)n * 3;
    int32_t *ord = work_i + (size_t)n * 4;

    for (int u = 0; u <= n; ++u) nbr_ptr[u] = 0;
    for (int u = 0; u < n; ++u) {
        for (int k = up_ptr[u]; k < up_ptr[u + 1]; ++k) {
            nbr_ptr[u + 1]++;
            nbr_ptr[up_nbr[k] + 1]++;
        }
    }
    for (int u = 0; u < n; ++u) nbr_ptr[u + 1] += nbr_ptr[u];
    nbr = (int32_t *)ep_malloc((size_t)nbr_ptr[n], sizeof(int32_t));
    nbrw = (double *)ep_malloc((size_t)nbr_ptr[n], sizeof(double));
    if (!nbr || !nbrw) {
        rc = EINPATH_ERR_OOM;
        goto cleanup;
    }
    for (int u = 0; u < n; ++u) {
        nbr_cur[u] = nbr_ptr[u];
        deg_w[u] = 0.0;
    }
    for (int u = 0; u < n; ++u) {
        uint64_t *adj_u = bs_row(pg->init_adj, u, ntw);
        for (int k = up_ptr[u]; k < up_ptr[u + 1]; ++k) {
            int v = up_nbr[k];
            double w_uv = up_w[k];
            deg_w[u] += w_uv;
            deg_w[v] += w_uv;
            nbr[nbr_cur[u]] = v;
            nbrw[nbr_cur[u]++] = w_uv;
            nbr[nbr_cur[v]] = u;
            nbrw[nbr_cur[v]++] = w_uv;
            bs_set(adj_u, v);
            bs_set(bs_row(pg->init_adj, v, ntw), u);
        }
    }

    /* Work guard, step 3: estimated rollout work (dist_a and q are free scratch until the BFS) */
    if (guard_work_estimate(n, nw, ntw, nbr_ptr, nbr, q, dist_a) > EINPATH_MAX_WORK_ESTIMATE) {
        rc = EINPATH_ERR_WORK_LIMIT;
        goto cleanup;
    }

    /* 1. Double-BFS peripheral eccentricity & diameter sweep coordinate */
    for (int u = 0; u < n; ++u) { dist_a[u] = -1; dist_b[u] = -1; }

    int start = 0;
    for (int u = 1; u < n; ++u) {
        if (deg_w[u] < deg_w[start] - 1e-12 ||
            (fabs(deg_w[u] - deg_w[start]) <= 1e-12 && pg->init_log2_size[u] < pg->init_log2_size[start])) {
            start = u;
        }
    }

    int qh = 0, qt = 0;
    for (int u = 0; u < n; ++u) tmp_d[u] = -1;
    tmp_d[start] = 0;
    q[qt++] = start;
    int pole_a = start;
    while (qh < qt) {
        int u = q[qh++];
        pole_a = u;
        for (int k = nbr_ptr[u]; k < nbr_ptr[u + 1]; ++k) {
            int v = nbr[k];
            if (tmp_d[v] < 0) {
                tmp_d[v] = tmp_d[u] + 1;
                q[qt++] = v;
            }
        }
    }

    qh = 0; qt = 0;
    dist_a[pole_a] = 0;
    q[qt++] = pole_a;
    int pole_b = pole_a;
    while (qh < qt) {
        int u = q[qh++];
        pole_b = u;
        for (int k = nbr_ptr[u]; k < nbr_ptr[u + 1]; ++k) {
            int v = nbr[k];
            if (dist_a[v] < 0) {
                dist_a[v] = dist_a[u] + 1;
                q[qt++] = v;
            }
        }
    }
    int diam = dist_a[pole_b];
    if (diam < 1) diam = 1;

    qh = 0; qt = 0;
    dist_b[pole_b] = 0;
    q[qt++] = pole_b;
    while (qh < qt) {
        int u = q[qh++];
        for (int k = nbr_ptr[u]; k < nbr_ptr[u + 1]; ++k) {
            int v = nbr[k];
            if (dist_b[v] < 0) {
                dist_b[v] = dist_b[u] + 1;
                q[qt++] = v;
            }
        }
    }

    for (int u = 0; u < n; ++u) {
        int da = dist_a[u] >= 0 ? dist_a[u] : diam;
        int db = dist_b[u] >= 0 ? dist_b[u] : diam;
        int mx = da > db ? da : db;
        pg->periph[u] = (double)mx / (double)diam;
        pg->axis_pos[u] = (double)(da - db) / (double)diam;
    }

    /* 2. 2D Spectral Coordinates via lazy random walk M = 0.5*(I + D^-1 W) */
    double pi_sum = 0.0;
    for (int u = 0; u < n; ++u) {
        pi[u] = deg_w[u] > 1e-9 ? deg_w[u] : 1.0;
        pi_sum += pi[u];
    }
    for (int u = 0; u < n; ++u) pi[u] /= pi_sum;

    for (int u = 0; u < n; ++u) {
        v1[u] = pg->axis_pos[u] + 0.07 * sin((double)(u + 1) * 1.6180339887);
        v2[u] = (pg->periph[u] - 0.75) + 0.13 * cos((double)(u + 1) * 2.7182818284);
    }

    for (int it = 0; it < 28; ++it) {
        double mean1 = 0.0;
        for (int u = 0; u < n; ++u) mean1 += pi[u] * v1[u];
        double norm1 = 0.0;
        for (int u = 0; u < n; ++u) {
            v1[u] -= mean1;
            norm1 += pi[u] * v1[u] * v1[u];
        }
        norm1 = sqrt(norm1);
        if (norm1 > 1e-12) {
            for (int u = 0; u < n; ++u) v1[u] /= norm1;
        }
        for (int u = 0; u < n; ++u) {
            if (deg_w[u] > 1e-9) {
                double s = 0.0;
                for (int k = nbr_ptr[u]; k < nbr_ptr[u + 1]; ++k) {
                    s += nbrw[k] * v1[nbr[k]];
                }
                nxt[u] = 0.5 * v1[u] + 0.5 * (s / deg_w[u]);
            } else {
                nxt[u] = v1[u];
            }
        }
        for (int u = 0; u < n; ++u) v1[u] = nxt[u];
    }
    {
        double mean1 = 0.0, norm1 = 0.0;
        for (int u = 0; u < n; ++u) mean1 += pi[u] * v1[u];
        for (int u = 0; u < n; ++u) { v1[u] -= mean1; norm1 += pi[u] * v1[u] * v1[u]; }
        norm1 = sqrt(norm1);
        if (norm1 > 1e-12) {
            for (int u = 0; u < n; ++u) v1[u] /= norm1;
        }
        double corr = 0.0;
        for (int u = 0; u < n; ++u) corr += v1[u] * pg->axis_pos[u];
        if (corr < 0.0) {
            for (int u = 0; u < n; ++u) v1[u] = -v1[u];
        }
    }

    for (int it = 0; it < 28; ++it) {
        double mean2 = 0.0, proj12 = 0.0;
        for (int u = 0; u < n; ++u) {
            mean2 += pi[u] * v2[u];
            proj12 += pi[u] * v1[u] * v2[u];
        }
        double norm2 = 0.0;
        for (int u = 0; u < n; ++u) {
            v2[u] = v2[u] - mean2 - proj12 * v1[u];
            norm2 += pi[u] * v2[u] * v2[u];
        }
        norm2 = sqrt(norm2);
        if (norm2 > 1e-12) {
            for (int u = 0; u < n; ++u) v2[u] /= norm2;
        }
        for (int u = 0; u < n; ++u) {
            if (deg_w[u] > 1e-9) {
                double s = 0.0;
                for (int k = nbr_ptr[u]; k < nbr_ptr[u + 1]; ++k) {
                    s += nbrw[k] * v2[nbr[k]];
                }
                nxt[u] = 0.5 * v2[u] + 0.5 * (s / deg_w[u]);
            } else {
                nxt[u] = v2[u];
            }
        }
        for (int u = 0; u < n; ++u) v2[u] = nxt[u];
    }
    {
        double mean2 = 0.0, proj12 = 0.0, norm2 = 0.0;
        for (int u = 0; u < n; ++u) {
            mean2 += pi[u] * v2[u];
            proj12 += pi[u] * v1[u] * v2[u];
        }
        for (int u = 0; u < n; ++u) {
            v2[u] = v2[u] - mean2 - proj12 * v1[u];
            norm2 += pi[u] * v2[u] * v2[u];
        }
        norm2 = sqrt(norm2);
        if (norm2 > 1e-12) {
            for (int u = 0; u < n; ++u) v2[u] /= norm2;
        }
    }
    for (int u = 0; u < n; ++u) {
        pg->x1[u] = v1[u];
        pg->x2[u] = v2[u];
    }

    /* 3. Fast Weighted Label Propagation Communities */
    {
        int n_comm = (int)sqrt((double)n);
        if (n_comm < 2) n_comm = 2;
        if (n_comm > 12) n_comm = 12;
        for (int u = 0; u < n; ++u) ord[u] = u;
        for (int i = 1; i < n; ++i) {
            int key = ord[i];
            int j = i - 1;
            while (j >= 0 && pg->x1[ord[j]] > pg->x1[key]) {
                ord[j + 1] = ord[j];
                j--;
            }
            ord[j + 1] = key;
        }
        for (int i = 0; i < n; ++i) {
            pg->comm[ord[i]] = (int32_t)(((int64_t)i * (int64_t)n_comm) / (int64_t)n);
        }

        double c_wt[16];
        int32_t c_sz[16];
        for (int pass = 0; pass < 4; ++pass) {
            for (int c = 0; c < n_comm; ++c) c_sz[c] = 0;
            for (int u = 0; u < n; ++u) c_sz[pg->comm[u]]++;
            int max_csz = (2 * n) / n_comm + 2;
            for (int ii = 0; ii < n; ++ii) {
                int u = ord[(pass & 1) ? (n - 1 - ii) : ii];
                int cur_c = pg->comm[u];
                for (int c = 0; c < n_comm; ++c) c_wt[c] = 0.0;
                for (int k = nbr_ptr[u]; k < nbr_ptr[u + 1]; ++k) {
                    c_wt[pg->comm[nbr[k]]] += nbrw[k];
                }
                int best_c = cur_c;
                double best_score = c_wt[cur_c] / sqrt((double)(c_sz[cur_c] > 1 ? c_sz[cur_c] : 1));
                for (int c = 0; c < n_comm; ++c) {
                    if (c == cur_c) continue;
                    if (c_sz[c] >= max_csz) continue;
                    double sc = c_wt[c] / sqrt((double)(c_sz[c] + 1));
                    if (sc > best_score + 1e-9) {
                        best_score = sc;
                        best_c = c;
                    }
                }
                if (best_c != cur_c) {
                    c_sz[cur_c]--;
                    c_sz[best_c]++;
                    pg->comm[u] = best_c;
                }
            }
        }
    }

cleanup:
    free(inc_ptr);
    free(inc_cur);
    free(inc_ten);
    free(acc);
    free(mark);
    free(touched);
    free(up_ptr);
    free(up_nbr);
    free(up_w);
    free(nbr_ptr);
    free(nbr_cur);
    free(nbr);
    free(nbrw);
    free(work_d);
    free(work_i);
    if (rc != EINPATH_OK) precomp_free(pg);
    return rc;
}

/* =========================================================================
 * Binary Contraction Tree + Exact k<=7 Subtree DP Reconfiguration
 * ========================================================================= */

typedef struct {
    int32_t n_leaves;
    int32_t root;
    int32_t nw;
    int32_t *left;       /* 2n */
    int32_t *right;      /* 2n */
    int32_t *parent;     /* 2n */
    int32_t *mass;       /* 2n */
    uint64_t *legs;      /* 2n * nw */
    double  *log2_size;  /* 2n */
    double  *log2_flops; /* 2n */
    double  total_log2_flops;
    double  peak_log2_size;
} ContractionTreeC;

static void tree_free(ContractionTreeC *tr) {
    free(tr->left);
    free(tr->right);
    free(tr->parent);
    free(tr->mass);
    free(tr->legs);
    free(tr->log2_size);
    free(tr->log2_flops);
    memset(tr, 0, sizeof(*tr));
}

static int tree_alloc(ContractionTreeC *tr, int n, int nw) {
    memset(tr, 0, sizeof(*tr));
    size_t nn = (size_t)n * 2;
    tr->nw = nw;
    tr->left = (int32_t *)ep_malloc(nn, sizeof(int32_t));
    tr->right = (int32_t *)ep_malloc(nn, sizeof(int32_t));
    tr->parent = (int32_t *)ep_malloc(nn, sizeof(int32_t));
    tr->mass = (int32_t *)ep_malloc(nn, sizeof(int32_t));
    tr->legs = (uint64_t *)ep_malloc(nn * (size_t)nw, sizeof(uint64_t));
    tr->log2_size = (double *)ep_malloc(nn, sizeof(double));
    tr->log2_flops = (double *)ep_malloc(nn, sizeof(double));
    if (!tr->left || !tr->right || !tr->parent || !tr->mass || !tr->legs ||
        !tr->log2_size || !tr->log2_flops) {
        tree_free(tr);
        return EINPATH_ERR_OOM;
    }
    return EINPATH_OK;
}

/* Scratch shared by tree construction, DP reconfiguration, and SSA emission */
typedef struct {
    int32_t  *rem_cnt;   /* m */
    uint8_t  *active;    /* 2n */
    uint64_t *rows;      /* 2 * nw */
    uint64_t *sub_uni;   /* (1 << MAX_RECONF_K) * nw */
    uint64_t *res_legs;  /* (1 << MAX_RECONF_K) * nw */
    int32_t  *stk_node;  /* 2n */
    uint8_t  *stk_state; /* 2n */
    int32_t  *id_of;     /* 2n */
} TreeWork;

static void treework_free(TreeWork *tw) {
    free(tw->rem_cnt);
    free(tw->active);
    free(tw->rows);
    free(tw->sub_uni);
    free(tw->res_legs);
    free(tw->stk_node);
    free(tw->stk_state);
    free(tw->id_of);
    memset(tw, 0, sizeof(*tw));
}

static int treework_alloc(TreeWork *tw, int n, int m, int nw) {
    memset(tw, 0, sizeof(*tw));
    size_t nn = (size_t)n * 2;
    tw->rem_cnt = (int32_t *)ep_malloc((size_t)m, sizeof(int32_t));
    tw->active = (uint8_t *)ep_malloc(nn, sizeof(uint8_t));
    tw->rows = (uint64_t *)ep_malloc((size_t)nw * 2, sizeof(uint64_t));
    tw->sub_uni = (uint64_t *)ep_malloc((size_t)nw << MAX_RECONF_K, sizeof(uint64_t));
    tw->res_legs = (uint64_t *)ep_malloc((size_t)nw << MAX_RECONF_K, sizeof(uint64_t));
    tw->stk_node = (int32_t *)ep_malloc(nn, sizeof(int32_t));
    tw->stk_state = (uint8_t *)ep_malloc(nn, sizeof(uint8_t));
    tw->id_of = (int32_t *)ep_malloc(nn, sizeof(int32_t));
    if (!tw->rem_cnt || !tw->active || !tw->rows || !tw->sub_uni || !tw->res_legs ||
        !tw->stk_node || !tw->stk_state || !tw->id_of) {
        treework_free(tw);
        return EINPATH_ERR_OOM;
    }
    return EINPATH_OK;
}

static void tree_recompute_metrics(const ContractionTreeC *tr, double *out_log10_flops, double *out_peak_log2) {
    int n = tr->n_leaves;
    double tot_f = -1e30;
    double peak = 0.0;
    for (int i = 0; i < n; ++i) {
        if (tr->log2_size[i] > peak) peak = tr->log2_size[i];
    }
    for (int p = n; p < 2 * n - 1; ++p) {
        tot_f = log2_add(tot_f, tr->log2_flops[p]);
        if (tr->log2_size[p] > peak) peak = tr->log2_size[p];
    }
    *out_log10_flops = (tot_f > -1e20) ? (tot_f * LOG10_2) : 0.0;
    *out_peak_log2 = peak;
}

static int tree_build_from_ssa(
    const EinpathGraphC *g,
    const PrecompGraph *pg,
    TreeWork *tw,
    const int32_t *ssa_u,
    const int32_t *ssa_v,
    ContractionTreeC *tr
) {
    int n = pg->n;
    int m = pg->m;
    int nw = pg->nw;
    int all_one = pg->all_log2_one;
    tr->n_leaves = n;

    int32_t *rem_cnt = tw->rem_cnt;
    uint8_t *active = tw->active;
    uint64_t *uni = tw->rows;
    for (int e = 0; e < m; ++e) rem_cnt[e] = pg->init_deg[e];
    for (int i = 0; i < 2 * n - 1; ++i) {
        tr->left[i] = -1;
        tr->right[i] = -1;
        tr->parent[i] = -1;
        active[i] = 0;
    }
    for (int i = 0; i < n; ++i) {
        bs_copy(bs_row(tr->legs, i, nw), bs_crow(pg->init_legs, i, nw), nw);
        tr->log2_size[i] = pg->init_log2_size[i];
        tr->log2_flops[i] = -1e30;
        tr->mass[i] = 1;
        active[i] = 1;
    }

    for (int step = 0; step < n - 1; ++step) {
        int u = ssa_u[step];
        int v = ssa_v[step];
        int p = n + step;
        if (u < 0 || u >= p || v < 0 || v >= p || u == v || !active[u] || !active[v]) {
            return EINPATH_ERR_INVALID_TREE;
        }
        active[u] = 0;
        active[v] = 0;
        active[p] = 1;
        tr->left[p] = u;
        tr->right[p] = v;
        tr->parent[u] = p;
        tr->parent[v] = p;
        tr->mass[p] = tr->mass[u] + tr->mass[v];

        const uint64_t *lu = bs_crow(tr->legs, u, nw);
        const uint64_t *lv = bs_crow(tr->legs, v, nw);
        uint64_t *out_m = bs_row(tr->legs, p, nw);
        for (int w = 0; w < nw; ++w) uni[w] = lu[w] | lv[w];
        bs_zero(out_m, nw);
        tr->log2_flops[p] = bs_sum_log2_fast(uni, nw, g->idx_log2, all_one);

        for (int w = 0; w < nw; ++w) {
            uint64_t x = uni[w];
            int base = w << 6;
            while (x) {
                int b = ctz64(x);
                int e = base + b;
                int in_u = (int)((lu[w] >> b) & 1ULL);
                int in_v = (int)((lv[w] >> b) & 1ULL);
                int cnt_uv = in_u + in_v;
                int keep = g->idx_is_output[e] || (rem_cnt[e] > cnt_uv);
                rem_cnt[e] = rem_cnt[e] - cnt_uv + (keep ? 1 : 0);
                if (keep) bs_set(out_m, e);
                x &= (x - 1ULL);
            }
        }
        tr->log2_size[p] = bs_sum_log2_fast(out_m, nw, g->idx_log2, all_one);
    }

    tr->root = 2 * n - 2;
    if (!bs_equal(bs_crow(tr->legs, tr->root, nw), pg->output_mask, nw)) {
        return EINPATH_ERR_INVALID_TREE;
    }
    double l10 = 0.0, pk = 0.0;
    tree_recompute_metrics(tr, &l10, &pk);
    tr->total_log2_flops = l10 / LOG10_2;
    tr->peak_log2_size = pk;
    return EINPATH_OK;
}

typedef struct {
    int32_t next_slot;
    int32_t root_id;
    int32_t k;
    int32_t nw;
    int32_t all_one;
    const int32_t *sub_leaves;
    const int32_t *internal_pool;
    const int32_t *best_a;
    const uint64_t *res_legs;
    const double  *res_log2_size;
    const double  *idx_log2;
    uint64_t *tmp;
    ContractionTreeC *tr;
} ReconstructCtx;

static int reconstruct_dp_subtree(ReconstructCtx *ctx, int mask, int is_top) {
    if ((mask & (mask - 1)) == 0) {
        int i = ctz32((uint32_t)mask);
        return ctx->sub_leaves[i];
    }
    int a = ctx->best_a[mask];
    int b = mask ^ a;
    int nid = is_top ? ctx->root_id : ctx->internal_pool[ctx->next_slot++];
    int lc = reconstruct_dp_subtree(ctx, a, 0);
    int rc = reconstruct_dp_subtree(ctx, b, 0);
    ContractionTreeC *tr = ctx->tr;
    int nw = ctx->nw;
    tr->left[nid] = lc;
    tr->right[nid] = rc;
    tr->parent[lc] = nid;
    tr->parent[rc] = nid;
    tr->mass[nid] = tr->mass[lc] + tr->mass[rc];
    bs_copy(bs_row(tr->legs, nid, nw), bs_crow(ctx->res_legs, mask, nw), nw);
    tr->log2_size[nid] = ctx->res_log2_size[mask];

    uint64_t *uni = ctx->tmp;
    const uint64_t *ll = bs_crow(tr->legs, lc, nw);
    const uint64_t *lr = bs_crow(tr->legs, rc, nw);
    for (int w = 0; w < nw; ++w) uni[w] = ll[w] | lr[w];
    tr->log2_flops[nid] = bs_sum_log2_fast(uni, nw, ctx->idx_log2, ctx->all_one);
    return nid;
}

static int tree_reconfigure_dp(
    const EinpathGraphC *g,
    const PrecompGraph *pg,
    TreeWork *tw,
    ContractionTreeC *tr,
    int max_k,
    int max_sweeps
) {
    if (max_k < 3 || max_sweeps <= 0) return 0;
    if (max_k > MAX_RECONF_K) max_k = MAX_RECONF_K;
    int n = tr->n_leaves;
    int nw = pg->nw;
    int all_one = pg->all_log2_one;
    int total_swaps = 0;

    uint64_t *sub_uni = tw->sub_uni;
    uint64_t *res_legs = tw->res_legs;
    uint64_t *uni = tw->rows;
    double  res_size[1 << MAX_RECONF_K];
    double  dp_flops[1 << MAX_RECONF_K];
    double  dp_peak[1 << MAX_RECONF_K];
    int32_t best_a[1 << MAX_RECONF_K];

    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        int improved_this_sweep = 0;
        double peak_cap = tr->peak_log2_size;

        for (int step = 0; step < n - 1; ++step) {
            int root = (sweep & 1) ? (n + step) : (2 * n - 2 - step);
            if (tr->mass[root] < 3) continue;

            int32_t frontier[MAX_RECONF_K];
            int32_t internal_pool[MAX_RECONF_K];
            int k = 1;
            int n_int = 0;
            frontier[0] = root;

            while (k < max_k) {
                int pick = -1;
                double best_key = -1e30;
                for (int i = 0; i < k; ++i) {
                    int nd = frontier[i];
                    if (nd >= n) {
                        double key = tr->log2_flops[nd] + 0.01 * (double)tr->mass[nd];
                        if (key > best_key) {
                            best_key = key;
                            pick = i;
                        }
                    }
                }
                if (pick < 0) break;
                int nd = frontier[pick];
                internal_pool[n_int++] = nd;
                frontier[pick] = tr->left[nd];
                frontier[k++] = tr->right[nd];
            }
            if (k < 3 || n_int != k - 1) continue;

            double cur_f = -1e30;
            for (int i = 0; i < n_int; ++i) {
                cur_f = log2_add(cur_f, tr->log2_flops[internal_pool[i]]);
            }

            int full = (1 << k) - 1;
            bs_zero(sub_uni, nw);
            for (int mm = 1; mm <= full; ++mm) {
                int lsb = ctz32((uint32_t)mm);
                int prev = mm & (mm - 1);
                uint64_t *dst = bs_row(sub_uni, mm, nw);
                const uint64_t *src = bs_crow(sub_uni, prev, nw);
                const uint64_t *lf = bs_crow(tr->legs, frontier[lsb], nw);
                for (int w = 0; w < nw; ++w) dst[w] = src[w] | lf[w];
            }

            const uint64_t *ext_mask = bs_crow(tr->legs, root, nw);
            for (int mm = 1; mm <= full; ++mm) {
                uint64_t *rl = bs_row(res_legs, mm, nw);
                if ((mm & (mm - 1)) == 0) {
                    int i = ctz32((uint32_t)mm);
                    bs_copy(rl, bs_crow(tr->legs, frontier[i], nw), nw);
                    res_size[mm] = tr->log2_size[frontier[i]];
                } else {
                    int comp = full ^ mm;
                    const uint64_t *su = bs_crow(sub_uni, mm, nw);
                    const uint64_t *sc = bs_crow(sub_uni, comp, nw);
                    for (int w = 0; w < nw; ++w) {
                        uint64_t out_need = ext_mask[w] | sc[w];
                        rl[w] = su[w] & out_need;
                    }
                    res_size[mm] = bs_sum_log2_fast(rl, nw, g->idx_log2, all_one);
                }
            }

            for (int mm = 1; mm <= full; ++mm) {
                if ((mm & (mm - 1)) == 0) {
                    dp_flops[mm] = -1e30;
                    dp_peak[mm] = 0.0;
                    best_a[mm] = 0;
                    continue;
                }
                double best_f = 1e30;
                double best_p = 1e30;
                int ba = 0;
                int have_under_cap = 0;

                for (int a = (mm - 1) & mm; a > 0; a = (a - 1) & mm) {
                    int b = mm ^ a;
                    if (a >= b) continue;
                    const uint64_t *ra = bs_crow(res_legs, a, nw);
                    const uint64_t *rb = bs_crow(res_legs, b, nw);
                    double step_f;
                    if (all_one) {
                        int pc = 0;
                        for (int w = 0; w < nw; ++w) pc += popcnt64(ra[w] | rb[w]);
                        step_f = (double)pc;
                    } else {
                        for (int w = 0; w < nw; ++w) uni[w] = ra[w] | rb[w];
                        step_f = bs_sum_log2(uni, nw, g->idx_log2);
                    }
                    double tot_f = log2_add3(dp_flops[a], dp_flops[b], step_f);
                    double tot_p = dp_peak[a] > dp_peak[b] ? dp_peak[a] : dp_peak[b];
                    if (res_size[mm] > tot_p) tot_p = res_size[mm];
                    int under = (tot_p <= peak_cap + 1e-6);

                    int take = 0;
                    if (under && !have_under_cap) {
                        take = 1;
                    } else if (under == have_under_cap) {
                        if (tot_f < best_f - 1e-9 ||
                            (fabs(tot_f - best_f) <= 1e-9 && tot_p < best_p - 1e-9)) {
                            take = 1;
                        }
                    }
                    if (take) {
                        have_under_cap = under;
                        best_f = tot_f;
                        best_p = tot_p;
                        ba = a;
                    }
                }
                dp_flops[mm] = best_f;
                dp_peak[mm] = best_p;
                best_a[mm] = ba;
            }

            if (dp_flops[full] < cur_f - 1e-6 && dp_peak[full] <= peak_cap + 1e-6) {
                ReconstructCtx rctx;
                rctx.next_slot = 1;
                rctx.root_id = root;
                rctx.k = k;
                rctx.nw = nw;
                rctx.all_one = all_one;
                rctx.sub_leaves = frontier;
                rctx.internal_pool = internal_pool;
                rctx.best_a = best_a;
                rctx.res_legs = res_legs;
                rctx.res_log2_size = res_size;
                rctx.idx_log2 = g->idx_log2;
                rctx.tmp = uni;
                rctx.tr = tr;
                reconstruct_dp_subtree(&rctx, full, 1);
                improved_this_sweep = 1;
                total_swaps++;
                double l10 = 0.0, pk = 0.0;
                tree_recompute_metrics(tr, &l10, &pk);
                tr->total_log2_flops = l10 / LOG10_2;
                tr->peak_log2_size = pk;
                peak_cap = pk;
            }
        }
        if (!improved_this_sweep) break;
    }
    return total_swaps;
}

/* Iterative post-order SSA emission (left subtree, right subtree, node); no recursion depth limit */
static void emit_ssa_postorder(const ContractionTreeC *tr, TreeWork *tw, int32_t *ssa_u, int32_t *ssa_v) {
    int n = tr->n_leaves;
    int32_t *stk = tw->stk_node;
    uint8_t *st = tw->stk_state;
    int32_t *id_of = tw->id_of;
    int sp = 0;
    int emit_idx = 0;
    stk[sp] = tr->root;
    st[sp] = 0;
    sp++;
    while (sp > 0) {
        int node = stk[sp - 1];
        if (node < n) {
            id_of[node] = node;
            sp--;
            continue;
        }
        if (st[sp - 1] == 0) {
            st[sp - 1] = 1;
            stk[sp] = tr->left[node];
            st[sp] = 0;
            sp++;
        } else if (st[sp - 1] == 1) {
            st[sp - 1] = 2;
            stk[sp] = tr->right[node];
            st[sp] = 0;
            sp++;
        } else {
            int idx = emit_idx++;
            ssa_u[idx] = id_of[tr->left[node]];
            ssa_v[idx] = id_of[tr->right[node]];
            id_of[node] = n + idx;
            sp--;
        }
    }
}

/* =========================================================================
 * Frozen Scoring Rules (Exact IEEE-754 Left-to-Right Evaluation)
 * ========================================================================= */

static inline int rule_needs_ext(int rule_id) {
    return rule_id == RULE_LINEAR_X;
}

static inline void precompute_rule_terms(
    int rule_id,
    const double *weights,
    const double *feat,
    double *out_c0,
    double *out_c1,
    double *out_c2
) {
    if (rule_id == RULE_COMPACT) {
        double topo = 1.5 * feat[11]
            + 0.4 * (feat[19] + feat[20])
            + 0.25 * feat[21]
            - 0.6 * feat[17];
        double denom = -0.989062 + feat[3];
        double ratio = (denom != 0.0) ? ((4.8525 * feat[4]) / denom) : 0.0;
        double base = 0.2125 * feat[8]
            + 0.3 * feat[0]
            - 0.2 * feat[1]
            + 0.4 * feat[12]
            + (0.45 * feat[14]) / (2.0 + 0.15 * feat[1])
            - ratio;
        *out_c0 = base;
        *out_c1 = topo;
        *out_c2 = 0.0;
    } else if (rule_id == RULE_PRIMARY) {
        double g = 0.394708 / (0.733826 + 0.122134 * feat[1]);
        double spatial = feat[18] + feat[19] + feat[20] + feat[21] - feat[17];
        double denom = 0.870349 + feat[3];
        double ratio = (denom != 0.0) ? ((-0.712991 * (feat[4] + feat[5])) / denom) : 0.0;
        double f13_cap = feat[13] < 2.007878 ? feat[13] : 2.007878;
        double base = 0.474217 * (feat[8] + feat[10] + feat[12] + feat[14] * g)
            + 0.282961 * feat[7]
            + 0.218841 * (feat[0] + feat[3])
            + 0.237928 * f13_cap
            - ratio
            - (1.88028 * feat[11]) * (1.054329 + 0.222533 * feat[19]);
        *out_c0 = base;
        *out_c1 = spatial;
        *out_c2 = g;
    } else if (rule_id == RULE_LINEAR) {
        double s = weights[0] * feat[0];
        for (int k = 1; k < 22; ++k) {
            s += weights[k] * feat[k];
        }
        *out_c0 = s;
        *out_c1 = 0.0;
        *out_c2 = 0.0;
    } else if (rule_id == RULE_LINEAR_X) {
        double s = weights[0] * feat[0];
        for (int k = 1; k < 22; ++k) {
            s += weights[k] * feat[k];
        }
        for (int k = 24; k < NUM_FEATURES; ++k) {
            s += weights[k] * feat[k];
        }
        *out_c0 = s;
        *out_c1 = 0.0;
        *out_c2 = 0.0;
    } else {
        *out_c0 = 0.0;
        *out_c1 = 0.0;
        *out_c2 = 0.0;
    }
}

static inline double eval_live_score(
    int rule_id,
    const double *weights,
    double c0,
    double c1,
    double c2,
    double log_out,
    double cur_peak,
    double prog_frac
) {
    double pk = log_out - cur_peak;
    if (rule_id == RULE_COMPACT) {
        double s = c0 - (1.4 - 0.8 * prog_frac) * c1;
        return s + 0.45 * (pk > 0.0 ? pk : 0.0);
    } else if (rule_id == RULE_PRIMARY) {
        double s = c0 - (0.617531 * (1.291816 - 0.690904 * prog_frac)) * c1;
        s += 0.4 * (pk > -0.5 ? pk : -0.5);
        return s + (0.2 * (pk > 0.0 ? pk : 0.0)) * c2;
    } else {
        /* RULE_LINEAR and RULE_LINEAR_X (the only other ids einpath_eval accepts) */
        double s = c0 + weights[22] * pk;
        return s + weights[23] * prog_frac;
    }
}

/* =========================================================================
 * Incremental Affected-Neighborhood Pair Cache + Contraction Rollout
 * ========================================================================= */

typedef struct {
    int32_t u;
    int32_t v;
    double  score;
    double  imbalance;
    double  shared_nbr;
} CandPair;

typedef struct {
    int32_t  v;
    uint32_t ver;
    double   log_out;
    double   imbalance;
    double   shared_nbr;
    double   c0;
    double   c1;
    double   c2;
} CachedPair;

typedef struct {
    CachedPair *data;
    int32_t     len;
    int32_t     cap;
} PairVec;

static int pv_ensure(PairVec *pv, int32_t need) {
    if (need <= pv->cap) return 1;
    int32_t new_cap = pv->cap ? pv->cap * 2 : 16;
    while (new_cap < need) new_cap *= 2;
    CachedPair *nd = (CachedPair *)realloc(pv->data, (size_t)new_cap * sizeof(CachedPair));
    if (!nd) return 0;
    pv->data = nd;
    pv->cap = new_cap;
    return 1;
}

static inline void pv_remove_v(PairVec *pv, int32_t v) {
    int32_t len = pv->len;
    CachedPair *d = pv->data;
    /* Binary search since d[].v is strictly ascending */
    int32_t lo = 0, hi = len - 1;
    while (lo <= hi) {
        int32_t mid = (lo + hi) >> 1;
        int32_t mv = d[mid].v;
        if (mv == v) {
            if (mid + 1 < len) {
                memmove(&d[mid], &d[mid + 1], (size_t)(len - mid - 1) * sizeof(CachedPair));
            }
            pv->len = len - 1;
            return;
        } else if (mv < v) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
}

static inline int pv_insert_sorted(PairVec *pv, int32_t v) {
    int32_t len = pv->len;
    if (!pv_ensure(pv, len + 1)) return 0;
    CachedPair *d = pv->data;
    int32_t lo = 0, hi = len;
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (d[mid].v < v) lo = mid + 1;
        else hi = mid;
    }
    if (lo < len && d[lo].v == v) {
        d[lo].ver = 0;
        return 1;
    }
    if (lo < len) {
        memmove(&d[lo + 1], &d[lo], (size_t)(len - lo) * sizeof(CachedPair));
    }
    d[lo].v = v;
    d[lo].ver = 0;
    pv->len = len + 1;
    return 1;
}

#define PF_ROWS 9

/* Word-occupancy fast path for the 1-hop lookahead: per-tensor summaries of which 64-bit words
 * are non-zero let the lookahead skip empty words. It only pays off once rows span several words
 * (below that the plain word loop is faster) and the single-word summary covers nw <= 64. Both
 * paths give bit-identical results; the choice is made once per rollout and compiled in. */
#define EP_OCC_MIN_WORDS 4
#define EP_OCC_MAX_WORDS 64

typedef struct {
    int32_t   n;
    int32_t   m;
    int32_t   nw;
    int32_t   ntw;
    int32_t   ext;         /* maintain primal co-occurrence state for elimination features */
    int32_t   occ_on;      /* word-occupancy lookahead fast path (EP_OCC_MIN_WORDS <= nw <= 64) */
    uint8_t  *active;      /* n */
    int32_t  *ssa_id;      /* n */
    int32_t  *mass;        /* n */
    int32_t  *comm;        /* n */
    int32_t  *rank_t;      /* n */
    int32_t  *act_list;    /* n */
    uint32_t *node_ver;    /* n */
    int32_t  *rem_cnt;     /* m */
    uint64_t *legs;        /* n * nw */
    uint64_t *adj;         /* n * ntw */
    double   *lsize;       /* n */
    double   *x1;          /* n */
    double   *x2;          /* n */
    double   *periph;      /* n */
    double   *axis_pos;    /* n */
    PairVec  *adj_cache;   /* n */
    uint64_t *masks;       /* 3 * nw: elim_on_1, elim_on_2, rem3_mask */
    uint64_t *pf;          /* PF_ROWS * nw scratch for pair features */
    uint64_t *step_rows;   /* 3 * nw: uni, out, eliminated-this-step */
    uint64_t *trows;       /* 3 * ntw: old_adj_u, old_adj_v, cand_nb */
    uint64_t *pco;         /* m * nw primal co-occurrence rows (ext only) */
    double   *pclq;        /* m: cached elimination-clique weight of each pco row (ext only) */
    uint64_t *occ;         /* n: bit w set iff legs[t] has a non-zero word w (occ_on only) */
    int32_t  *c1;          /* n: |legs[t] & elim_on_1| (legs held by t alone, non-output; occ_on only) */
    int32_t  *wlist;       /* 2 * nw: scratch lists of non-zero words (ext only) */
} RolloutState;

static void rollout_free(RolloutState *rs) {
    if (!rs) return;
    if (rs->adj_cache) {
        for (int u = 0; u < rs->n; ++u) free(rs->adj_cache[u].data);
    }
    free(rs->active);
    free(rs->ssa_id);
    free(rs->mass);
    free(rs->comm);
    free(rs->rank_t);
    free(rs->act_list);
    free(rs->node_ver);
    free(rs->rem_cnt);
    free(rs->legs);
    free(rs->adj);
    free(rs->lsize);
    free(rs->x1);
    free(rs->x2);
    free(rs->periph);
    free(rs->axis_pos);
    free(rs->adj_cache);
    free(rs->masks);
    free(rs->pf);
    free(rs->step_rows);
    free(rs->trows);
    free(rs->pco);
    free(rs->pclq);
    free(rs->wlist);
    free(rs->occ);
    free(rs->c1);
    memset(rs, 0, sizeof(*rs));
}

static int rollout_alloc(RolloutState *rs, int n, int m, int nw, int ntw, int ext) {
    memset(rs, 0, sizeof(*rs));
    rs->n = n;
    rs->m = m;
    rs->nw = nw;
    rs->ntw = ntw;
    rs->ext = ext;
    rs->occ_on = (nw >= EP_OCC_MIN_WORDS && nw <= EP_OCC_MAX_WORDS);
    rs->active = (uint8_t *)ep_malloc((size_t)n, sizeof(uint8_t));
    rs->ssa_id = (int32_t *)ep_malloc((size_t)n, sizeof(int32_t));
    rs->mass = (int32_t *)ep_malloc((size_t)n, sizeof(int32_t));
    rs->comm = (int32_t *)ep_malloc((size_t)n, sizeof(int32_t));
    rs->rank_t = (int32_t *)ep_malloc((size_t)n, sizeof(int32_t));
    rs->act_list = (int32_t *)ep_malloc((size_t)n, sizeof(int32_t));
    rs->node_ver = (uint32_t *)ep_malloc((size_t)n, sizeof(uint32_t));
    rs->rem_cnt = (int32_t *)ep_malloc((size_t)m, sizeof(int32_t));
    rs->legs = (uint64_t *)ep_malloc((size_t)n * (size_t)nw, sizeof(uint64_t));
    rs->adj = (uint64_t *)ep_malloc((size_t)n * (size_t)ntw, sizeof(uint64_t));
    rs->lsize = (double *)ep_malloc((size_t)n, sizeof(double));
    rs->x1 = (double *)ep_malloc((size_t)n, sizeof(double));
    rs->x2 = (double *)ep_malloc((size_t)n, sizeof(double));
    rs->periph = (double *)ep_malloc((size_t)n, sizeof(double));
    rs->axis_pos = (double *)ep_malloc((size_t)n, sizeof(double));
    rs->adj_cache = (PairVec *)ep_calloc((size_t)n, sizeof(PairVec));
    rs->masks = (uint64_t *)ep_malloc((size_t)nw * 3, sizeof(uint64_t));
    rs->pf = (uint64_t *)ep_malloc((size_t)nw * PF_ROWS, sizeof(uint64_t));
    rs->step_rows = (uint64_t *)ep_malloc((size_t)nw * 3, sizeof(uint64_t));
    rs->trows = (uint64_t *)ep_malloc((size_t)ntw * 3, sizeof(uint64_t));
    if (rs->occ_on) {
        rs->occ = (uint64_t *)ep_malloc((size_t)n, sizeof(uint64_t));
        rs->c1 = (int32_t *)ep_malloc((size_t)n, sizeof(int32_t));
    }
    if (ext) {
        rs->pco = (uint64_t *)ep_malloc((size_t)m * (size_t)nw, sizeof(uint64_t));
        rs->pclq = (double *)ep_malloc((size_t)m, sizeof(double));
        rs->wlist = (int32_t *)ep_malloc((size_t)nw * 2, sizeof(int32_t));
    }
    if (!rs->active || !rs->ssa_id || !rs->mass || !rs->comm || !rs->rank_t || !rs->act_list ||
        !rs->node_ver || !rs->rem_cnt || !rs->legs || !rs->adj || !rs->lsize || !rs->x1 ||
        !rs->x2 || !rs->periph || !rs->axis_pos || !rs->adj_cache || !rs->masks || !rs->pf ||
        !rs->step_rows || !rs->trows || (rs->occ_on && (!rs->occ || !rs->c1)) || (ext && (!rs->pco || !rs->pclq || !rs->wlist))) {
        rollout_free(rs);
        return EINPATH_ERR_OOM;
    }
    return EINPATH_OK;
}

static inline int bs_and_popcount(const uint64_t *a, const uint64_t *b, int nw) {
    int c = 0;
    for (int w = 0; w < nw; ++w) c += popcnt64(a[w] & b[w]);
    return c;
}

/* Word-occupancy summary of a bitset with nw <= 64 words: bit w is set iff m[w] != 0. */
static inline uint64_t bs_word_occupancy(const uint64_t *m, int nw) {
    uint64_t occ = 0;
    for (int w = 0; w < nw; ++w) occ |= (uint64_t)(m[w] != 0ULL) << w;
    return occ;
}

/* One word of the general-dimension 1-hop lookahead: adds log2 dims of (out | z) to *la_fl and of
 * the surviving legs to *la_sz, in ascending index order. */
EP_ALWAYS_INLINE void la_accum_word(uint64_t lw, uint64_t lz, uint64_t e2a, uint64_t e1a,
                                    const double *log2_w, double *la_fl, double *la_sz) {
    uint64_t u2 = lw | lz;
    if (!u2) return;
    uint64_t e2 = ((lw & lz) & e2a) | ((lw ^ lz) & e1a);
    uint64_t keep_m = u2 & (~e2);
    double fl = *la_fl, sz = *la_sz;
    uint64_t x = u2;
    while (x) {
        int bi = ctz64(x);
        double l2 = log2_w[bi];
        fl += l2;
        if (keep_m & (1ULL << bi)) sz += l2;
        x &= (x - 1ULL);
    }
    *la_fl = fl;
    *la_sz = sz;
}

/* Weighted elimination-clique size of index e from its primal row: sum of log2 d_x over x in
 * pco[e] \ {e}, accumulated in ascending index order (bit-identical to the former per-pair loop). */
static inline double pco_clique_weight(const uint64_t *pe, int nw, int e, const double *idx_log2, int all_one) {
    if (all_one) return (double)(bs_popcount(pe, nw) - 1);
    double c = 0.0;
    for (int w2 = 0; w2 < nw; ++w2) {
        uint64_t x = pe[w2];
        int b2 = w2 << 6;
        while (x) {
            int bj = ctz64(x);
            x &= (x - 1ULL);
            if (b2 + bj != e) c += idx_log2[b2 + bj];
        }
    }
    return c;
}

/* Pair feature body, specialised at compile time on `ext` so the default 24-feature rules run
 * the v0.1.0 instruction stream (no extended-feature work in the hot lookahead loop). */
EP_ALWAYS_INLINE void pair_features_impl(
    const EinpathGraphC *g,
    const PrecompGraph *pg,
    RolloutState *rs,
    int u,
    int v,
    int rule_id,
    const double *weights,
    double *out_log_out,
    double *out_imb,
    double *out_shn,
    double *out_c0,
    double *out_c1,
    double *out_c2,
    const int ext,
    const int occ_on
) {
    int nw = pg->nw;
    int ntw = pg->ntw;
    int all_one = pg->all_log2_one;
    const uint64_t *EP_RESTRICT lu = bs_crow(rs->legs, u, nw);
    const uint64_t *EP_RESTRICT lv = bs_crow(rs->legs, v, nw);
    const uint64_t *EP_RESTRICT elim_on_1 = rs->masks;
    const uint64_t *EP_RESTRICT elim_on_2 = rs->masks + nw;
    const uint64_t *EP_RESTRICT rem3_mask = rs->masks + 2 * (size_t)nw;
    const uint64_t *adj = rs->adj;

    uint64_t *EP_RESTRICT uni = rs->pf;
    uint64_t *EP_RESTRICT sh = rs->pf + (size_t)nw;
    uint64_t *EP_RESTRICT elim = rs->pf + 2 * (size_t)nw;
    uint64_t *EP_RESTRICT out_m = rs->pf + 3 * (size_t)nw;
    uint64_t *EP_RESTRICT hyp_surv = rs->pf + 4 * (size_t)nw;
    uint64_t *EP_RESTRICT e2_after = rs->pf + 5 * (size_t)nw;
    uint64_t *EP_RESTRICT e1_after = rs->pf + 6 * (size_t)nw;
    uint64_t *EP_RESTRICT b_side = rs->pf + 7 * (size_t)nw;
    uint64_t *EP_RESTRICT a_side = rs->pf + 8 * (size_t)nw;

    for (int w = 0; w < nw; ++w) {
        uint64_t lu_w = lu[w];
        uint64_t lv_w = lv[w];
        uint64_t u_w = lu_w | lv_w;
        uint64_t s_w = lu_w & lv_w;
        uint64_t d_w = lu_w ^ lv_w;
        uint64_t e_w = (s_w & elim_on_2[w]) | (d_w & elim_on_1[w]);
        uni[w] = u_w;
        sh[w] = s_w;
        elim[w] = e_w;
        out_m[w] = u_w & (~e_w);
        hyp_surv[w] = s_w & (~e_w);
    }

    double log_out = bs_sum_log2_fast(out_m, nw, g->idx_log2, all_one);
    double log_flops = bs_sum_log2_fast(uni, nw, g->idx_log2, all_one);
    double sa = rs->lsize[u];
    double sb = rs->lsize[v];
    double smax = sa > sb ? sa : sb;
    double smin = sa < sb ? sa : sb;
    double log_sum_ab = log2_add(sa, sb);

    int mu = rs->mass[u], mv = rs->mass[v];
    double imb = fabs((double)(mu - mv)) / (double)(mu + mv);

    const uint64_t *adj_u = bs_crow(adj, u, ntw);
    const uint64_t *adj_v = bs_crow(adj, v, ntw);
    int common_n = 0, union_n = 0;
    for (int tw = 0; tw < ntw; ++tw) {
        uint64_t au = adj_u[tw];
        uint64_t av = adj_v[tw];
        if (tw == (u >> 6)) { au &= ~(1ULL << (u & 63)); av &= ~(1ULL << (u & 63)); }
        if (tw == (v >> 6)) { au &= ~(1ULL << (v & 63)); av &= ~(1ULL << (v & 63)); }
        common_n += popcnt64(au & av);
        union_n += popcnt64(au | av);
    }
    double shn = (union_n > 0) ? ((double)common_n / (double)union_n) : 0.0;

    double log_elim = bs_sum_log2_fast(elim, nw, g->idx_log2, all_one);
    double log_sh = bs_sum_log2_fast(sh, nw, g->idx_log2, all_one);
    double log_hsurv = bs_sum_log2_fast(hyp_surv, nw, g->idx_log2, all_one);
    double net_delta = log_out - smax;
    double size_rem_oe = log_out - log_sum_ab;
    int r_out = bs_popcount(out_m, nw);
    int r_max = rs->rank_t[u] > rs->rank_t[v] ? rs->rank_t[u] : rs->rank_t[v];
    double r_delta = (double)(r_out - r_max);

    /* Exact hyperedge-aware 1-hop lookahead over neighbors z of {u, v} */
    double best_la_delta = 0.0;
    double best_la_flops = 0.0;
    int found_la = 0;
    double nbr_lsum = 0.0;
    int nbr_cnt = 0;
    for (int w = 0; w < nw; ++w) {
        e2_after[w] = (elim_on_2[w] & (~elim[w])) | (hyp_surv[w] & rem3_mask[w]);
        e1_after[w] = elim_on_1[w] & (~elim[w]);
    }
    /* Words where out_m and legs[z] are both zero add nothing to either lookahead sum, so with the
     * occupancy fast path only the words in occ(out_m) | occ(z) are visited (ascending order,
     * bit-identical to the plain loop). */
    const int use_occ = occ_on; /* compile-time constant in each specialisation */
    const uint64_t occ_out = use_occ ? bs_word_occupancy(out_m, nw) : 0ULL;
    const int out_e1 = (use_occ && all_one) ? bs_and_popcount(out_m, e1_after, nw) : 0; /* |out_m & e1_after| */
    for (int tw = 0; tw < ntw; ++tw) {
        uint64_t nb_m = adj_u[tw] | adj_v[tw];
        if (tw == (u >> 6)) nb_m &= ~(1ULL << (u & 63));
        if (tw == (v >> 6)) nb_m &= ~(1ULL << (v & 63));
        int base = tw << 6;
        while (nb_m) {
            int b = ctz64(nb_m);
            int z = base + b;
            nb_m &= (nb_m - 1ULL);
            if (!rs->active[z]) continue;
            const uint64_t *lz_row = bs_crow(rs->legs, z, nw);
            double la_sz, la_fl;
            if (all_one) {
                int fl_i = 0, sz_i = 0;
                if (use_occ) {
                    /* Exact integer identities (all dims 2): |out | z| = r_out + rank(z) - |out & z|;
                     * e2 (legs eliminated by the follow-up merge) splits into the words both share
                     * (visited) plus out-only words (out_e1 - visited part) and z-only words
                     * (c1[z] - visited part; z never holds a leg eliminated by the (u, v) merge). */
                    int inter = 0, e2_in = 0, oe1_in = 0, ze1_in = 0;
                    uint64_t om = occ_out & rs->occ[z];
                    while (om) {
                        int w = ctz64(om);
                        om &= (om - 1ULL);
                        uint64_t lw = out_m[w];
                        uint64_t lz = lz_row[w];
                        uint64_t e1a = e1_after[w];
                        inter += popcnt64(lw & lz);
                        e2_in += popcnt64(((lw & lz) & e2_after[w]) | ((lw ^ lz) & e1a));
                        oe1_in += popcnt64(lw & e1a);
                        ze1_in += popcnt64(lz & e1a);
                    }
                    fl_i = r_out + rs->rank_t[z] - inter;
                    sz_i = fl_i - (e2_in + (out_e1 - oe1_in) + (rs->c1[z] - ze1_in));
                } else {
                    for (int w = 0; w < nw; ++w) {
                        uint64_t lw = out_m[w];
                        uint64_t lz = lz_row[w];
                        uint64_t u2 = lw | lz;
                        uint64_t e2 = ((lw & lz) & e2_after[w]) | ((lw ^ lz) & e1_after[w]);
                        fl_i += popcnt64(u2);
                        sz_i += popcnt64(u2 & (~e2));
                    }
                }
                la_fl = (double)fl_i;
                la_sz = (double)sz_i;
            } else {
                la_fl = 0.0;
                la_sz = 0.0;
                if (use_occ) {
                    uint64_t om = occ_out | rs->occ[z];
                    while (om) {
                        int w = ctz64(om);
                        om &= (om - 1ULL);
                        la_accum_word(out_m[w], lz_row[w], e2_after[w], e1_after[w], g->idx_log2 + (w << 6),
                                      &la_fl, &la_sz);
                    }
                } else {
                    /* Plain loop kept textually identical to v0.1.0: routing it through
                     * la_accum_word measurably slowed narrow (2-3 word) graphs. */
                    for (int w = 0; w < nw; ++w) {
                        uint64_t lw = out_m[w];
                        uint64_t lz = lz_row[w];
                        uint64_t u2 = lw | lz;
                        if (!u2) continue;
                        uint64_t e2 = ((lw & lz) & e2_after[w]) | ((lw ^ lz) & e1_after[w]);
                        uint64_t keep_m = u2 & (~e2);
                        int b0 = w << 6;
                        uint64_t x = u2;
                        while (x) {
                            int bi = ctz64(x);
                            double l2 = g->idx_log2[b0 + bi];
                            la_fl += l2;
                            if (keep_m & (1ULL << bi)) la_sz += l2;
                            x &= (x - 1ULL);
                        }
                    }
                }
            }
            double la_mx = log_out > rs->lsize[z] ? log_out : rs->lsize[z];
            double ld = la_sz - la_mx;
            double lf = la_fl - log_flops;
            if (!found_la || ld < best_la_delta) best_la_delta = ld;
            if (!found_la || lf < best_la_flops) best_la_flops = lf;
            found_la = 1;
            if (ext) {
                nbr_lsum += rs->lsize[z];
                nbr_cnt++;
            }
        }
    }

    double dx1 = rs->x1[u] - rs->x1[v];
    double dx2 = rs->x2[u] - rs->x2[v];
    double feat[NUM_FEATURES];
    feat[0]  = log_out;
    feat[1]  = smax;
    feat[2]  = smin;
    feat[3]  = log_flops;
    feat[4]  = log_elim;
    feat[5]  = log_sh;
    feat[6]  = log_hsurv;
    feat[7]  = net_delta;
    feat[8]  = size_rem_oe;
    feat[9]  = (double)r_out;
    feat[10] = r_delta;
    feat[11] = shn;
    feat[12] = best_la_delta;
    feat[13] = best_la_flops;
    feat[14] = log_out / (double)(mu + mv);
    feat[15] = log2((double)(mu + mv));
    feat[16] = imb;
    feat[17] = sqrt(dx1 * dx1 + dx2 * dx2);
    feat[18] = 0.5 * (fabs(rs->x1[u]) + fabs(rs->x1[v]));
    feat[19] = (rs->comm[u] == rs->comm[v]) ? 1.0 : 0.0;
    feat[20] = 0.5 * (rs->periph[u] + rs->periph[v]);
    feat[21] = 0.5 * (rs->axis_pos[u] + rs->axis_pos[v]);
    feat[22] = 0.0;
    feat[23] = 0.0;
    feat[24] = 0.0;
    feat[25] = 0.0;
    feat[26] = 0.0;
    feat[27] = 0.0;
    feat[28] = 0.0;
    feat[29] = 0.0;

    if (ext) {
        /* Exact primal-graph (index co-occurrence) elimination features */
        const uint64_t *pco = rs->pco;
        int64_t fill = 0;
        int64_t n_a = 0, n_b = 0;
        int elim_any = 0;
        int32_t *wl_a = rs->wlist;
        int32_t *wl_b = rs->wlist + nw;
        int nwa = 0, nwb = 0;
        for (int w = 0; w < nw; ++w) {
            uint64_t aw = out_m[w] & lu[w] & (~lv[w]);
            uint64_t bw = out_m[w] & lv[w] & (~lu[w]);
            a_side[w] = aw;
            b_side[w] = bw;
            if (aw) {
                n_a += popcnt64(aw);
                wl_a[nwa++] = w;
            }
            if (bw) {
                n_b += popcnt64(bw);
                wl_b[nwb++] = w;
            }
            if (elim[w]) elim_any = 1;
        }
        if (n_a > 0 && n_b > 0) {
            /* fill = #{(a, b) in A x B : b not in pco[a]}. pco is the exact, symmetric primal
             * adjacency of live indices, so it is counted from the smaller side, touching only
             * the non-zero words of the other side. */
            const int from_a = (n_a <= n_b);
            const uint64_t *src = from_a ? a_side : b_side;
            const uint64_t *dst = from_a ? b_side : a_side;
            const int32_t *src_w = from_a ? wl_a : wl_b;
            const int32_t *dst_w = from_a ? wl_b : wl_a;
            const int n_src_w = from_a ? nwa : nwb;
            const int n_dst_w = from_a ? nwb : nwa;
            for (int k = 0; k < n_src_w; ++k) {
                int w = src_w[k];
                uint64_t xw = src[w];
                int base = w << 6;
                while (xw) {
                    int bi = ctz64(xw);
                    xw &= (xw - 1ULL);
                    const uint64_t *px = bs_crow(pco, base + bi, nw);
                    for (int j = 0; j < n_dst_w; ++j) {
                        int w2 = dst_w[j];
                        fill += popcnt64(dst[w2] & (~px[w2]));
                    }
                }
            }
        }
        double bucket_min = 0.0;
        int found_bucket = 0;
        for (int w = 0; w < nw; ++w) {
            uint64_t sw = sh[w] & (~pg->output_mask[w]);
            int base = w << 6;
            while (sw) {
                int bi = ctz64(sw);
                sw &= (sw - 1ULL);
                double c = rs->pclq[base + bi]; /* kept current whenever pco[e] changes */
                if (!found_bucket || c < bucket_min) bucket_min = c;
                found_bucket = 1;
            }
        }
        feat[24] = log2(1.0 + (double)fill);
        feat[25] = (n_a > 0 && n_b > 0) ? ((double)fill / ((double)n_a * (double)n_b)) : 0.0;
        feat[26] = (fill == 0 && elim_any) ? 1.0 : 0.0;
        feat[27] = found_bucket ? bucket_min : log_out;
        feat[28] = (nbr_cnt > 0) ? (log_out - nbr_lsum / (double)nbr_cnt) : 0.0;
        feat[29] = pg->ctx_uniform_hyper;
    }

    precompute_rule_terms(rule_id, weights, feat, out_c0, out_c1, out_c2);
    *out_log_out = log_out;
    *out_imb = imb;
    *out_shn = shn;
}

#define EP_PAIR_FEATURES_SPECIALISATION(NAME, EXT, OCC)                                         \
    static void NAME(                                                                         \
        const EinpathGraphC *g, const PrecompGraph *pg, RolloutState *rs, int u, int v,       \
        int rule_id, const double *weights, double *out_log_out, double *out_imb,             \
        double *out_shn, double *out_c0, double *out_c1, double *out_c2                       \
    ) {                                                                                       \
        pair_features_impl(g, pg, rs, u, v, rule_id, weights, out_log_out, out_imb, out_shn,  \
                           out_c0, out_c1, out_c2, EXT, OCC);                                 \
    }

EP_PAIR_FEATURES_SPECIALISATION(pair_features_base, 0, 0)
EP_PAIR_FEATURES_SPECIALISATION(pair_features_base_occ, 0, 1)
EP_PAIR_FEATURES_SPECIALISATION(pair_features_ext, 1, 0)
EP_PAIR_FEATURES_SPECIALISATION(pair_features_ext_occ, 1, 1)

static inline void compute_pair_static_features(
    const EinpathGraphC *g, const PrecompGraph *pg, RolloutState *rs, int u, int v,
    int rule_id, const double *weights, double *out_log_out, double *out_imb, double *out_shn,
    double *out_c0, double *out_c1, double *out_c2
) {
    if (rs->ext) {
        if (rs->occ_on) {
            pair_features_ext_occ(g, pg, rs, u, v, rule_id, weights, out_log_out, out_imb, out_shn,
                                  out_c0, out_c1, out_c2);
        } else {
            pair_features_ext(g, pg, rs, u, v, rule_id, weights, out_log_out, out_imb, out_shn,
                              out_c0, out_c1, out_c2);
        }
    } else {
        if (rs->occ_on) {
            pair_features_base_occ(g, pg, rs, u, v, rule_id, weights, out_log_out, out_imb, out_shn,
                                   out_c0, out_c1, out_c2);
        } else {
            pair_features_base(g, pg, rs, u, v, rule_id, weights, out_log_out, out_imb, out_shn,
                               out_c0, out_c1, out_c2);
        }
    }
}

static int grow_cands(CandPair **io_cands, size_t *io_cap, size_t need) {
    if (need <= *io_cap) return 1;
    size_t new_cap = (*io_cap) ? (*io_cap) * 2 : 256;
    while (new_cap < need) new_cap *= 2;
    CandPair *nc = (CandPair *)realloc(*io_cands, new_cap * sizeof(CandPair));
    if (!nc) return 0;
    *io_cands = nc;
    *io_cap = new_cap;
    return 1;
}

static int run_single_rollout(
    const EinpathGraphC *g,
    const PrecompGraph *pg,
    RolloutState *rs,
    CandPair **io_cands,
    size_t *io_cands_cap,
    int rule_id,
    const double *weights,
    int use_incremental,
    double temp,
    int flip_axis,
    uint64_t *rng_state,
    int32_t *out_ssa_u,
    int32_t *out_ssa_v,
    double *out_mean_imb,
    double *out_mean_shn,
    double *out_early_peak_frac,
    int64_t *io_pairs_scored,
    int64_t *io_pairs_recomputed
) {
    int n = pg->n;
    int m = pg->m;
    int nw = pg->nw;
    int ntw = pg->ntw;
    int all_one = pg->all_log2_one;
    int ext = rs->ext;

    uint8_t *active = rs->active;
    int32_t *ssa_id = rs->ssa_id;
    int32_t *mass = rs->mass;
    int32_t *comm = rs->comm;
    uint64_t *legs = rs->legs;
    uint64_t *adj = rs->adj;
    double  *lsize = rs->lsize;
    int32_t *rank_t = rs->rank_t;
    double  *x1 = rs->x1;
    double  *x2 = rs->x2;
    double  *periph = rs->periph;
    double  *axis_pos = rs->axis_pos;
    int32_t *rem_cnt = rs->rem_cnt;
    int32_t *act_list = rs->act_list;
    uint32_t *node_ver = rs->node_ver;
    PairVec *adj_cache = rs->adj_cache;
    uint64_t *elim_on_1 = rs->masks;
    uint64_t *elim_on_2 = rs->masks + nw;
    uint64_t *rem3_mask = rs->masks + 2 * (size_t)nw;
    uint64_t *uni = rs->step_rows;
    uint64_t *out_m = rs->step_rows + nw;
    uint64_t *elim_step = rs->step_rows + 2 * (size_t)nw;
    uint64_t *old_adj_u = rs->trows;
    uint64_t *old_adj_v = rs->trows + ntw;
    uint64_t *cand_nb = rs->trows + 2 * (size_t)ntw;

    bs_zero(elim_on_1, nw);
    bs_zero(elim_on_2, nw);
    bs_zero(rem3_mask, nw);
    for (int e = 0; e < m; ++e) {
        rem_cnt[e] = pg->init_deg[e];
        if (!g->idx_is_output[e]) {
            if (rem_cnt[e] == 1) bs_set(elim_on_1, e);
            else if (rem_cnt[e] == 2) bs_set(elim_on_2, e);
            else if (rem_cnt[e] == 3) bs_set(rem3_mask, e);
        }
    }

    double cur_peak = 0.0;
    double sign = flip_axis ? -1.0 : 1.0;
    for (int u = 0; u < n; ++u) {
        active[u] = 1;
        ssa_id[u] = u;
        mass[u] = 1;
        comm[u] = pg->comm[u];
        bs_copy(bs_row(legs, u, nw), bs_crow(pg->init_legs, u, nw), nw);
        bs_copy(bs_row(adj, u, ntw), bs_crow(pg->init_adj, u, ntw), ntw);
        lsize[u] = pg->init_log2_size[u];
        rank_t[u] = bs_popcount(bs_crow(legs, u, nw), nw);
        if (rs->occ_on) {
            rs->occ[u] = bs_word_occupancy(bs_crow(legs, u, nw), nw);
            rs->c1[u] = bs_and_popcount(bs_crow(legs, u, nw), elim_on_1, nw);
        }
        x1[u] = sign * pg->x1[u];
        x2[u] = pg->x2[u];
        periph[u] = pg->periph[u];
        axis_pos[u] = sign * pg->axis_pos[u];
        if (lsize[u] > cur_peak) cur_peak = lsize[u];
        node_ver[u] = 1;
        adj_cache[u].len = 0;
    }

    if (ext) {
        /* Primal co-occurrence rows: pco[e] = union of legs over tensors containing e */
        uint64_t *pco = rs->pco;
        for (int e = 0; e < m; ++e) bs_zero(bs_row(pco, e, nw), nw);
        for (int u = 0; u < n; ++u) {
            const uint64_t *lu = bs_crow(legs, u, nw);
            for (int w = 0; w < nw; ++w) {
                uint64_t x = lu[w];
                int base = w << 6;
                while (x) {
                    int b = ctz64(x);
                    x &= (x - 1ULL);
                    uint64_t *pe = bs_row(pco, base + b, nw);
                    for (int w2 = 0; w2 < nw; ++w2) pe[w2] |= lu[w2];
                }
            }
        }
        for (int e = 0; e < m; ++e) {
            rs->pclq[e] = pco_clique_weight(bs_crow(pco, e, nw), nw, e, g->idx_log2, all_one);
        }
    }

    if (use_incremental) {
        for (int u = 0; u < n; ++u) {
            const uint64_t *adj_u = bs_crow(adj, u, ntw);
            for (int tw = (u >> 6); tw < ntw; ++tw) {
                uint64_t mask = adj_u[tw];
                int base = tw << 6;
                while (mask) {
                    int b = ctz64(mask);
                    int v = base + b;
                    mask &= (mask - 1ULL);
                    if (v <= u) continue;
                    if (!pv_ensure(&adj_cache[u], adj_cache[u].len + 1)) {
                        return EINPATH_ERR_OOM;
                    }
                    CachedPair *cp = &adj_cache[u].data[adj_cache[u].len++];
                    cp->v = v;
                    cp->ver = 0;
                }
            }
        }
    }

    int n_act = n;
    for (int i = 0; i < n; ++i) act_list[i] = i;

    double sum_imb = 0.0;
    double sum_shn = 0.0;
    int peak_step = 0;

    for (int step = 0; step < n - 1; ++step) {
        double prog_frac = (n > 2) ? ((double)step / (double)(n - 2)) : 1.0;
        int best_u = -1, best_v = -1;
        double best_imb = 0.0, best_shn = 0.0;

        if (use_incremental) {
            if (temp <= 1e-12) {
                double best_val = 1e30;
                int have_cand = 0;
                for (int ia = 0; ia < n_act; ++ia) {
                    int u = act_list[ia];
                    PairVec *pv = &adj_cache[u];
                    int plen = pv->len;
                    if (plen == 0) continue;
                    uint32_t ver_u = node_ver[u];
                    CachedPair *pd = pv->data;
                    for (int j = 0; j < plen; ++j) {
                        CachedPair *cp = &pd[j];
                        int v = cp->v;
                        uint32_t need = ver_u > node_ver[v] ? ver_u : node_ver[v];
                        if (cp->ver < need) {
                            compute_pair_static_features(
                                g, pg, rs, u, v, rule_id, weights,
                                &cp->log_out, &cp->imbalance, &cp->shared_nbr,
                                &cp->c0, &cp->c1, &cp->c2
                            );
                            cp->ver = need;
                            (*io_pairs_recomputed)++;
                        }
                        double sc = eval_live_score(
                            rule_id, weights, cp->c0, cp->c1, cp->c2,
                            cp->log_out, cur_peak, prog_frac
                        );
                        (*io_pairs_scored)++;
                        if (!have_cand || sc < best_val - 1e-12) {
                            have_cand = 1;
                            best_val = sc;
                            best_u = u;
                            best_v = v;
                            best_imb = cp->imbalance;
                            best_shn = cp->shared_nbr;
                        }
                    }
                }
                if (!have_cand) {
                    /* Disconnected outer-product fallback */
                    for (int ia = 0; ia < n_act; ++ia) {
                        int u = act_list[ia];
                        for (int ib = ia + 1; ib < n_act; ++ib) {
                            int v = act_list[ib];
                            double lout, imb, shn, c0, c1, c2;
                            compute_pair_static_features(
                                g, pg, rs, u, v, rule_id, weights,
                                &lout, &imb, &shn, &c0, &c1, &c2
                            );
                            double sc = eval_live_score(
                                rule_id, weights, c0, c1, c2, lout, cur_peak, prog_frac
                            );
                            (*io_pairs_recomputed)++;
                            (*io_pairs_scored)++;
                            if (!have_cand || sc < best_val - 1e-12) {
                                have_cand = 1;
                                best_val = sc;
                                best_u = u;
                                best_v = v;
                                best_imb = imb;
                                best_shn = shn;
                            }
                        }
                    }
                }
            } else {
                size_t n_cands = 0;
                double min_sc = 1e30, max_sc = -1e30;
                for (int ia = 0; ia < n_act; ++ia) {
                    int u = act_list[ia];
                    PairVec *pv = &adj_cache[u];
                    int plen = pv->len;
                    if (plen == 0) continue;
                    uint32_t ver_u = node_ver[u];
                    CachedPair *pd = pv->data;
                    for (int j = 0; j < plen; ++j) {
                        CachedPair *cp = &pd[j];
                        int v = cp->v;
                        uint32_t need = ver_u > node_ver[v] ? ver_u : node_ver[v];
                        if (cp->ver < need) {
                            compute_pair_static_features(
                                g, pg, rs, u, v, rule_id, weights,
                                &cp->log_out, &cp->imbalance, &cp->shared_nbr,
                                &cp->c0, &cp->c1, &cp->c2
                            );
                            cp->ver = need;
                            (*io_pairs_recomputed)++;
                        }
                        double sc = eval_live_score(
                            rule_id, weights, cp->c0, cp->c1, cp->c2,
                            cp->log_out, cur_peak, prog_frac
                        );
                        (*io_pairs_scored)++;
                        if (!grow_cands(io_cands, io_cands_cap, n_cands + 1)) return EINPATH_ERR_OOM;
                        CandPair *cands = *io_cands;
                        cands[n_cands].u = u;
                        cands[n_cands].v = v;
                        cands[n_cands].score = sc;
                        cands[n_cands].imbalance = cp->imbalance;
                        cands[n_cands].shared_nbr = cp->shared_nbr;
                        n_cands++;
                        if (sc < min_sc) min_sc = sc;
                        if (sc > max_sc) max_sc = sc;
                    }
                }
                if (n_cands == 0) {
                    for (int ia = 0; ia < n_act; ++ia) {
                        int u = act_list[ia];
                        for (int ib = ia + 1; ib < n_act; ++ib) {
                            int v = act_list[ib];
                            double lout, imb, shn, c0, c1, c2;
                            compute_pair_static_features(
                                g, pg, rs, u, v, rule_id, weights,
                                &lout, &imb, &shn, &c0, &c1, &c2
                            );
                            double sc = eval_live_score(
                                rule_id, weights, c0, c1, c2, lout, cur_peak, prog_frac
                            );
                            (*io_pairs_recomputed)++;
                            (*io_pairs_scored)++;
                            if (!grow_cands(io_cands, io_cands_cap, n_cands + 1)) return EINPATH_ERR_OOM;
                            CandPair *cands = *io_cands;
                            cands[n_cands].u = u;
                            cands[n_cands].v = v;
                            cands[n_cands].score = sc;
                            cands[n_cands].imbalance = imb;
                            cands[n_cands].shared_nbr = shn;
                            n_cands++;
                            if (sc < min_sc) min_sc = sc;
                            if (sc > max_sc) max_sc = sc;
                        }
                    }
                }
                CandPair *cands = *io_cands;
                size_t best_ci = 0;
                if (n_cands > 1) {
                    double spread = max_sc - min_sc;
                    if (spread < 0.25) spread = 0.25;
                    if (spread > 40.0) spread = 40.0;
                    double noise_scale = temp * spread * 0.25;
                    double best_val = 1e30;
                    for (size_t ci = 0; ci < n_cands; ++ci) {
                        double noisy = cands[ci].score - noise_scale * rng_gumbel(rng_state);
                        if (noisy < best_val) {
                            best_val = noisy;
                            best_ci = ci;
                        }
                    }
                }
                best_u = cands[best_ci].u;
                best_v = cands[best_ci].v;
                best_imb = cands[best_ci].imbalance;
                best_shn = cands[best_ci].shared_nbr;
            }
        } else {
            /* Non-incremental full-rescan reference path (for built-in parity testing) */
            size_t n_cands = 0;
            for (int ia = 0; ia < n_act; ++ia) {
                int u = act_list[ia];
                const uint64_t *adj_u = bs_crow(adj, u, ntw);
                for (int tw = 0; tw < ntw; ++tw) {
                    uint64_t mask = adj_u[tw];
                    int base = tw << 6;
                    while (mask) {
                        int b = ctz64(mask);
                        int v = base + b;
                        mask &= (mask - 1ULL);
                        if (v <= u || !active[v]) continue;
                        if (!grow_cands(io_cands, io_cands_cap, n_cands + 1)) return EINPATH_ERR_OOM;
                        (*io_cands)[n_cands].u = u;
                        (*io_cands)[n_cands].v = v;
                        n_cands++;
                    }
                }
            }
            if (n_cands == 0) {
                for (int ia = 0; ia < n_act; ++ia) {
                    int u = act_list[ia];
                    for (int ib = ia + 1; ib < n_act; ++ib) {
                        int v = act_list[ib];
                        if (!grow_cands(io_cands, io_cands_cap, n_cands + 1)) return EINPATH_ERR_OOM;
                        (*io_cands)[n_cands].u = u;
                        (*io_cands)[n_cands].v = v;
                        n_cands++;
                    }
                }
            }
            CandPair *cands = *io_cands;
            double min_sc = 1e30, max_sc = -1e30;
            for (size_t ci = 0; ci < n_cands; ++ci) {
                int u = cands[ci].u;
                int v = cands[ci].v;
                double lout, imb, shn, c0, c1, c2;
                compute_pair_static_features(
                    g, pg, rs, u, v, rule_id, weights,
                    &lout, &imb, &shn, &c0, &c1, &c2
                );
                double sc = eval_live_score(rule_id, weights, c0, c1, c2, lout, cur_peak, prog_frac);
                cands[ci].score = sc;
                cands[ci].imbalance = imb;
                cands[ci].shared_nbr = shn;
                if (sc < min_sc) min_sc = sc;
                if (sc > max_sc) max_sc = sc;
                (*io_pairs_recomputed)++;
                (*io_pairs_scored)++;
            }
            size_t best_ci = 0;
            if (temp <= 1e-12 || n_cands <= 1) {
                double best_val = cands[0].score;
                for (size_t ci = 1; ci < n_cands; ++ci) {
                    if (cands[ci].score < best_val - 1e-12) {
                        best_val = cands[ci].score;
                        best_ci = ci;
                    }
                }
            } else {
                double spread = max_sc - min_sc;
                if (spread < 0.25) spread = 0.25;
                if (spread > 40.0) spread = 40.0;
                double noise_scale = temp * spread * 0.25;
                double best_val = 1e30;
                for (size_t ci = 0; ci < n_cands; ++ci) {
                    double noisy = cands[ci].score - noise_scale * rng_gumbel(rng_state);
                    if (noisy < best_val) {
                        best_val = noisy;
                        best_ci = ci;
                    }
                }
            }
            best_u = cands[best_ci].u;
            best_v = cands[best_ci].v;
            best_imb = cands[best_ci].imbalance;
            best_shn = cands[best_ci].shared_nbr;
        }

        int u = best_u;
        int v = best_v;
        sum_imb += best_imb;
        sum_shn += best_shn;

        out_ssa_u[step] = ssa_id[u];
        out_ssa_v[step] = ssa_id[v];

        /* Apply contraction (u, v) -> new tensor stored in slot u, deactivate slot v */
        uint64_t *lu = bs_row(legs, u, nw);
        const uint64_t *lv = bs_crow(legs, v, nw);
        for (int w = 0; w < nw; ++w) uni[w] = lu[w] | lv[w];
        bs_zero(out_m, nw);
        for (int w = 0; w < nw; ++w) {
            uint64_t x = uni[w];
            int base = w << 6;
            while (x) {
                int b = ctz64(x);
                int e = base + b;
                int in_u = (int)((lu[w] >> b) & 1ULL);
                int in_v = (int)((lv[w] >> b) & 1ULL);
                int cnt_uv = in_u + in_v;
                int keep = g->idx_is_output[e] || (rem_cnt[e] > cnt_uv);
                rem_cnt[e] = rem_cnt[e] - cnt_uv + (keep ? 1 : 0);
                if (keep) bs_set(out_m, e);
                if (!g->idx_is_output[e]) {
                    bs_clear(elim_on_1, e);
                    bs_clear(elim_on_2, e);
                    bs_clear(rem3_mask, e);
                    if (rem_cnt[e] == 1) bs_set(elim_on_1, e);
                    else if (rem_cnt[e] == 2) bs_set(elim_on_2, e);
                    else if (rem_cnt[e] == 3) bs_set(rem3_mask, e);
                }
                x &= (x - 1ULL);
            }
        }

        if (ext) {
            /* Merged tensor's legs become a primal clique; eliminated indices leave every row */
            uint64_t *pco = rs->pco;
            for (int w = 0; w < nw; ++w) elim_step[w] = uni[w] & (~out_m[w]);
            for (int w = 0; w < nw; ++w) {
                uint64_t x = out_m[w];
                int base = w << 6;
                while (x) {
                    int b = ctz64(x);
                    x &= (x - 1ULL);
                    uint64_t *pe = bs_row(pco, base + b, nw);
                    for (int w2 = 0; w2 < nw; ++w2) pe[w2] = (pe[w2] | out_m[w2]) & (~elim_step[w2]);
                    rs->pclq[base + b] = pco_clique_weight(pe, nw, base + b, g->idx_log2, all_one);
                }
            }
        }

        double mu_d = (double)mass[u];
        double mv_d = (double)mass[v];
        double ms_d = mu_d + mv_d;
        x1[u] = (mu_d * x1[u] + mv_d * x1[v]) / ms_d;
        x2[u] = (mu_d * x2[u] + mv_d * x2[v]) / ms_d;
        periph[u] = (mu_d * periph[u] + mv_d * periph[v]) / ms_d;
        axis_pos[u] = (mu_d * axis_pos[u] + mv_d * axis_pos[v]) / ms_d;
        if (mass[v] > mass[u]) comm[u] = comm[v];
        mass[u] += mass[v];
        ssa_id[u] = n + step;
        bs_copy(lu, out_m, nw);
        if (rs->occ_on) {
            rs->occ[u] = bs_word_occupancy(out_m, nw);
            /* Other live tensors keep their c1: a merge never moves their legs into or out of
             * elim_on_1 (their shared hyperedges keep >= 2 holders; eliminated legs are not theirs). */
            rs->c1[u] = bs_and_popcount(out_m, elim_on_1, nw);
        }
        lsize[u] = bs_sum_log2_fast(out_m, nw, g->idx_log2, all_one);
        rank_t[u] = bs_popcount(out_m, nw);
        if (lsize[u] > cur_peak + 1e-9) {
            cur_peak = lsize[u];
            peak_step = step;
        }

        /* Deactivate v & update exact adjacency bitsets and incremental pair cache */
        active[v] = 0;
        for (int i = 0; i < n_act; ++i) {
            if (act_list[i] == v) {
                act_list[i] = act_list[n_act - 1];
                n_act--;
                break;
            }
        }

        uint64_t *adj_row_u = bs_row(adj, u, ntw);
        uint64_t *adj_row_v = bs_row(adj, v, ntw);
        bs_copy(old_adj_u, adj_row_u, ntw);
        bs_copy(old_adj_v, adj_row_v, ntw);
        for (int tw = 0; tw < ntw; ++tw) {
            cand_nb[tw] = old_adj_u[tw] | old_adj_v[tw];
        }
        bs_clear(cand_nb, u);
        bs_clear(cand_nb, v);
        bs_zero(adj_row_u, ntw);
        bs_zero(adj_row_v, ntw);

        uint32_t next_ver = (uint32_t)(step + 2);
        if (use_incremental) {
            adj_cache[u].len = 0;
            adj_cache[v].len = 0;
        }

        for (int tw = 0; tw < ntw; ++tw) {
            uint64_t mm = cand_nb[tw];
            int base = tw << 6;
            while (mm) {
                int b = ctz64(mm);
                int z = base + b;
                mm &= (mm - 1ULL);
                if (!active[z]) continue;
                int was_u = bs_test(old_adj_u, z);
                int was_v = bs_test(old_adj_v, z);
                uint64_t *adj_row_z = bs_row(adj, z, ntw);
                bs_clear(adj_row_z, u);
                bs_clear(adj_row_z, v);
                if (use_incremental && was_v && z < v) {
                    pv_remove_v(&adj_cache[z], v);
                }
                int now_u = bs_any_and(lu, bs_crow(legs, z, nw), nw);
                if (now_u) {
                    bs_set(adj_row_u, z);
                    bs_set(adj_row_z, u);
                    if (use_incremental) {
                        if (z > u) {
                            if (!pv_ensure(&adj_cache[u], adj_cache[u].len + 1)) {
                                return EINPATH_ERR_OOM;
                            }
                            CachedPair *cp = &adj_cache[u].data[adj_cache[u].len++];
                            cp->v = z;
                            cp->ver = 0;
                        } else if (!was_u) {
                            if (!pv_insert_sorted(&adj_cache[z], u)) {
                                return EINPATH_ERR_OOM;
                            }
                        }
                    }
                } else if (use_incremental && was_u && z < u) {
                    pv_remove_v(&adj_cache[z], u);
                }
                node_ver[z] = next_ver;
            }
        }
        node_ver[u] = next_ver;
    }

    *out_mean_imb = (n > 1) ? (sum_imb / (double)(n - 1)) : 0.0;
    *out_mean_shn = (n > 1) ? (sum_shn / (double)(n - 1)) : 0.0;
    *out_early_peak_frac = (n > 1) ? ((double)peak_step / (double)(n - 1)) : 0.0;
    return EINPATH_OK;
}

/* =========================================================================
 * Multi-Start Candidate Pool (Top-K=4 Diverse Restarts + Protected r=0)
 * ========================================================================= */

typedef struct {
    int32_t is_r0;
    double  raw_l10;
    double  raw_pk;
    double  imb;
    double  shn;
    double  epf;
    int32_t *ssa_u;   /* n */
    int32_t *ssa_v;   /* n */
    ContractionTreeC tr;
} RestartCand;

#define POOL_SLOTS (TOP_K_RESTARTS + 2)

typedef struct {
    RestartCand *store[POOL_SLOTS];
    int n_store;
    RestartCand *free_list[POOL_SLOTS];
    int n_free;
    int n;
    int nw;
} CandArena;

static void cand_free(RestartCand *c) {
    if (!c) return;
    free(c->ssa_u);
    free(c->ssa_v);
    tree_free(&c->tr);
    free(c);
}

static RestartCand *arena_get(CandArena *ar) {
    if (ar->n_free > 0) return ar->free_list[--ar->n_free];
    if (ar->n_store >= POOL_SLOTS) return NULL;
    RestartCand *c = (RestartCand *)calloc(1, sizeof(RestartCand));
    if (!c) return NULL;
    c->ssa_u = (int32_t *)ep_malloc((size_t)ar->n, sizeof(int32_t));
    c->ssa_v = (int32_t *)ep_malloc((size_t)ar->n, sizeof(int32_t));
    if (!c->ssa_u || !c->ssa_v || tree_alloc(&c->tr, ar->n, ar->nw) != EINPATH_OK) {
        free(c->ssa_u);
        free(c->ssa_v);
        free(c);
        return NULL;
    }
    ar->store[ar->n_store++] = c;
    return c;
}

static void arena_release(CandArena *ar, RestartCand *c) {
    if (c && ar->n_free < POOL_SLOTS) ar->free_list[ar->n_free++] = c;
}

static void arena_destroy(CandArena *ar) {
    for (int i = 0; i < ar->n_store; ++i) cand_free(ar->store[i]);
    ar->n_store = 0;
    ar->n_free = 0;
}

static inline int cand_better(double l10_a, double pk_a, double l10_b, double pk_b) {
    return (l10_a < l10_b - 1e-9) || (fabs(l10_a - l10_b) <= 1e-9 && pk_a < pk_b - 1e-9);
}

/* =========================================================================
 * Input validation
 * ========================================================================= */

static int validate_graph(const EinpathGraphC *g) {
    if (!g) return EINPATH_ERR_BAD_INPUT;
    int n = g->n_tensors;
    int m = g->n_indices;
    if (n < 2 || n > EINPATH_MAX_TENSORS || m < 0 || m > EINPATH_MAX_INDICES) {
        return EINPATH_ERR_LIMITS;
    }
    if (!g->tensor_ptr) return EINPATH_ERR_BAD_INPUT;
    if (m > 0 && (!g->idx_log2 || !g->idx_is_output)) return EINPATH_ERR_BAD_INPUT;
    if (g->tensor_ptr[0] != 0) return EINPATH_ERR_BAD_INPUT;
    for (int u = 0; u < n; ++u) {
        if (g->tensor_ptr[u + 1] < g->tensor_ptr[u]) return EINPATH_ERR_BAD_INPUT;
    }
    int32_t total = g->tensor_ptr[n];
    if (total > 0 && !g->tensor_idx) return EINPATH_ERR_BAD_INPUT;
    for (int32_t p = 0; p < total; ++p) {
        int e = g->tensor_idx[p];
        if (e < 0 || e >= m) return EINPATH_ERR_BAD_INPUT;
    }
    for (int e = 0; e < m; ++e) {
        double l2 = g->idx_log2[e];
        if (!(l2 >= 0.0 && l2 <= 1e9)) return EINPATH_ERR_BAD_INPUT;
    }
    return EINPATH_OK;
}

/* =========================================================================
 * Public C99 Entrypoints
 * ========================================================================= */

EINPATH_EXPORT int32_t einpath_abi_version(void) {
    return EINPATH_ABI_VERSION;
}

EINPATH_EXPORT void einpath_limits(int32_t *max_tensors, int32_t *max_indices, int32_t *num_features) {
    if (max_tensors) *max_tensors = EINPATH_MAX_TENSORS;
    if (max_indices) *max_indices = EINPATH_MAX_INDICES;
    if (num_features) *num_features = NUM_FEATURES;
}

EINPATH_EXPORT int32_t einpath_eval(
    const EinpathGraphC *g,
    int32_t mode,
    int32_t rule_id,
    const double *weights,      /* RULE_LINEAR: 24, RULE_LINEAR_X: 30; otherwise nullable */
    int32_t max_restarts,
    int32_t reconf_k,
    int32_t reconf_sweeps,
    double max_time_ms,
    uint64_t seed,
    int32_t flags,
    int32_t *out_ssa_u,         /* nullable; length n_tensors - 1 */
    int32_t *out_ssa_v,         /* nullable; length n_tensors - 1 */
    EinpathOutC *out
) {
    EinpathOutC dummy;
    if (!out) out = &dummy;
    memset(out, 0, sizeof(*out));
    double t0 = now_ms();

    int vrc = validate_graph(g);
    if (vrc != EINPATH_OK) {
        out->err_code = vrc;
        return vrc;
    }
    if (rule_id != RULE_COMPACT && rule_id != RULE_PRIMARY && rule_id != RULE_LINEAR &&
        rule_id != RULE_LINEAR_X) {
        out->err_code = EINPATH_ERR_BAD_RULE;
        return EINPATH_ERR_BAD_RULE;
    }
    if ((rule_id == RULE_LINEAR || rule_id == RULE_LINEAR_X) && !weights) {
        out->err_code = EINPATH_ERR_BAD_RULE;
        return EINPATH_ERR_BAD_RULE;
    }

    int n = g->n_tensors;
    int ext = rule_needs_ext(rule_id);
    int rc = EINPATH_OK;

    PrecompGraph pg;
    RolloutState rs;
    TreeWork tw;
    CandArena arena;
    CandPair *cands_buf = NULL;
    size_t cands_cap = 0;
    memset(&pg, 0, sizeof(pg));
    memset(&rs, 0, sizeof(rs));
    memset(&tw, 0, sizeof(tw));
    memset(&arena, 0, sizeof(arena));

    rc = compute_static_features(g, &pg);
    if (rc != EINPATH_OK || (flags & FLAG_GUARD_ONLY)) goto done;
    arena.n = n;
    arena.nw = pg.nw;

    rc = rollout_alloc(&rs, n, pg.m, pg.nw, pg.ntw, ext);
    if (rc != EINPATH_OK) goto done;
    rc = treework_alloc(&tw, n, pg.m, pg.nw);
    if (rc != EINPATH_OK) goto done;

    cands_cap = (size_t)n * 32;
    if (cands_cap < 256) cands_cap = 256;
    cands_buf = (CandPair *)ep_malloc(cands_cap, sizeof(CandPair));
    if (!cands_buf) { rc = EINPATH_ERR_OOM; goto done; }

    int use_inc = (flags & FLAG_NO_INCREMENTAL) ? 0 : 1;
    int max_r = (mode == MODE_SINGLE) ? 1 : max_restarts;
    if (max_r < 1) max_r = 1;
    if (mode == MODE_MULTISTART && max_time_ms > 0.0 && max_r < 100000) max_r = 100000;

    static const double temp_ladder[8] = {0.0, 0.0, 0.08, 0.16, 0.28, 0.45, 0.70, 1.05};
    uint64_t rng_state = seed ^ 0x9e3779b97f4a7c15ULL;
    int64_t pairs_scored = 0, pairs_recomputed = 0;

    RestartCand *pool[TOP_K_RESTARTS];
    RestartCand *r0_keep = NULL;   /* r=0 candidate if it was evicted from the top-K pool */
    int n_top = 0;
    int have_r0 = 0;

    double rollout_cutoff_ms = (max_time_ms > 0.0) ? (max_time_ms * 0.72) : 0.0;

    for (int r = 0; r < max_r; ++r) {
        if (r > 0 && max_time_ms > 0.0 && (now_ms() - t0) >= rollout_cutoff_ms) {
            break;
        }
        double temp = 0.0;
        int flip_axis = 0;
        if (mode == MODE_MULTISTART) {
            temp = (r < 2) ? 0.0 : temp_ladder[2 + ((r - 2) % 6)];
            flip_axis = (r & 1);
        }

        RestartCand *cur = arena_get(&arena);
        if (!cur) { rc = EINPATH_ERR_OOM; goto done; }

        double imb = 0.0, shn = 0.0, epf = 0.0;
        rc = run_single_rollout(
            g, &pg, &rs, &cands_buf, &cands_cap,
            rule_id, weights, use_inc, temp, flip_axis, &rng_state,
            cur->ssa_u, cur->ssa_v, &imb, &shn, &epf,
            &pairs_scored, &pairs_recomputed
        );
        if (rc != EINPATH_OK) goto done;
        rc = tree_build_from_ssa(g, &pg, &tw, cur->ssa_u, cur->ssa_v, &cur->tr);
        if (rc != EINPATH_OK) goto done;
        double l10 = 0.0, pk = 0.0;
        tree_recompute_metrics(&cur->tr, &l10, &pk);
        cur->is_r0 = (r == 0) ? 1 : 0;
        cur->raw_l10 = l10;
        cur->raw_pk = pk;
        cur->imb = imb;
        cur->shn = shn;
        cur->epf = epf;
        out->restarts_run++;
        if (r == 0) have_r0 = 1;

        /* Skip exact structural/metric duplicates in the top-K diverse pool */
        int dup = 0;
        for (int j = 0; j < n_top; ++j) {
            if (fabs(pool[j]->raw_l10 - l10) <= 1e-9 &&
                fabs(pool[j]->raw_pk - pk) <= 1e-9 &&
                fabs(pool[j]->imb - imb) <= 1e-6 &&
                fabs(pool[j]->shn - shn) <= 1e-6) {
                dup = 1;
                break;
            }
        }
        if (dup) {
            arena_release(&arena, cur);
            continue;
        }

        if (n_top < TOP_K_RESTARTS) {
            pool[n_top++] = cur;
        } else {
            int worst = 0;
            for (int j = 1; j < n_top; ++j) {
                if (cand_better(pool[worst]->raw_l10, pool[worst]->raw_pk, pool[j]->raw_l10, pool[j]->raw_pk)) {
                    worst = j;
                }
            }
            if (cand_better(l10, pk, pool[worst]->raw_l10, pool[worst]->raw_pk)) {
                RestartCand *old = pool[worst];
                pool[worst] = cur;
                if (old->is_r0) r0_keep = old;
                else arena_release(&arena, old);
            } else {
                arena_release(&arena, cur);
            }
        }
    }

    /* Sort top-K ascending by raw (l10, pk) */
    for (int i = 1; i < n_top; ++i) {
        RestartCand *key = pool[i];
        int j = i - 1;
        while (j >= 0 && cand_better(key->raw_l10, key->raw_pk, pool[j]->raw_l10, pool[j]->raw_pk)) {
            pool[j + 1] = pool[j];
            j--;
        }
        pool[j + 1] = key;
    }

    /* Guarantee deterministic r=0 is also evaluated post-DP so multi-start never regresses vs 1shot */
    RestartCand *evals[TOP_K_RESTARTS + 1];
    int n_eval = 0;
    for (int i = 0; i < n_top; ++i) evals[n_eval++] = pool[i];
    if (have_r0) {
        int r0_present = 0;
        for (int i = 0; i < n_top; ++i) {
            if (pool[i]->is_r0) { r0_present = 1; break; }
        }
        if (!r0_present && r0_keep) evals[n_eval++] = r0_keep;
    }

    int best_idx = 0;
    double best_final_l10 = 1e30;
    double best_final_pk = 1e30;
    int best_swaps = 0;
    int sweeps = reconf_sweeps > 0 ? reconf_sweeps : (reconf_k <= 5 ? 2 : 3);

    for (int ci = 0; ci < n_eval; ++ci) {
        RestartCand *cand = evals[ci];
        int swaps = 0;
        if (reconf_k >= 3) {
            int within_budget = (ci == 0) || (max_time_ms <= 0.0) || ((now_ms() - t0) < max_time_ms);
            if (within_budget) {
                swaps = tree_reconfigure_dp(g, &pg, &tw, &cand->tr, reconf_k, sweeps);
            } else if (cand->is_r0) {
                /* Fast k=5 floor on r=0 guarantees multistart <= 1shot even under tight budgets */
                int fk = reconf_k < 5 ? reconf_k : 5;
                swaps = tree_reconfigure_dp(g, &pg, &tw, &cand->tr, fk, 2);
            }
        }
        double fl10 = 0.0, fpk = 0.0;
        tree_recompute_metrics(&cand->tr, &fl10, &fpk);
        if (ci == 0 || cand_better(fl10, fpk, best_final_l10, best_final_pk)) {
            best_idx = ci;
            best_final_l10 = fl10;
            best_final_pk = fpk;
            best_swaps = swaps;
        }
    }

    RestartCand *winner = evals[best_idx];
    if (best_swaps > 0) {
        emit_ssa_postorder(&winner->tr, &tw, winner->ssa_u, winner->ssa_v);
        rc = tree_build_from_ssa(g, &pg, &tw, winner->ssa_u, winner->ssa_v, &winner->tr);
        if (rc != EINPATH_OK) goto done;
        tree_recompute_metrics(&winner->tr, &best_final_l10, &best_final_pk);
    }

    if (out_ssa_u && out_ssa_v) {
        for (int s = 0; s < n - 1; ++s) {
            out_ssa_u[s] = winner->ssa_u[s];
            out_ssa_v[s] = winner->ssa_v[s];
        }
    }

    out->reconf_swaps = best_swaps;
    out->valid_tree = 1;
    out->log10_flops = best_final_l10;
    out->log2_peak = best_final_pk;
    out->log10_flops_raw = winner->raw_l10;
    out->log2_peak_raw = winner->raw_pk;
    out->mean_imbalance = winner->imb;
    out->mean_shared_nbr = winner->shn;
    out->early_peak_frac = winner->epf;
    out->pairs_scored = pairs_scored;
    out->pairs_recomputed = pairs_recomputed;
    rc = EINPATH_OK;

done:
    free(cands_buf);
    arena_destroy(&arena);
    treework_free(&tw);
    rollout_free(&rs);
    precomp_free(&pg);
    out->err_code = rc;
    if (rc == EINPATH_OK) {
        out->wall_ms = now_ms() - t0;
    } else {
        out->valid_tree = 0;
    }
    return rc;
}
