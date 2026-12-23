/*
 * einpath_engine.c — Fast C99 bitset tensor-network contraction path engine.
 *
 * Copyright 2026 Blake Jacobs
 * Licensed under the Apache License, Version 2.0.
 *
 * Implements:
 *   - Static hypergraph feature precomputation (double-BFS diameter/periphery,
 *     2D lazy-random-walk spectral coordinates, weighted label-propagation communities)
 *   - Incremental 2-hop affected-neighborhood pair-feature caching (exact bitset
 *     hyperedge elimination and 1-hop lookahead, O(local_deg^2) per step)
 *   - Frozen compact and primary nonlinear scoring rules + arbitrary 24-weight linear rule
 *   - Multi-start Gumbel-perturbed search with top-K=4 diverse post-DP tree selection
 *   - Exact k<=7 subset-DP local subtree reconfiguration with full SSA re-verification
 */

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
static inline int ctz64(uint64_t x) { return __builtin_ctzll(x); }
static inline int ctz32(uint32_t x) { return __builtin_ctz(x); }
static inline int popcnt64(uint64_t x) { return __builtin_popcountll(x); }
#endif

#define MAX_TENSORS     2048
#define MAX_INDICES     2048
#define MAX_WORDS       32    /* 32 * 64 = 2048 indices */
#define MAX_TWORDS      32    /* 32 * 64 = 2048 tensors */
#define MAX_NODES       4096  /* 2 * MAX_TENSORS */
#define NUM_FEATURES    24
#define MAX_RECONF_K    7
#define TOP_K_RESTARTS  4

#define RULE_COMPACT    0
#define RULE_PRIMARY    1
#define RULE_LINEAR     2

#define MODE_SINGLE     0
#define MODE_MULTISTART 1

#define FLAG_NO_INCREMENTAL 1

#define EINPATH_OK               0
#define EINPATH_ERR_LIMITS       1
#define EINPATH_ERR_INVALID_TREE 2
#define EINPATH_ERR_BAD_RULE     3
#define EINPATH_ERR_OOM          4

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

typedef struct {
    uint64_t w[MAX_WORDS];
} BitMask;

typedef struct {
    uint64_t w[MAX_TWORDS];
} TMask;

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

static inline void bm_zero(BitMask *m, int nw) {
    for (int i = 0; i < nw; ++i) m->w[i] = 0ULL;
}

static inline void bm_set(BitMask *m, int bit) {
    m->w[bit >> 6] |= (1ULL << (bit & 63));
}

static inline void bm_clear(BitMask *m, int bit) {
    m->w[bit >> 6] &= ~(1ULL << (bit & 63));
}

static inline int bm_any_and(const BitMask *a, const BitMask *b, int nw) {
    uint64_t acc = 0ULL;
    for (int i = 0; i < nw; ++i) acc |= (a->w[i] & b->w[i]);
    return acc != 0ULL;
}

static inline int bm_equal(const BitMask *a, const BitMask *b, int nw) {
    uint64_t diff = 0ULL;
    for (int i = 0; i < nw; ++i) diff |= (a->w[i] ^ b->w[i]);
    return diff == 0ULL;
}

static inline int bm_popcount(const BitMask *m, int nw) {
    int c = 0;
    for (int w = 0; w < nw; ++w) c += popcnt64(m->w[w]);
    return c;
}

static inline double bm_sum_log2(const BitMask *m, int nw, const double *idx_log2) {
    double s = 0.0;
    for (int w = 0; w < nw; ++w) {
        uint64_t x = m->w[w];
        int base = w << 6;
        while (x) {
            int b = ctz64(x);
            s += idx_log2[base + b];
            x &= (x - 1ULL);
        }
    }
    return s;
}

static inline double bm_sum_log2_fast(const BitMask *m, int nw, const double *idx_log2, int all_one) {
    if (all_one) return (double)bm_popcount(m, nw);
    return bm_sum_log2(m, nw, idx_log2);
}

static inline void tm_zero(TMask *m, int ntw) {
    for (int i = 0; i < ntw; ++i) m->w[i] = 0ULL;
}

static inline void tm_set(TMask *m, int bit) {
    m->w[bit >> 6] |= (1ULL << (bit & 63));
}

static inline void tm_clear(TMask *m, int bit) {
    m->w[bit >> 6] &= ~(1ULL << (bit & 63));
}

static inline int tm_test(const TMask *m, int bit) {
    return (int)((m->w[bit >> 6] >> (bit & 63)) & 1ULL);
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
    BitMask init_legs[MAX_TENSORS];
    TMask   init_adj[MAX_TENSORS];
    BitMask output_mask;
    double  init_log2_size[MAX_TENSORS];
    int16_t init_deg[MAX_INDICES];
    double  x1[MAX_TENSORS];
    double  x2[MAX_TENSORS];
    double  periph[MAX_TENSORS];
    double  axis_pos[MAX_TENSORS];
    int32_t comm[MAX_TENSORS];
} PrecompGraph;

static int compute_static_features(const EinpathGraphC *g, PrecompGraph *pg) {
    int n = g->n_tensors;
    int m = g->n_indices;
    int nw = (m + 63) >> 6;
    if (nw < 1) nw = 1;
    int ntw = (n + 63) >> 6;
    if (ntw < 1) ntw = 1;
    pg->n = n;
    pg->m = m;
    pg->nw = nw;
    pg->ntw = ntw;

    int all_one = 1;
    bm_zero(&pg->output_mask, nw);
    for (int e = 0; e < m; ++e) {
        pg->init_deg[e] = 0;
        if (g->idx_is_output[e]) bm_set(&pg->output_mask, e);
        if (g->idx_log2[e] != 1.0) all_one = 0;
    }
    pg->all_log2_one = all_one;

    int32_t total_inc = 0;
    for (int u = 0; u < n; ++u) {
        bm_zero(&pg->init_legs[u], nw);
        tm_zero(&pg->init_adj[u], ntw);
        int beg = g->tensor_ptr[u];
        int end = g->tensor_ptr[u + 1];
        for (int p = beg; p < end; ++p) {
            int e = g->tensor_idx[p];
            if (e >= 0 && e < m) {
                if (!(pg->init_legs[u].w[e >> 6] & (1ULL << (e & 63)))) {
                    bm_set(&pg->init_legs[u], e);
                    pg->init_deg[e]++;
                    total_inc++;
                }
            }
        }
        pg->init_log2_size[u] = bm_sum_log2_fast(&pg->init_legs[u], nw, g->idx_log2, all_one);
    }

    /* Build index -> tensor incidence CSR so weighted adjacency is built in exact ascending e order */
    int32_t *inc_ptr = (int32_t *)malloc((size_t)(m + 1) * sizeof(int32_t));
    int32_t *inc_cur = (int32_t *)malloc((size_t)(m + 1) * sizeof(int32_t));
    int32_t *inc_ten = (int32_t *)malloc((size_t)(total_inc > 0 ? total_inc : 1) * sizeof(int32_t));
    double  *adj_w   = (double  *)calloc((size_t)n * (size_t)n, sizeof(double));
    int32_t *nbr_list = (int32_t *)malloc((size_t)n * (size_t)n * sizeof(int32_t));
    if (!inc_ptr || !inc_cur || !inc_ten || !adj_w || !nbr_list) {
        free(inc_ptr); free(inc_cur); free(inc_ten); free(adj_w); free(nbr_list);
        return EINPATH_ERR_OOM;
    }

    inc_ptr[0] = 0;
    for (int e = 0; e < m; ++e) {
        inc_cur[e] = inc_ptr[e];
        inc_ptr[e + 1] = inc_ptr[e] + pg->init_deg[e];
    }
    for (int u = 0; u < n; ++u) {
        for (int ww = 0; ww < nw; ++ww) {
            uint64_t x = pg->init_legs[u].w[ww];
            int base = ww << 6;
            while (x) {
                int b = ctz64(x);
                int e = base + b;
                inc_ten[inc_cur[e]++] = u;
                x &= (x - 1ULL);
            }
        }
    }

    for (int e = 0; e < m; ++e) {
        int d = pg->init_deg[e];
        if (d < 2) continue;
        double wt = g->idx_log2[e] / (double)(d - 1);
        int beg = inc_ptr[e];
        int end = inc_ptr[e + 1];
        for (int i = beg; i < end; ++i) {
            int u = inc_ten[i];
            size_t row_u = (size_t)u * (size_t)n;
            for (int j = i + 1; j < end; ++j) {
                int v = inc_ten[j];
                adj_w[row_u + (size_t)v] += wt;
            }
        }
    }
    free(inc_ptr);
    free(inc_cur);
    free(inc_ten);

    double deg_w[MAX_TENSORS];
    int32_t nbr_deg[MAX_TENSORS];
    for (int u = 0; u < n; ++u) {
        deg_w[u] = 0.0;
        nbr_deg[u] = 0;
    }

    for (int u = 0; u < n; ++u) {
        size_t row_u = (size_t)u * (size_t)n;
        for (int v = u + 1; v < n; ++v) {
            double w_uv = adj_w[row_u + (size_t)v];
            if (w_uv > 0.0) {
                adj_w[(size_t)v * (size_t)n + (size_t)u] = w_uv;
                deg_w[u] += w_uv;
                deg_w[v] += w_uv;
                nbr_list[row_u + (size_t)(nbr_deg[u]++)] = v;
                nbr_list[(size_t)v * (size_t)n + (size_t)(nbr_deg[v]++)] = u;
                tm_set(&pg->init_adj[u], v);
                tm_set(&pg->init_adj[v], u);
            }
        }
    }

    /* 1. Double-BFS peripheral eccentricity & diameter sweep coordinate */
    int32_t dist_a[MAX_TENSORS], dist_b[MAX_TENSORS], q[MAX_TENSORS];
    for (int u = 0; u < n; ++u) { dist_a[u] = -1; dist_b[u] = -1; }

    int start = 0;
    for (int u = 1; u < n; ++u) {
        if (deg_w[u] < deg_w[start] - 1e-12 ||
            (fabs(deg_w[u] - deg_w[start]) <= 1e-12 && pg->init_log2_size[u] < pg->init_log2_size[start])) {
            start = u;
        }
    }

    int qh = 0, qt = 0;
    int32_t tmp_d[MAX_TENSORS];
    for (int u = 0; u < n; ++u) tmp_d[u] = -1;
    tmp_d[start] = 0;
    q[qt++] = start;
    int pole_a = start;
    while (qh < qt) {
        int u = q[qh++];
        pole_a = u;
        size_t row_u = (size_t)u * (size_t)n;
        for (int k = 0; k < nbr_deg[u]; ++k) {
            int v = nbr_list[row_u + (size_t)k];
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
        size_t row_u = (size_t)u * (size_t)n;
        for (int k = 0; k < nbr_deg[u]; ++k) {
            int v = nbr_list[row_u + (size_t)k];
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
        size_t row_u = (size_t)u * (size_t)n;
        for (int k = 0; k < nbr_deg[u]; ++k) {
            int v = nbr_list[row_u + (size_t)k];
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
    double v1[MAX_TENSORS], v2[MAX_TENSORS], nxt[MAX_TENSORS], pi[MAX_TENSORS];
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
                size_t row_u = (size_t)u * (size_t)n;
                for (int k = 0; k < nbr_deg[u]; ++k) {
                    int nb = nbr_list[row_u + (size_t)k];
                    s += adj_w[row_u + (size_t)nb] * v1[nb];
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
                size_t row_u = (size_t)u * (size_t)n;
                for (int k = 0; k < nbr_deg[u]; ++k) {
                    int nb = nbr_list[row_u + (size_t)k];
                    s += adj_w[row_u + (size_t)nb] * v2[nb];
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
    int n_comm = (int)sqrt((double)n);
    if (n_comm < 2) n_comm = 2;
    if (n_comm > 12) n_comm = 12;
    int32_t ord[MAX_TENSORS];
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
        pg->comm[ord[i]] = (i * n_comm) / n;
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
            size_t row_u = (size_t)u * (size_t)n;
            for (int k = 0; k < nbr_deg[u]; ++k) {
                int nb = nbr_list[row_u + (size_t)k];
                c_wt[pg->comm[nb]] += adj_w[row_u + (size_t)nb];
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

    free(adj_w);
    free(nbr_list);
    return EINPATH_OK;
}

/* =========================================================================
 * Binary Contraction Tree + Exact k<=7 Subtree DP Reconfiguration
 * ========================================================================= */

typedef struct {
    int32_t n_leaves;
    int32_t root;
    int32_t left[MAX_NODES];
    int32_t right[MAX_NODES];
    int32_t parent[MAX_NODES];
    int32_t mass[MAX_NODES];
    BitMask legs[MAX_NODES];
    double  log2_size[MAX_NODES];
    double  log2_flops[MAX_NODES];
    double  total_log2_flops;
    double  peak_log2_size;
} ContractionTreeC;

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
    const int32_t *ssa_u,
    const int32_t *ssa_v,
    ContractionTreeC *tr
) {
    int n = pg->n;
    int m = pg->m;
    int nw = pg->nw;
    int all_one = pg->all_log2_one;
    tr->n_leaves = n;

    int16_t rem_cnt[MAX_INDICES];
    uint8_t active[MAX_NODES];
    for (int e = 0; e < m; ++e) rem_cnt[e] = pg->init_deg[e];
    for (int i = 0; i < 2 * n - 1; ++i) {
        tr->left[i] = -1;
        tr->right[i] = -1;
        tr->parent[i] = -1;
        active[i] = 0;
    }
    for (int i = 0; i < n; ++i) {
        tr->legs[i] = pg->init_legs[i];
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

        BitMask uni;
        BitMask out_m = {{0}};
        for (int w = 0; w < nw; ++w) uni.w[w] = tr->legs[u].w[w] | tr->legs[v].w[w];
        tr->log2_flops[p] = bm_sum_log2_fast(&uni, nw, g->idx_log2, all_one);

        for (int w = 0; w < nw; ++w) {
            uint64_t x = uni.w[w];
            int base = w << 6;
            while (x) {
                int b = ctz64(x);
                int e = base + b;
                int in_u = (int)((tr->legs[u].w[w] >> b) & 1ULL);
                int in_v = (int)((tr->legs[v].w[w] >> b) & 1ULL);
                int cnt_uv = in_u + in_v;
                int keep = g->idx_is_output[e] || (rem_cnt[e] > cnt_uv);
                rem_cnt[e] = (int16_t)(rem_cnt[e] - cnt_uv + (keep ? 1 : 0));
                if (keep) bm_set(&out_m, e);
                x &= (x - 1ULL);
            }
        }
        tr->legs[p] = out_m;
        tr->log2_size[p] = bm_sum_log2_fast(&out_m, nw, g->idx_log2, all_one);
    }

    tr->root = 2 * n - 2;
    if (!bm_equal(&tr->legs[tr->root], &pg->output_mask, nw)) {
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
    const BitMask *res_legs;
    const double  *res_log2_size;
    const double  *idx_log2;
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
    tr->left[nid] = lc;
    tr->right[nid] = rc;
    tr->parent[lc] = nid;
    tr->parent[rc] = nid;
    tr->mass[nid] = tr->mass[lc] + tr->mass[rc];
    tr->legs[nid] = ctx->res_legs[mask];
    tr->log2_size[nid] = ctx->res_log2_size[mask];

    BitMask uni;
    for (int w = 0; w < ctx->nw; ++w) uni.w[w] = tr->legs[lc].w[w] | tr->legs[rc].w[w];
    tr->log2_flops[nid] = bm_sum_log2_fast(&uni, ctx->nw, ctx->idx_log2, ctx->all_one);
    return nid;
}

static int tree_reconfigure_dp(
    const EinpathGraphC *g,
    const PrecompGraph *pg,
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

    BitMask sub_uni[1 << MAX_RECONF_K];
    BitMask res_legs[1 << MAX_RECONF_K];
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
            bm_zero(&sub_uni[0], nw);
            for (int m = 1; m <= full; ++m) {
                int lsb = ctz32((uint32_t)m);
                int prev = m & (m - 1);
                for (int w = 0; w < nw; ++w) {
                    sub_uni[m].w[w] = sub_uni[prev].w[w] | tr->legs[frontier[lsb]].w[w];
                }
            }

            BitMask ext_mask = tr->legs[root];
            for (int m = 1; m <= full; ++m) {
                if ((m & (m - 1)) == 0) {
                    int i = ctz32((uint32_t)m);
                    res_legs[m] = tr->legs[frontier[i]];
                    res_size[m] = tr->log2_size[frontier[i]];
                } else {
                    int comp = full ^ m;
                    for (int w = 0; w < nw; ++w) {
                        uint64_t out_need = ext_mask.w[w] | sub_uni[comp].w[w];
                        res_legs[m].w[w] = sub_uni[m].w[w] & out_need;
                    }
                    res_size[m] = bm_sum_log2_fast(&res_legs[m], nw, g->idx_log2, all_one);
                }
            }

            for (int m = 1; m <= full; ++m) {
                if ((m & (m - 1)) == 0) {
                    dp_flops[m] = -1e30;
                    dp_peak[m] = 0.0;
                    best_a[m] = 0;
                    continue;
                }
                double best_f = 1e30;
                double best_p = 1e30;
                int ba = 0;
                int have_under_cap = 0;

                for (int a = (m - 1) & m; a > 0; a = (a - 1) & m) {
                    int b = m ^ a;
                    if (a >= b) continue;
                    double step_f;
                    if (all_one) {
                        int pc = 0;
                        for (int w = 0; w < nw; ++w) pc += popcnt64(res_legs[a].w[w] | res_legs[b].w[w]);
                        step_f = (double)pc;
                    } else {
                        BitMask uni;
                        for (int w = 0; w < nw; ++w) uni.w[w] = res_legs[a].w[w] | res_legs[b].w[w];
                        step_f = bm_sum_log2(&uni, nw, g->idx_log2);
                    }
                    double tot_f = log2_add3(dp_flops[a], dp_flops[b], step_f);
                    double tot_p = dp_peak[a] > dp_peak[b] ? dp_peak[a] : dp_peak[b];
                    if (res_size[m] > tot_p) tot_p = res_size[m];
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
                dp_flops[m] = best_f;
                dp_peak[m] = best_p;
                best_a[m] = ba;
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

typedef struct {
    int32_t n_leaves;
    int32_t emit_idx;
    int32_t *ssa_u;
    int32_t *ssa_v;
    const ContractionTreeC *tr;
} EmitCtx;

static int emit_ssa_dfs(EmitCtx *ec, int node) {
    if (node < ec->n_leaves) return node;
    int lu = emit_ssa_dfs(ec, ec->tr->left[node]);
    int rv = emit_ssa_dfs(ec, ec->tr->right[node]);
    int idx = ec->emit_idx++;
    ec->ssa_u[idx] = lu;
    ec->ssa_v[idx] = rv;
    return ec->n_leaves + idx;
}

/* =========================================================================
 * Frozen Scoring Rules (Exact IEEE-754 Left-to-Right Evaluation)
 * ========================================================================= */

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
    } else {
        double s = weights[0] * feat[0];
        for (int k = 1; k < 22; ++k) {
            s += weights[k] * feat[k];
        }
        *out_c0 = s;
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

typedef struct {
    uint8_t  active[MAX_TENSORS];
    int32_t  ssa_id[MAX_TENSORS];
    int32_t  mass[MAX_TENSORS];
    int32_t  comm[MAX_TENSORS];
    BitMask  legs[MAX_TENSORS];
    TMask    adj[MAX_TENSORS];
    double   lsize[MAX_TENSORS];
    int32_t  rank_t[MAX_TENSORS];
    double   x1[MAX_TENSORS];
    double   x2[MAX_TENSORS];
    double   periph[MAX_TENSORS];
    double   axis_pos[MAX_TENSORS];
    int16_t  rem_cnt[MAX_INDICES];
    int32_t  act_list[MAX_TENSORS];
    uint32_t node_ver[MAX_TENSORS];
    PairVec  adj_cache[MAX_TENSORS];
} RolloutState;

static void free_rollout_caches(RolloutState *rs, int n) {
    for (int u = 0; u < n; ++u) {
        free(rs->adj_cache[u].data);
        rs->adj_cache[u].data = NULL;
        rs->adj_cache[u].len = 0;
        rs->adj_cache[u].cap = 0;
    }
}

static inline void compute_pair_static_features(
    const EinpathGraphC *g,
    const PrecompGraph *pg,
    const RolloutState *rs,
    const BitMask *elim_on_1,
    const BitMask *elim_on_2,
    const BitMask *rem3_mask,
    int u,
    int v,
    int rule_id,
    const double *weights,
    double *out_log_out,
    double *out_imb,
    double *out_shn,
    double *out_c0,
    double *out_c1,
    double *out_c2
) {
    int nw = pg->nw;
    int ntw = pg->ntw;
    int all_one = pg->all_log2_one;
    const BitMask *legs = rs->legs;
    const TMask *adj = rs->adj;

    BitMask uni, sh, elim, out_m, hyp_surv;
    for (int w = 0; w < nw; ++w) {
        uint64_t lu = legs[u].w[w];
        uint64_t lv = legs[v].w[w];
        uint64_t u_w = lu | lv;
        uint64_t s_w = lu & lv;
        uint64_t d_w = lu ^ lv;
        uint64_t e_w = (s_w & elim_on_2->w[w]) | (d_w & elim_on_1->w[w]);
        uni.w[w] = u_w;
        sh.w[w] = s_w;
        elim.w[w] = e_w;
        out_m.w[w] = u_w & (~e_w);
        hyp_surv.w[w] = s_w & (~e_w);
    }

    double log_out = bm_sum_log2_fast(&out_m, nw, g->idx_log2, all_one);
    double log_flops = bm_sum_log2_fast(&uni, nw, g->idx_log2, all_one);
    double sa = rs->lsize[u];
    double sb = rs->lsize[v];
    double smax = sa > sb ? sa : sb;
    double smin = sa < sb ? sa : sb;
    double log_sum_ab = log2_add(sa, sb);

    int mu = rs->mass[u], mv = rs->mass[v];
    double imb = fabs((double)(mu - mv)) / (double)(mu + mv);

    int common_n = 0, union_n = 0;
    for (int tw = 0; tw < ntw; ++tw) {
        uint64_t au = adj[u].w[tw];
        uint64_t av = adj[v].w[tw];
        if (tw == (u >> 6)) { au &= ~(1ULL << (u & 63)); av &= ~(1ULL << (u & 63)); }
        if (tw == (v >> 6)) { au &= ~(1ULL << (v & 63)); av &= ~(1ULL << (v & 63)); }
        common_n += popcnt64(au & av);
        union_n += popcnt64(au | av);
    }
    double shn = (union_n > 0) ? ((double)common_n / (double)union_n) : 0.0;

    double log_elim = bm_sum_log2_fast(&elim, nw, g->idx_log2, all_one);
    double log_sh = bm_sum_log2_fast(&sh, nw, g->idx_log2, all_one);
    double log_hsurv = bm_sum_log2_fast(&hyp_surv, nw, g->idx_log2, all_one);
    double net_delta = log_out - smax;
    double size_rem_oe = log_out - log_sum_ab;
    int r_out = bm_popcount(&out_m, nw);
    int r_max = rs->rank_t[u] > rs->rank_t[v] ? rs->rank_t[u] : rs->rank_t[v];
    double r_delta = (double)(r_out - r_max);

    /* Exact hyperedge-aware 1-hop lookahead over neighbors z of {u, v} */
    double best_la_delta = 0.0;
    double best_la_flops = 0.0;
    int found_la = 0;
    BitMask e2_after, e1_after;
    for (int w = 0; w < nw; ++w) {
        e2_after.w[w] = (elim_on_2->w[w] & (~elim.w[w])) | (hyp_surv.w[w] & rem3_mask->w[w]);
        e1_after.w[w] = elim_on_1->w[w] & (~elim.w[w]);
    }
    for (int tw = 0; tw < ntw; ++tw) {
        uint64_t nb_m = adj[u].w[tw] | adj[v].w[tw];
        if (tw == (u >> 6)) nb_m &= ~(1ULL << (u & 63));
        if (tw == (v >> 6)) nb_m &= ~(1ULL << (v & 63));
        int base = tw << 6;
        while (nb_m) {
            int b = ctz64(nb_m);
            int z = base + b;
            nb_m &= (nb_m - 1ULL);
            if (!rs->active[z]) continue;
            double la_sz, la_fl;
            if (all_one) {
                int fl_i = 0, sz_i = 0;
                for (int w = 0; w < nw; ++w) {
                    uint64_t lw = out_m.w[w];
                    uint64_t lz = legs[z].w[w];
                    uint64_t u2 = lw | lz;
                    uint64_t e2 = ((lw & lz) & e2_after.w[w]) | ((lw ^ lz) & e1_after.w[w]);
                    fl_i += popcnt64(u2);
                    sz_i += popcnt64(u2 & (~e2));
                }
                la_fl = (double)fl_i;
                la_sz = (double)sz_i;
            } else {
                la_fl = 0.0;
                la_sz = 0.0;
                for (int w = 0; w < nw; ++w) {
                    uint64_t lw = out_m.w[w];
                    uint64_t lz = legs[z].w[w];
                    uint64_t u2 = lw | lz;
                    if (!u2) continue;
                    uint64_t e2 = ((lw & lz) & e2_after.w[w]) | ((lw ^ lz) & e1_after.w[w]);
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
            double la_mx = log_out > rs->lsize[z] ? log_out : rs->lsize[z];
            double ld = la_sz - la_mx;
            double lf = la_fl - log_flops;
            if (!found_la || ld < best_la_delta) best_la_delta = ld;
            if (!found_la || lf < best_la_flops) best_la_flops = lf;
            found_la = 1;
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

    precompute_rule_terms(rule_id, weights, feat, out_c0, out_c1, out_c2);
    *out_log_out = log_out;
    *out_imb = imb;
    *out_shn = shn;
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

    uint8_t *active = rs->active;
    int32_t *ssa_id = rs->ssa_id;
    int32_t *mass = rs->mass;
    int32_t *comm = rs->comm;
    BitMask *legs = rs->legs;
    TMask   *adj = rs->adj;
    double  *lsize = rs->lsize;
    int32_t *rank_t = rs->rank_t;
    double  *x1 = rs->x1;
    double  *x2 = rs->x2;
    double  *periph = rs->periph;
    double  *axis_pos = rs->axis_pos;
    int16_t *rem_cnt = rs->rem_cnt;
    int32_t *act_list = rs->act_list;
    uint32_t *node_ver = rs->node_ver;
    PairVec *adj_cache = rs->adj_cache;

    BitMask elim_on_1, elim_on_2, rem3_mask;
    bm_zero(&elim_on_1, nw);
    bm_zero(&elim_on_2, nw);
    bm_zero(&rem3_mask, nw);
    for (int e = 0; e < m; ++e) {
        rem_cnt[e] = pg->init_deg[e];
        if (!g->idx_is_output[e]) {
            if (rem_cnt[e] == 1) bm_set(&elim_on_1, e);
            else if (rem_cnt[e] == 2) bm_set(&elim_on_2, e);
            else if (rem_cnt[e] == 3) bm_set(&rem3_mask, e);
        }
    }

    double cur_peak = 0.0;
    double sign = flip_axis ? -1.0 : 1.0;
    for (int u = 0; u < n; ++u) {
        active[u] = 1;
        ssa_id[u] = u;
        mass[u] = 1;
        comm[u] = pg->comm[u];
        legs[u] = pg->init_legs[u];
        adj[u] = pg->init_adj[u];
        lsize[u] = pg->init_log2_size[u];
        rank_t[u] = bm_popcount(&legs[u], nw);
        x1[u] = sign * pg->x1[u];
        x2[u] = pg->x2[u];
        periph[u] = pg->periph[u];
        axis_pos[u] = sign * pg->axis_pos[u];
        if (lsize[u] > cur_peak) cur_peak = lsize[u];
        node_ver[u] = 1;
        adj_cache[u].len = 0;
    }

    if (use_incremental) {
        for (int u = 0; u < n; ++u) {
            for (int tw = (u >> 6); tw < ntw; ++tw) {
                uint64_t mask = adj[u].w[tw];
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

    CandPair *cands = *io_cands;
    size_t cands_cap = *io_cands_cap;
    if (!cands || cands_cap == 0) return EINPATH_ERR_LIMITS;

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
                                g, pg, rs, &elim_on_1, &elim_on_2, &rem3_mask,
                                u, v, rule_id, weights,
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
                                g, pg, rs, &elim_on_1, &elim_on_2, &rem3_mask,
                                u, v, rule_id, weights,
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
                                g, pg, rs, &elim_on_1, &elim_on_2, &rem3_mask,
                                u, v, rule_id, weights,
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
                        if (n_cands >= cands_cap) {
                            size_t new_cap = cands_cap * 2;
                            CandPair *nc = (CandPair *)realloc(cands, new_cap * sizeof(CandPair));
                            if (!nc) return EINPATH_ERR_OOM;
                            cands = nc;
                            cands_cap = new_cap;
                            *io_cands = cands;
                            *io_cands_cap = cands_cap;
                        }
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
                                g, pg, rs, &elim_on_1, &elim_on_2, &rem3_mask,
                                u, v, rule_id, weights,
                                &lout, &imb, &shn, &c0, &c1, &c2
                            );
                            double sc = eval_live_score(
                                rule_id, weights, c0, c1, c2, lout, cur_peak, prog_frac
                            );
                            (*io_pairs_recomputed)++;
                            (*io_pairs_scored)++;
                            if (n_cands >= cands_cap) {
                                size_t new_cap = cands_cap * 2;
                                CandPair *nc = (CandPair *)realloc(cands, new_cap * sizeof(CandPair));
                                if (!nc) return EINPATH_ERR_OOM;
                                cands = nc;
                                cands_cap = new_cap;
                                *io_cands = cands;
                                *io_cands_cap = cands_cap;
                            }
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
                for (int tw = 0; tw < ntw; ++tw) {
                    uint64_t mask = adj[u].w[tw];
                    int base = tw << 6;
                    while (mask) {
                        int b = ctz64(mask);
                        int v = base + b;
                        mask &= (mask - 1ULL);
                        if (v <= u || !active[v]) continue;
                        if (n_cands >= cands_cap) {
                            size_t new_cap = cands_cap * 2;
                            CandPair *nc = (CandPair *)realloc(cands, new_cap * sizeof(CandPair));
                            if (!nc) return EINPATH_ERR_OOM;
                            cands = nc;
                            cands_cap = new_cap;
                            *io_cands = cands;
                            *io_cands_cap = cands_cap;
                        }
                        cands[n_cands].u = u;
                        cands[n_cands].v = v;
                        n_cands++;
                    }
                }
            }
            if (n_cands == 0) {
                for (int ia = 0; ia < n_act; ++ia) {
                    int u = act_list[ia];
                    for (int ib = ia + 1; ib < n_act; ++ib) {
                        int v = act_list[ib];
                        if (n_cands >= cands_cap) {
                            size_t new_cap = cands_cap * 2;
                            CandPair *nc = (CandPair *)realloc(cands, new_cap * sizeof(CandPair));
                            if (!nc) return EINPATH_ERR_OOM;
                            cands = nc;
                            cands_cap = new_cap;
                            *io_cands = cands;
                            *io_cands_cap = cands_cap;
                        }
                        cands[n_cands].u = u;
                        cands[n_cands].v = v;
                        n_cands++;
                    }
                }
            }
            double min_sc = 1e30, max_sc = -1e30;
            for (size_t ci = 0; ci < n_cands; ++ci) {
                int u = cands[ci].u;
                int v = cands[ci].v;
                double lout, imb, shn, c0, c1, c2;
                compute_pair_static_features(
                    g, pg, rs, &elim_on_1, &elim_on_2, &rem3_mask,
                    u, v, rule_id, weights,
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
        BitMask uni;
        BitMask out_m = {{0}};
        for (int w = 0; w < nw; ++w) uni.w[w] = legs[u].w[w] | legs[v].w[w];
        for (int w = 0; w < nw; ++w) {
            uint64_t x = uni.w[w];
            int base = w << 6;
            while (x) {
                int b = ctz64(x);
                int e = base + b;
                int in_u = (int)((legs[u].w[w] >> b) & 1ULL);
                int in_v = (int)((legs[v].w[w] >> b) & 1ULL);
                int cnt_uv = in_u + in_v;
                int keep = g->idx_is_output[e] || (rem_cnt[e] > cnt_uv);
                rem_cnt[e] = (int16_t)(rem_cnt[e] - cnt_uv + (keep ? 1 : 0));
                if (keep) bm_set(&out_m, e);
                if (!g->idx_is_output[e]) {
                    bm_clear(&elim_on_1, e);
                    bm_clear(&elim_on_2, e);
                    bm_clear(&rem3_mask, e);
                    if (rem_cnt[e] == 1) bm_set(&elim_on_1, e);
                    else if (rem_cnt[e] == 2) bm_set(&elim_on_2, e);
                    else if (rem_cnt[e] == 3) bm_set(&rem3_mask, e);
                }
                x &= (x - 1ULL);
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
        legs[u] = out_m;
        lsize[u] = bm_sum_log2_fast(&out_m, nw, g->idx_log2, all_one);
        rank_t[u] = bm_popcount(&out_m, nw);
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

        TMask old_adj_u = adj[u];
        TMask old_adj_v = adj[v];
        TMask cand_nb;
        for (int tw = 0; tw < ntw; ++tw) {
            cand_nb.w[tw] = old_adj_u.w[tw] | old_adj_v.w[tw];
        }
        tm_clear(&cand_nb, u);
        tm_clear(&cand_nb, v);
        tm_zero(&adj[u], ntw);
        tm_zero(&adj[v], ntw);

        uint32_t next_ver = (uint32_t)(step + 2);
        if (use_incremental) {
            adj_cache[u].len = 0;
            adj_cache[v].len = 0;
        }

        for (int tw = 0; tw < ntw; ++tw) {
            uint64_t mm = cand_nb.w[tw];
            int base = tw << 6;
            while (mm) {
                int b = ctz64(mm);
                int z = base + b;
                mm &= (mm - 1ULL);
                if (!active[z]) continue;
                int was_u = tm_test(&old_adj_u, z);
                int was_v = tm_test(&old_adj_v, z);
                tm_clear(&adj[z], u);
                tm_clear(&adj[z], v);
                if (use_incremental && was_v && z < v) {
                    pv_remove_v(&adj_cache[z], v);
                }
                int now_u = bm_any_and(&legs[u], &legs[z], nw);
                if (now_u) {
                    tm_set(&adj[u], z);
                    tm_set(&adj[z], u);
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
    int32_t ssa_u[MAX_TENSORS];
    int32_t ssa_v[MAX_TENSORS];
    ContractionTreeC tr;
} RestartCand;

static inline int cand_better(double l10_a, double pk_a, double l10_b, double pk_b) {
    return (l10_a < l10_b - 1e-9) || (fabs(l10_a - l10_b) <= 1e-9 && pk_a < pk_b - 1e-9);
}

/* =========================================================================
 * Public C99 Entrypoint
 * ========================================================================= */

EINPATH_EXPORT int32_t einpath_eval(
    const EinpathGraphC *g,
    int32_t mode,
    int32_t rule_id,
    const double *weights,      /* nullable unless rule_id == RULE_LINEAR (length 24) */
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
    memset(out, 0, sizeof(*out));
    double t0 = now_ms();

    if (!g || g->n_tensors < 2 || g->n_tensors > MAX_TENSORS || g->n_indices > MAX_INDICES) {
        out->err_code = EINPATH_ERR_LIMITS;
        return EINPATH_ERR_LIMITS;
    }
    if (rule_id < RULE_COMPACT || rule_id > RULE_LINEAR) {
        out->err_code = EINPATH_ERR_BAD_RULE;
        return EINPATH_ERR_BAD_RULE;
    }
    if (rule_id == RULE_LINEAR && !weights) {
        out->err_code = EINPATH_ERR_BAD_RULE;
        return EINPATH_ERR_BAD_RULE;
    }

    PrecompGraph *pg = (PrecompGraph *)malloc(sizeof(PrecompGraph));
    RolloutState *rs = (RolloutState *)calloc(1, sizeof(RolloutState));
    RestartCand *pool = (RestartCand *)malloc((size_t)(TOP_K_RESTARTS + 2) * sizeof(RestartCand));
    if (!pg || !rs || !pool) {
        free(pg); free(rs); free(pool);
        out->err_code = EINPATH_ERR_OOM;
        return EINPATH_ERR_OOM;
    }

    int st_rc = compute_static_features(g, pg);
    if (st_rc != EINPATH_OK) {
        free(pg); free(rs); free(pool);
        out->err_code = st_rc;
        return st_rc;
    }

    int n = g->n_tensors;
    size_t cands_cap = (size_t)n * 32;
    if (cands_cap < 256) cands_cap = 256;
    CandPair *cands_buf = (CandPair *)malloc(cands_cap * sizeof(CandPair));
    if (!cands_buf) {
        free(pg); free(rs); free(pool);
        out->err_code = EINPATH_ERR_OOM;
        return EINPATH_ERR_OOM;
    }

    int use_inc = (flags & FLAG_NO_INCREMENTAL) ? 0 : 1;
    int max_r = (mode == MODE_SINGLE) ? 1 : max_restarts;
    if (max_r < 1) max_r = 1;
    if (mode == MODE_MULTISTART && max_time_ms > 0.0 && max_r < 100000) max_r = 100000;

    static const double temp_ladder[8] = {0.0, 0.0, 0.08, 0.16, 0.28, 0.45, 0.70, 1.05};
    uint64_t rng_state = seed ^ 0x9e3779b97f4a7c15ULL;
    int64_t pairs_scored = 0, pairs_recomputed = 0;

    /* pool[0 .. n_top-1]: top-K diverse restarts; pool[TOP_K_RESTARTS]: saved r=0; pool[TOP_K_RESTARTS+1]: scratch */
    RestartCand *r0_slot = &pool[TOP_K_RESTARTS];
    RestartCand *cur = &pool[TOP_K_RESTARTS + 1];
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

        double imb = 0.0, shn = 0.0, epf = 0.0;
        int rrc = run_single_rollout(
            g, pg, rs, &cands_buf, &cands_cap,
            rule_id, weights, use_inc, temp, flip_axis, &rng_state,
            cur->ssa_u, cur->ssa_v, &imb, &shn, &epf,
            &pairs_scored, &pairs_recomputed
        );
        if (rrc != EINPATH_OK) {
            out->err_code = rrc;
            free_rollout_caches(rs, n);
            free(cands_buf); free(pg); free(rs); free(pool);
            return rrc;
        }
        int brc = tree_build_from_ssa(g, pg, cur->ssa_u, cur->ssa_v, &cur->tr);
        if (brc != EINPATH_OK) {
            out->err_code = brc;
            free_rollout_caches(rs, n);
            free(cands_buf); free(pg); free(rs); free(pool);
            return brc;
        }
        double l10 = 0.0, pk = 0.0;
        tree_recompute_metrics(&cur->tr, &l10, &pk);
        cur->is_r0 = (r == 0) ? 1 : 0;
        cur->raw_l10 = l10;
        cur->raw_pk = pk;
        cur->imb = imb;
        cur->shn = shn;
        cur->epf = epf;
        out->restarts_run++;

        if (r == 0) {
            *r0_slot = *cur;
            have_r0 = 1;
        }

        /* Skip exact structural/metric duplicates in the top-K diverse pool */
        int dup = 0;
        for (int j = 0; j < n_top; ++j) {
            if (fabs(pool[j].raw_l10 - l10) <= 1e-9 &&
                fabs(pool[j].raw_pk - pk) <= 1e-9 &&
                fabs(pool[j].imb - imb) <= 1e-6 &&
                fabs(pool[j].shn - shn) <= 1e-6) {
                dup = 1;
                break;
            }
        }
        if (dup) continue;

        if (n_top < TOP_K_RESTARTS) {
            pool[n_top++] = *cur;
        } else {
            int worst = 0;
            for (int j = 1; j < n_top; ++j) {
                if (cand_better(pool[worst].raw_l10, pool[worst].raw_pk, pool[j].raw_l10, pool[j].raw_pk)) {
                    worst = j;
                }
            }
            if (cand_better(l10, pk, pool[worst].raw_l10, pool[worst].raw_pk)) {
                pool[worst] = *cur;
            }
        }
    }

    free_rollout_caches(rs, n);
    free(cands_buf);
    free(rs);

    /* Sort top-K ascending by raw (l10, pk) */
    for (int i = 1; i < n_top; ++i) {
        RestartCand key = pool[i];
        int j = i - 1;
        while (j >= 0 && cand_better(key.raw_l10, key.raw_pk, pool[j].raw_l10, pool[j].raw_pk)) {
            pool[j + 1] = pool[j];
            j--;
        }
        pool[j + 1] = key;
    }

    /* Guarantee deterministic r=0 is also evaluated post-DP so multi-start never regresses vs 1shot */
    int n_eval = n_top;
    if (have_r0) {
        int r0_present = 0;
        for (int i = 0; i < n_top; ++i) {
            if (pool[i].is_r0) { r0_present = 1; break; }
        }
        if (!r0_present) {
            /* r0_slot is already at pool[TOP_K_RESTARTS]; move it to pool[n_top] if n_top < TOP_K_RESTARTS */
            if (n_top < TOP_K_RESTARTS) {
                pool[n_top] = *r0_slot;
            }
            n_eval = n_top + 1;
        }
    }

    int best_idx = 0;
    double best_final_l10 = 1e30;
    double best_final_pk = 1e30;
    int best_swaps = 0;
    int sweeps = reconf_sweeps > 0 ? reconf_sweeps : (reconf_k <= 5 ? 2 : 3);

    for (int ci = 0; ci < n_eval; ++ci) {
        RestartCand *cand = &pool[ci];
        int swaps = 0;
        if (reconf_k >= 3) {
            int within_budget = (ci == 0) || (max_time_ms <= 0.0) || ((now_ms() - t0) < max_time_ms);
            if (within_budget) {
                swaps = tree_reconfigure_dp(g, pg, &cand->tr, reconf_k, sweeps);
            } else if (cand->is_r0) {
                /* Fast k=5 floor on r=0 guarantees multistart <= 1shot even under tight budgets */
                int fk = reconf_k < 5 ? reconf_k : 5;
                swaps = tree_reconfigure_dp(g, pg, &cand->tr, fk, 2);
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

    RestartCand *winner = &pool[best_idx];
    if (best_swaps > 0) {
        EmitCtx ec;
        ec.n_leaves = n;
        ec.emit_idx = 0;
        ec.ssa_u = winner->ssa_u;
        ec.ssa_v = winner->ssa_v;
        ec.tr = &winner->tr;
        emit_ssa_dfs(&ec, winner->tr.root);
        int vrc = tree_build_from_ssa(g, pg, winner->ssa_u, winner->ssa_v, &winner->tr);
        if (vrc != EINPATH_OK) {
            out->err_code = vrc;
            free(pg); free(pool);
            return vrc;
        }
        tree_recompute_metrics(&winner->tr, &best_final_l10, &best_final_pk);
    }

    if (out_ssa_u && out_ssa_v) {
        for (int s = 0; s < n - 1; ++s) {
            out_ssa_u[s] = winner->ssa_u[s];
            out_ssa_v[s] = winner->ssa_v[s];
        }
    }

    out->err_code = EINPATH_OK;
    out->reconf_swaps = best_swaps;
    out->valid_tree = 1;
    out->log10_flops = best_final_l10;
    out->log2_peak = best_final_pk;
    out->log10_flops_raw = winner->raw_l10;
    out->log2_peak_raw = winner->raw_pk;
    out->mean_imbalance = winner->imb;
    out->mean_shared_nbr = winner->shn;
    out->early_peak_frac = winner->epf;
    out->wall_ms = now_ms() - t0;
    out->pairs_scored = pairs_scored;
    out->pairs_recomputed = pairs_recomputed;

    free(pg);
    free(pool);
    return EINPATH_OK;
}
