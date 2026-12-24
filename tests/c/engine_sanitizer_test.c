/*
 * engine_sanitizer_test.c: memory-safety tests for the einpath C99 engine.
 *
 * Copyright 2026 Blake Jacobs
 * Licensed under the Apache License, Version 2.0.
 *
 * The engine source is compiled into this file with every malloc, calloc, realloc and free routed
 * through counting hooks, so a test can make any one allocation (or every allocation from some
 * point on) fail and can check that no block is left allocated afterwards. Build and run it with
 * AddressSanitizer and UndefinedBehaviorSanitizer, for example
 *
 *   gcc -std=c99 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
 *       -fno-sanitize-recover=all -Wall -Wextra -Werror tests/c/engine_sanitizer_test.c -lm
 *   ./a.out faults dense limits boundary
 *
 * Test groups:
 *   faults    fail each allocation in turn on small graphs, for every rule and search mode:
 *             expect the out-of-memory code, no leaked block and no sanitizer report
 *   dense     dense hyperedges (2,000 and 16,384 tensors), a hub tensor and disconnected
 *             tensors: expect the work-guard code within a second and little memory
 *   limits    16,383 / 16,384 / 16,385 tensors and 32,767 / 32,768 / 32,769 indices: expect
 *             success up to the limits and the limits code above them (validation and work
 *             guard only, using the engine's guard-only flag)
 *   boundary  full engine runs on real graphs at the limits: a 16,384-tensor tree with loops and
 *             a 128 x 128 torus (16,384 tensors and exactly 32,768 indices)
 * Every test prints one line; the program exits with status 1 if any test failed.
 *
 * Compiled with -DEINPATH_FAULT_LIB_ONLY -shared -fPIC it instead builds the engine as a shared
 * library with two extra exports (einpath_test_fail_at, einpath_test_alloc_calls) that the
 * Python test suite uses to check the Optimizer's fallback when an allocation fails.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

/* ---------------------------------------------------------------------------------------------
 * Allocation hooks
 * ------------------------------------------------------------------------------------------- */

static long ept_calls = 0;     /* allocation calls since the last reset */
static long ept_fail_at = -1;  /* 1-based call number that fails (-1: none) */
static int ept_fail_rest = 0;  /* also fail every later call */
static long ept_live = 0;      /* blocks currently held through the hooks */

static int ept_should_fail(void) {
    ept_calls++;
    if (ept_fail_at < 0) return 0;
    if (ept_calls == ept_fail_at) return 1;
    return ept_fail_rest && ept_calls > ept_fail_at;
}

static void *ept_malloc(size_t n) {
    if (ept_should_fail()) return NULL;
    void *p = malloc(n);
    if (p) ept_live++;
    return p;
}

static void *ept_calloc(size_t c, size_t n) {
    if (ept_should_fail()) return NULL;
    void *p = calloc(c, n);
    if (p) ept_live++;
    return p;
}

static void *ept_realloc(void *q, size_t n) {
    if (ept_should_fail()) return NULL;
    void *p = realloc(q, n);
    if (p && !q) ept_live++;
    return p;
}

static void ept_free(void *p) {
    if (p) ept_live--;
    free(p);
}

#define malloc(n) ept_malloc(n)
#define calloc(c, n) ept_calloc(c, n)
#define realloc(p, n) ept_realloc(p, n)
#define free(p) ept_free(p)
#include "../../src/einpath/_c_src/einpath_engine.c"
#undef malloc
#undef calloc
#undef realloc
#undef free

/* Control exports for the Python fault-injection test (single failure at call k; -1 disables). */
EINPATH_EXPORT void einpath_test_fail_at(int64_t k) {
    ept_calls = 0;
    ept_fail_at = (long)k;
    ept_fail_rest = 0;
}

EINPATH_EXPORT int64_t einpath_test_alloc_calls(void) {
    return (int64_t)ept_calls;
}

#ifndef EINPATH_FAULT_LIB_ONLY

/* ---------------------------------------------------------------------------------------------
 * Test graphs (built with the real allocator, outside the hooks)
 * ------------------------------------------------------------------------------------------- */

typedef struct {
    int32_t t, e;
} Inc;

typedef struct {
    int n, m;
    Inc *inc;
    size_t len, cap;
    int32_t *dim;
    uint8_t *out;
    int mcap;
    /* finished CSR */
    int32_t *ptr, *idx;
    double *lg;
    EinpathGraphC g;
} TGraph;

static void die(const char *msg) {
    fprintf(stderr, "fatal: %s\n", msg);
    exit(2);
}

static void tg_init(TGraph *b, int n) {
    memset(b, 0, sizeof(*b));
    b->n = n;
    b->cap = 1024;
    b->inc = (Inc *)malloc(b->cap * sizeof(Inc));
    b->mcap = 1024;
    b->dim = (int32_t *)malloc(b->mcap * sizeof(int32_t));
    b->out = (uint8_t *)malloc(b->mcap);
    if (!b->inc || !b->dim || !b->out) die("out of memory building a test graph");
}

static int tg_index(TGraph *b, int dim, int is_out) {
    if (b->m == b->mcap) {
        b->mcap *= 2;
        b->dim = (int32_t *)realloc(b->dim, b->mcap * sizeof(int32_t));
        b->out = (uint8_t *)realloc(b->out, b->mcap);
        if (!b->dim || !b->out) die("out of memory building a test graph");
    }
    b->dim[b->m] = dim;
    b->out[b->m] = (uint8_t)is_out;
    return b->m++;
}

static void tg_leg(TGraph *b, int t, int e) {
    if (b->len == b->cap) {
        b->cap *= 2;
        b->inc = (Inc *)realloc(b->inc, b->cap * sizeof(Inc));
        if (!b->inc) die("out of memory building a test graph");
    }
    b->inc[b->len].t = t;
    b->inc[b->len].e = e;
    b->len++;
}

static const EinpathGraphC *tg_finish(TGraph *b) {
    int n = b->n;
    b->ptr = (int32_t *)calloc((size_t)n + 1, sizeof(int32_t));
    b->idx = (int32_t *)malloc((b->len ? b->len : 1) * sizeof(int32_t));
    b->lg = (double *)malloc((b->m ? b->m : 1) * sizeof(double));
    if (!b->ptr || !b->idx || !b->lg) die("out of memory building a test graph");
    for (size_t k = 0; k < b->len; ++k) b->ptr[b->inc[k].t + 1]++;
    for (int u = 0; u < n; ++u) b->ptr[u + 1] += b->ptr[u];
    int32_t *cur = (int32_t *)malloc(((size_t)n + 1) * sizeof(int32_t));
    if (!cur) die("out of memory building a test graph");
    memcpy(cur, b->ptr, ((size_t)n + 1) * sizeof(int32_t));
    for (size_t k = 0; k < b->len; ++k) b->idx[cur[b->inc[k].t]++] = b->inc[k].e;
    free(cur);
    for (int e = 0; e < b->m; ++e) b->lg[e] = log2((double)b->dim[e]);
    b->g.n_tensors = n;
    b->g.n_indices = b->m;
    b->g.tensor_ptr = b->ptr;
    b->g.tensor_idx = b->idx;
    b->g.idx_dim = b->dim;
    b->g.idx_log2 = b->lg;
    b->g.idx_is_output = b->out;
    return &b->g;
}

static void tg_free(TGraph *b) {
    free(b->inc);
    free(b->dim);
    free(b->out);
    free(b->ptr);
    free(b->idx);
    free(b->lg);
    memset(b, 0, sizeof(*b));
}

static uint64_t tg_rng_next(uint64_t *s) {
    uint64_t z = (*s += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static int tg_rng_below(uint64_t *s, int k) {
    return (int)(tg_rng_next(s) % (uint64_t)k);
}

/* Random tree with extra loop bonds, mixed bond dimensions and a few open legs. */
static void build_tree_loops(TGraph *b, int n, int loops, uint64_t seed) {
    static const int dims[3] = {2, 3, 4};
    tg_init(b, n);
    for (int u = 1; u < n; ++u) {
        int e = tg_index(b, dims[tg_rng_below(&seed, 3)], 0);
        tg_leg(b, u, e);
        tg_leg(b, tg_rng_below(&seed, u), e);
    }
    for (int k = 0; k < loops; ++k) {
        int a = tg_rng_below(&seed, n), c = tg_rng_below(&seed, n);
        if (a == c) continue;
        int e = tg_index(b, dims[tg_rng_below(&seed, 3)], 0);
        tg_leg(b, a, e);
        tg_leg(b, c, e);
    }
    for (int k = 0; k < n / 50 + 1; ++k) tg_leg(b, tg_rng_below(&seed, n), tg_index(b, 2, 1));
}

/* L x L periodic lattice: L*L tensors and 2*L*L bonds; drop_last removes one bond and
 * extra_open adds one open leg, giving 2*L*L - 1 or 2*L*L + 1 indices. */
static void build_torus(TGraph *b, int L, int drop_last, int extra_open) {
    tg_init(b, L * L);
    for (int r = 0; r < L; ++r) {
        for (int c = 0; c < L; ++c) {
            int u = r * L + c;
            int right = r * L + (c + 1) % L;
            int down = ((r + 1) % L) * L + c;
            int e = tg_index(b, 2, 0);
            tg_leg(b, u, e);
            tg_leg(b, right, e);
            if (drop_last && r == L - 1 && c == L - 1) continue;
            e = tg_index(b, 2, 0);
            tg_leg(b, u, e);
            tg_leg(b, down, e);
        }
    }
    if (extra_open) tg_leg(b, 0, tg_index(b, 2, 1));
}

/* Small open lattice with mixed dimensions and an open corner. */
static void build_lattice(TGraph *b, int rows, int cols) {
    static const int dims[4] = {2, 3, 2, 5};
    tg_init(b, rows * cols);
    int k = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int u = r * cols + c;
            if (c + 1 < cols) {
                int e = tg_index(b, dims[k++ % 4], 0);
                tg_leg(b, u, e);
                tg_leg(b, u + 1, e);
            }
            if (r + 1 < rows) {
                int e = tg_index(b, dims[k++ % 4], 0);
                tg_leg(b, u, e);
                tg_leg(b, u + cols, e);
            }
        }
    }
    tg_leg(b, 0, tg_index(b, 3, 1));
}

/* Random hypergraph: indices shared by 1 to 6 tensors, mixed dimensions. */
static void build_random_hyper(TGraph *b, int n, int edges, uint64_t seed) {
    static const int dims[3] = {2, 3, 4};
    tg_init(b, n);
    for (int k = 0; k < edges; ++k) {
        int deg = 1 + tg_rng_below(&seed, 6);
        int e = tg_index(b, dims[tg_rng_below(&seed, 3)], tg_rng_below(&seed, 20) == 0);
        int last = -1;
        for (int j = 0; j < deg; ++j) {
            int u = tg_rng_below(&seed, n);
            if (u == last) continue;
            tg_leg(b, u, e);
            last = u;
        }
    }
    for (int u = 0; u < n; ++u) tg_leg(b, u, tg_index(b, 2, 0));
}

/* Adversarial shapes for the work guard (the same as the Python test suite's). */
static void build_dense(TGraph *b, const char *family, int k) {
    if (strcmp(family, "hyper") == 0) { /* k tensors share one index, each has an open leg */
        tg_init(b, k);
        int h = tg_index(b, 2, 0);
        for (int u = 0; u < k; ++u) {
            tg_leg(b, u, h);
            tg_leg(b, u, tg_index(b, 2, 1));
        }
    } else if (strcmp(family, "hyperchain") == 0) { /* one dense hyperedge plus a chain */
        tg_init(b, k);
        int h = tg_index(b, 2, 0);
        int prev = tg_index(b, 2, 0);
        for (int u = 0; u < k; ++u) {
            int next = tg_index(b, 2, 0);
            tg_leg(b, u, h);
            tg_leg(b, u, prev);
            tg_leg(b, u, next);
            prev = next;
        }
    } else if (strcmp(family, "star") == 0) { /* one hub tensor bonded to k leaves */
        tg_init(b, k + 1);
        for (int i = 0; i < k; ++i) {
            int e = tg_index(b, 2, 0);
            tg_leg(b, 0, e);
            tg_leg(b, 1 + i, e);
            tg_leg(b, 1 + i, tg_index(b, 2, 1));
        }
    } else { /* "disc": k tensors that share nothing */
        tg_init(b, k);
        for (int u = 0; u < k; ++u) tg_leg(b, u, tg_index(b, 2, 1));
    }
}

/* ---------------------------------------------------------------------------------------------
 * Running the engine
 * ------------------------------------------------------------------------------------------- */

static int g_failures = 0;
static double w24[24];
static double w30[30];

static double wall_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double peak_rss_mb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1024.0;
}

static void report(int ok, const char *fmt, const char *name, const char *detail) {
    if (!ok) g_failures++;
    printf(fmt, ok ? "ok  " : "FAIL", name, detail);
    fflush(stdout);
}

typedef struct {
    const char *name;
    int mode, restarts, reconf_k, sweeps;
} ModeCfg;

static const ModeCfg MODES[3] = {
    {"single_raw", MODE_SINGLE, 1, 0, 0},
    {"single_k5", MODE_SINGLE, 1, 5, 2},
    {"multistart_k5", MODE_MULTISTART, 6, 5, 2},
};

static const double *rule_weights(int rule) {
    if (rule == RULE_LINEAR) return w24;
    if (rule == RULE_LINEAR_X) return w30;
    return NULL;
}

/* Every tensor and intermediate is consumed exactly once and ids are in range. */
static int valid_ssa(int n, const int32_t *u, const int32_t *v) {
    unsigned char *used = (unsigned char *)calloc((size_t)2 * (size_t)n, 1);
    if (!used) die("out of memory checking a path");
    int ok = 1;
    for (int s = 0; s < n - 1 && ok; ++s) {
        int a = u[s], b = v[s], lim = n + s;
        if (a < 0 || b < 0 || a >= lim || b >= lim || a == b || used[a] || used[b]) ok = 0;
        else used[a] = used[b] = 1;
    }
    free(used);
    return ok;
}

static int run_engine(const EinpathGraphC *g, const ModeCfg *mc, int rule, int flags, EinpathOutC *o,
                      int *path_ok) {
    int n = g->n_tensors;
    int32_t *u = (int32_t *)malloc(((size_t)(n > 1 ? n : 2)) * sizeof(int32_t));
    int32_t *v = (int32_t *)malloc(((size_t)(n > 1 ? n : 2)) * sizeof(int32_t));
    if (!u || !v) die("out of memory for a path buffer");
    int rc = einpath_eval(g, mc->mode, rule, rule_weights(rule), mc->restarts, mc->reconf_k,
                          mc->sweeps, 0.0, UINT64_C(12345), flags, u, v, o);
    if (path_ok) *path_ok = (rc == EINPATH_OK && !(flags & FLAG_GUARD_ONLY)) ? valid_ssa(n, u, v) : 1;
    free(u);
    free(v);
    return rc;
}

/* ---------------------------------------------------------------------------------------------
 * Test groups
 * ------------------------------------------------------------------------------------------- */

static void test_faults(void) {
    static const int rules[4] = {RULE_COMPACT, RULE_PRIMARY, RULE_LINEAR, RULE_LINEAR_X};
    static const char *rule_names[4] = {"compact", "primary", "linear", "linear30"};
    for (int gi = 0; gi < 3; ++gi) {
        TGraph b;
        const char *gname;
        if (gi == 0) { build_lattice(&b, 5, 6); gname = "lattice_5x6"; }
        else if (gi == 1) { build_random_hyper(&b, 40, 70, 7); gname = "hyper_40"; }
        else { build_tree_loops(&b, 70, 30, 11); gname = "tree_loops_70"; }
        const EinpathGraphC *g = tg_finish(&b);
        for (int ri = 0; ri < 4; ++ri) {
            for (int mi = 0; mi < 3; ++mi) {
                char name[128], detail[256];
                snprintf(name, sizeof(name), "faults %s %s %s", gname, rule_names[ri], MODES[mi].name);
                EinpathOutC o;
                int path_ok = 0;
                ept_fail_at = -1;
                ept_calls = 0;
                ept_live = 0;
                int rc0 = run_engine(g, &MODES[mi], rules[ri], 0, &o, &path_ok);
                long n_alloc = ept_calls;
                int ok = (rc0 == EINPATH_OK && path_ok && ept_live == 0);
                long oom = 0, bad = 0, leaks = 0;
                for (long k = 1; ok && k <= n_alloc; ++k) {
                    for (int rest = 0; rest <= 1; ++rest) {
                        ept_calls = 0;
                        ept_fail_at = k;
                        ept_fail_rest = rest;
                        int rc = run_engine(g, &MODES[mi], rules[ri], 0, &o, &path_ok);
                        if (rc == EINPATH_ERR_OOM && o.err_code == rc) oom++;
                        else bad++;
                        if (ept_live != 0) { leaks++; ept_live = 0; }
                    }
                }
                ept_fail_at = -1;
                ept_fail_rest = 0;
                ok = ok && bad == 0 && leaks == 0;
                snprintf(detail, sizeof(detail),
                         "allocations=%ld injected=%ld out_of_memory=%ld other=%ld leaks=%ld",
                         n_alloc, 2 * n_alloc, oom, bad, leaks);
                report(ok, "%s %-48s %s\n", name, detail);
            }
        }
        tg_free(&b);
    }
}

static void test_dense(void) {
    static const struct {
        const char *family;
        int k;
    } cases[] = {
        {"hyper", 2000}, {"hyper", 16384}, {"hyperchain", 2000}, {"hyperchain", 16384},
        {"star", 2000},  {"star", 16383},  {"disc", 2000},       {"disc", 16384},
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        for (int pass = 0; pass < 2; ++pass) {
            TGraph b;
            build_dense(&b, cases[ci].family, cases[ci].k);
            const EinpathGraphC *g = tg_finish(&b);
            EinpathOutC o;
            int rule = pass == 0 ? RULE_COMPACT : RULE_LINEAR_X;
            const ModeCfg *mc = pass == 0 ? &MODES[0] : &MODES[2];
            ept_live = 0;
            double t0 = wall_s();
            int rc = run_engine(g, mc, rule, 0, &o, NULL);
            double dt = wall_s() - t0;
            char name[96], detail[160];
            snprintf(name, sizeof(name), "dense %s k=%d %s %s", cases[ci].family, cases[ci].k,
                     pass == 0 ? "compact" : "linear30", mc->name);
            snprintf(detail, sizeof(detail), "rc=%d (want 6) wall=%.3fs peak_rss=%.0fMB leaks=%ld", rc, dt,
                     peak_rss_mb(), ept_live);
            report(rc == EINPATH_ERR_WORK_LIMIT && dt < 2.0 && ept_live == 0, "%s %-44s %s\n", name, detail);
            tg_free(&b);
        }
    }
}

static void check_limit_case(const char *name, TGraph *b, int want, int flags, const ModeCfg *mc) {
    const EinpathGraphC *g = tg_finish(b);
    EinpathOutC o;
    int path_ok = 0;
    ept_live = 0;
    double t0 = wall_s();
    int rc = run_engine(g, mc, RULE_COMPACT, flags, &o, &path_ok);
    double dt = wall_s() - t0;
    char detail[200];
    snprintf(detail, sizeof(detail), "tensors=%d indices=%d rc=%d (want %d) wall=%.2fs log10_flops=%.3f leaks=%ld",
             g->n_tensors, g->n_indices, rc, want, dt, o.log10_flops, ept_live);
    report(rc == want && path_ok && o.err_code == rc && ept_live == 0, "%s %-40s %s\n", name, detail);
    tg_free(b);
}

static void test_limits(void) {
    TGraph b;
    build_tree_loops(&b, 16383, 2000, 3);
    check_limit_case("limits tree 16383 tensors", &b, EINPATH_OK, FLAG_GUARD_ONLY, &MODES[0]);
    build_tree_loops(&b, 16384, 3000, 3);
    check_limit_case("limits tree 16384 tensors", &b, EINPATH_OK, FLAG_GUARD_ONLY, &MODES[0]);
    build_tree_loops(&b, 16385, 3000, 3);
    check_limit_case("limits tree 16385 tensors", &b, EINPATH_ERR_LIMITS, FLAG_GUARD_ONLY, &MODES[0]);
    build_torus(&b, 128, 1, 0);
    check_limit_case("limits torus 32767 indices", &b, EINPATH_OK, FLAG_GUARD_ONLY, &MODES[0]);
    build_torus(&b, 128, 0, 0);
    check_limit_case("limits torus 32768 indices", &b, EINPATH_OK, FLAG_GUARD_ONLY, &MODES[0]);
    build_torus(&b, 128, 0, 1);
    check_limit_case("limits torus 32769 indices", &b, EINPATH_ERR_LIMITS, FLAG_GUARD_ONLY, &MODES[0]);
}

static void test_boundary(void) {
    TGraph b;
    build_tree_loops(&b, 16384, 3000, 3);
    check_limit_case("boundary tree 16384 tensors", &b, EINPATH_OK, 0, &MODES[0]);
    build_tree_loops(&b, 16384, 3000, 3);
    check_limit_case("boundary tree 16384 tensors", &b, EINPATH_OK, 0, &MODES[1]);
    build_tree_loops(&b, 16385, 3000, 3);
    check_limit_case("boundary tree 16385 tensors", &b, EINPATH_ERR_LIMITS, 0, &MODES[0]);
    build_torus(&b, 128, 0, 0);
    check_limit_case("boundary torus 16384x32768", &b, EINPATH_OK, 0, &MODES[0]);
    build_torus(&b, 128, 0, 1);
    check_limit_case("boundary torus 32769 indices", &b, EINPATH_ERR_LIMITS, 0, &MODES[0]);
    printf("peak_rss=%.0fMB\n", peak_rss_mb());
}

int main(int argc, char **argv) {
    for (int k = 0; k < 24; ++k) w24[k] = 0.1 * (double)((k % 7) - 3);
    for (int k = 0; k < 30; ++k) w30[k] = 0.1 * (double)((k % 5) - 2);
    if (argc < 2) {
        fprintf(stderr, "usage: %s faults|dense|limits|boundary ...\n", argv[0]);
        return 2;
    }
    for (int a = 1; a < argc; ++a) {
        if (strcmp(argv[a], "faults") == 0) test_faults();
        else if (strcmp(argv[a], "dense") == 0) test_dense();
        else if (strcmp(argv[a], "limits") == 0) test_limits();
        else if (strcmp(argv[a], "boundary") == 0) test_boundary();
        else { fprintf(stderr, "unknown test group %s\n", argv[a]); return 2; }
    }
    printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "ALL OK", g_failures);
    return g_failures ? 1 : 0;
}

#endif /* EINPATH_FAULT_LIB_ONLY */
