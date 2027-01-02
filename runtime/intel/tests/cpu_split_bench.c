// GUI-165: time the processor kernels of cpu_split.h on weights that do
// not fit in the cache. Each of 1, 2, 4 and 6 pinned threads takes an equal
// share of the rows. Prints one JSON line per case with every sample.
// usage: cpu_split_bench <cpu> ... (six processors, one per core)
#define _GNU_SOURCE
#include "../cpu_split.h"
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { MIB = 1 << 20, BYTES = 256*MIB, SAMPLES = 7 };
// Kinds: dense3, dense3_signed and the ternary gate/up row.
typedef struct { unsigned kind, width, rows, matrices; const char *name; } Case;
typedef struct { const Case *c; unsigned thread, threads, cpu; } Job;
static unsigned char *weights;
static float *arenas[6], t3[256];
static pthread_barrier_t start;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9*(double)t.tv_nsec;
}

static void *work(void *arg) {
    const Job *j = arg;
    const Case *c = j->c;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(j->cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    const unsigned stride = c->kind == 2 ? 2*(c->width/128)*33 : c->width/128*82;
    const unsigned first = c->rows*j->thread/j->threads, last = c->rows*(j->thread+1)/j->threads;
    float *a = arenas[j->thread];
    uint32_t p[32] = {8 + 3*c->rows, 8, c->width, c->rows, 3, 66, stride};
    pthread_barrier_wait(&start);
    for (unsigned m = 0; m < c->matrices; ++m) {
        const unsigned char *w = weights + (size_t)m*c->rows*stride;
        if (c->kind < 2) {
            if (!bs_cpu_dense3(a, p, w, first, last, (int)c->kind, BS_CPU_SERIAL)) abort();
        } else {
            // One expert: gate and up rows side by side, one token.
            for (unsigned row = first; row < last; ++row)
                bs_cpu_gu_row(a + p[0], w + (size_t)row*stride, w + (size_t)row*stride + stride/2,
                              c->width/128, t3, BS_CPU_SERIAL, a + 8 + 2*row);
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 7) return 2;
    // SSM QKV, mixer down and mixer up as dense3, then a ternary expert.
    Case cases[] = {{0, 2048, 12288, 0, "dense3_2048x12288"}, {1, 2048, 12288, 0, "dense3_signed_2048x12288"},
                    {1, 8192, 260, 0, "dense3_signed_8192x260"}, {1, 256, 8192, 0, "dense3_signed_256x8192"},
                    {2, 2048, 512, 0, "gate_up_2048x512"}};
    if (posix_memalign((void **)&weights, 4096, BYTES)) return 1;
    uint64_t state = 165;
    for (size_t i = 0; i < BYTES; ++i) {
        state = state*6364136223846793005u + 1442695040888963407u;
        // Keep every binary16 scale finite: any byte below 0x7c as its high byte.
        weights[i] = (unsigned char)((state >> 33) % 0x7c);
    }
    for (unsigned i = 0; i < 256; ++i) t3[i] = 1.0f/(float)(i + 1);
    for (unsigned t = 0; t < 6; ++t) {
        arenas[t] = malloc((8 + 3*12288 + 3*8192) * sizeof(float));
        for (unsigned i = 0; i < 8 + 3*12288 + 3*8192; ++i) arenas[t][i] = (float)(i % 17) - 8.25f;
    }
    for (unsigned k = 0; k < sizeof(cases)/sizeof(*cases); ++k) {
        Case *c = &cases[k];
        const size_t stride = c->kind == 2 ? 2*(c->width/128)*33 : c->width/128*82;
        c->matrices = (unsigned)(BYTES / (stride*c->rows));
        const double bytes = (double)c->matrices*c->rows*(double)stride;
        const double mads = (double)c->matrices*c->rows*c->width*(c->kind == 2 ? 2 : 3);
        for (unsigned n = 1; n <= 6; n = n < 4 ? 2*n : n + 2) {
            printf("{\"case\":\"%s\",\"threads\":%u,\"bytes\":%.0f,\"mads\":%.0f,\"seconds\":[", c->name, n, bytes, mads);
            for (unsigned s = 0; s < SAMPLES; ++s) {
                pthread_t ids[6];
                Job jobs[6];
                pthread_barrier_init(&start, NULL, n + 1);
                for (unsigned t = 0; t < n; ++t) {
                    jobs[t] = (Job){c, t, n, (unsigned)atoi(argv[1 + t])};
                    pthread_create(&ids[t], NULL, work, &jobs[t]);
                }
                pthread_barrier_wait(&start);
                const double begin = now();
                for (unsigned t = 0; t < n; ++t) pthread_join(ids[t], NULL);
                printf("%s%.6f", s ? "," : "", now() - begin);
                pthread_barrier_destroy(&start);
            }
            printf("]}\n");
            fflush(stdout);
        }
    }
    return 0;
}
