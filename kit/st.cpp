// st LIB : saves as llama-server makes them, through the published libllama-common (common_state_alloc / common_state_free). SPDX-License-Identifier: AGPL-3.0-only
#include <dlfcn.h>
#include <sys/resource.h>
#include <sys/prctl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static long vm(const char * k) { std::ifstream f("/proc/vmstat"); std::string a; long v, s = 0; while (f >> a >> v) if (a.rfind(k, 0) == 0) s += v; return s; }
static long smaps(const char * k) { std::ifstream f("/proc/self/smaps_rollup"); std::string l; while (std::getline(f, l)) if (l.rfind(k, 0) == 0) return atol(l.c_str() + strlen(k) + 1) / 1024; return -1; }
int main(int argc, char ** argv) {
    if (getenv("ST_NOTHP")) prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0);
    void * h = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL); if (!h) { puts(dlerror()); return 1; }
    auto al = (void * (*)(size_t)) dlsym(h, "_Z18common_state_allocm"); auto fr = (void (*)(void *, size_t)) dlsym(h, "_Z17common_state_freePvm"); auto pr = (bool (*)(const std::vector<size_t> &, size_t)) dlsym(h, "_Z20common_state_prepareRKSt6vectorImSaImEEm"); if (!al || !fr || !pr) { puts("NO SYMBOL"); return 1; }
    const size_t M = 1 << 20; std::vector<char> src(64 * M, 1);
    auto save = [&](size_t n, const char * what) { rusage a, b; long c0 = vm("compact_stall"), d0 = vm("allocstall"), t0 = vm("thp_fault_alloc"); if (getenv("ST_PREP")) { pr({ n }, (size_t) 8 << 30); } /* the server was idle for a moment and began this buffer */ getrusage(RUSAGE_THREAD, &a); double t = now(); char * p = (char *) al(n); double t1 = now();
        double worst = 0; for (size_t o = 0; o < n; o += 1 * M) { double q = now(); memcpy(p + o, src.data() + o % (64 * M), std::min(M, n - o)); worst = std::max(worst, now() - q); } double t2 = now(); getrusage(RUSAGE_THREAD, &b);
        printf("SAVE %s %zu MiB ms %.0f new %.0f worst_mib %.0f faults %ld stalls %ld reclaims %ld huge %ld sys_ms %.0f AnonHuge %ld\n", what, n / M, (t2 - t) * 1e3, (t1 - t) * 1e3, worst * 1e3, b.ru_minflt - a.ru_minflt, vm("compact_stall") - c0, vm("allocstall") - d0, vm("thp_fault_alloc") - t0,
            (b.ru_stime.tv_sec - a.ru_stime.tv_sec) * 1e3 + (b.ru_stime.tv_usec - a.ru_stime.tv_usec) / 1e3, smaps("AnonHugePages:")); fflush(stdout); return p; };
    for (int i = 0; i < (getenv("ST_BIGFIRST") ? 0 : 6); i++) save(73 * M + 4096 * i * 600, "ckpt"); // stay in use, as checkpoints do
    char * big = save(3432 * M, "chat"); save(805 * M, "chat"); for (int i = 0; i < 3; i++) save(80 * M + 4096 * i * 600, "ckpt");
    size_t bad = 0; for (size_t o = 0; o < 3432 * M; o += 4096) bad += big[o] != 1; printf("BYTES bad %zu\n", bad); fflush(stdout); _exit(0);
}
