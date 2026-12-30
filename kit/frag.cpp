// frag GIB HOLE : takes GIB of memory in 4 KiB pages, gives back HOLE of every 16 pages, keeps the rest until it is killed (as a server that has been running for days). SPDX-License-Identifier: AGPL-3.0-only
#include <sys/mman.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
int main(int c, char ** v) { size_t n = (size_t) (atof(v[1]) * (1ul << 30)) & ~65535ul; int hole = atoi(v[2]); bool lock = c > 3; char * p = (char *) mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(p, n, MADV_NOHUGEPAGE);
    for (size_t o = 0; o < n; o += 4096) p[o] = (char) (o >> 12) | 1; for (size_t o = 0; o < n; o += 65536) madvise(p + o, hole * 4096, MADV_DONTNEED); if (lock) for (size_t o = 0; o < n; o += 65536) mlock(p + o + 61440, 4096); puts("READY"); fflush(stdout); pause(); }
