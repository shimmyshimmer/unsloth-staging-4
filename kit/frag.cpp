// frag GIB HOLE MODE : takes GIB of memory in 4 KiB pages, gives back HOLE of every 16 pages, keeps the rest until it is killed (as a server that has been running for days). MODE pin: the
// pages that stay cannot be moved (as memory pinned for a graphics card). fill FILE GIB: file cache page by page, so that no free memory is left. SPDX-License-Identifier: AGPL-3.0-only
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/resource.h>
#include <linux/io_uring.h>
#include <fcntl.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
int main(int c, char ** v) {
    if (std::string(v[1]) == "fill") { int f = open(v[2], O_RDONLY); posix_fadvise(f, 0, 0, POSIX_FADV_RANDOM); static char b[4096]; size_t n = (size_t) atoi(v[3]) << 30; for (size_t o = 0; o < n; o += 4096) if (pread(f, b, 4096, o) != 4096) break; return 0; }
    size_t n = (size_t) (atof(v[1]) * (1ul << 30)) & ~65535ul; int hole = atoi(v[2]); std::string mode = c > 3 ? v[3] : ""; char * p = (char *) mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(p, n, MADV_NOHUGEPAGE);
    for (size_t o = 0; o < n; o += 4096) p[o] = (char) (o >> 12) | 1;
    for (size_t o = 0; o < n; o += 65536) madvise(p + o, hole * 4096, MADV_DONTNEED);
    size_t pinned = 0;
    if (mode == "pin") { rlimit r = { RLIM_INFINITY, RLIM_INFINITY }; setrlimit(RLIMIT_MEMLOCK, &r); for (size_t o = 0; o < n; ) { io_uring_params q; memset(&q, 0, sizeof q); int fd = syscall(SYS_io_uring_setup, 4, &q); if (fd < 0) { perror("io_uring_setup"); break; }
            std::vector<iovec> io; for (; o < n && io.size() < 16000; o += 65536) io.push_back({ p + o + hole * 4096, (size_t) (16 - hole) * 4096 }); if (syscall(SYS_io_uring_register, fd, IORING_REGISTER_BUFFERS, io.data(), (unsigned) io.size()) != 0) { perror("register"); break; } pinned += io.size() * (16 - hole) * 4096; } }
    printf("READY pinned %zu MiB of %zu held\n", pinned >> 20, (n / 65536 * (16 - hole) * 4096) >> 20); fflush(stdout); pause(); }
