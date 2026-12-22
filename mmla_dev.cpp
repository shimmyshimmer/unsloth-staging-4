// BF16 x F32 GEMM with BFMMLA (see bf16-mmla.h).
//
// Layout: 8 weight rows and 8 activation rows per tile, 4 values of k per instruction. A panel holds, for each group of
// 4 k, the 8 rows as 4 registers of 2 rows x 4 values. Activations are packed once per mul_mat into work (shared),
// weights 8 rows x k_kc at a time into a stack buffer, so the mapped weight file is read once per activation block.

#include "bf16-mmla.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_NEON) && !(defined(_MSC_VER) && !defined(__clang__))
#if !defined(__clang__) || __clang_major__ >= 16 || (defined(__apple_build_version__) && __clang_major__ >= 15)
#define GGML_BF16_MMLA_IMPL 1
#endif
#endif

static std::atomic<int64_t> g_bf16_mmla_count{0};

#ifdef GGML_BF16_MMLA_IMPL

#include <arm_neon.h>

#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// The build variants stay as they are: only these functions may hold BF16 instructions, and they run after the check.
#if defined(__clang__)
#define BF16_FN __attribute__((target("bf16")))
#else
#define BF16_FN __attribute__((target("+bf16")))
#endif

namespace {

constexpr int64_t k_mr = 8;     // weight rows per tile
constexpr int64_t k_nr = 8;     // activation rows per tile
static int64_t envi(const char * n, int64_t d) { const char * e = getenv(n); return e ? atoll(e) : d; }
static const int64_t k_kc = envi("MM_KC", 512); //    // values of k per block (a weight panel of 8 KiB)
static const int64_t k_nc = envi("MM_NC", 512); //    // activation rows per block (0.5 to 1 MiB of packed activations)

bool cpu_has_bf16() {
#if defined(__linux__)
    return (getauxval(AT_HWCAP2) >> 14) & 1;  // HWCAP2_BF16
#elif defined(__APPLE__)
    int    v = 0;
    size_t n = sizeof(v);
    return sysctlbyname("hw.optional.arm.FEAT_BF16", &v, &n, nullptr, 0) == 0 && v != 0;
#elif defined(_WIN32)
    return IsProcessorFeaturePresent(68) != 0;  // PF_ARM_V86_BF16_INSTRUCTIONS_AVAILABLE; false on a Windows without it
#else
    return false;
#endif
}

int mode() {
    static const int m = [] {
        const char * e = getenv("GGML_CPU_ARM_BF16_MMLA");
        if (e != nullptr && e[0] >= '0' && e[0] <= '4') {
            return e[0] - '0';
        }
#if defined(__APPLE__)
        return 0;
#else
        return 2;
#endif
    }();
    return m;
}

inline int64_t pad(int64_t n, int64_t to) {
    return (n + to - 1)/to*to;
}

// 8 weight rows (fewer: zero rows) x kc values from k0 on; the last group of 4 is padded with zeros
BF16_FN void pack_weights(const ggml_bf16_t * a, size_t stride, int64_t rows, int64_t kc, uint16_t * out) {
    const int64_t k4 = kc & ~(int64_t) 3;
    for (int64_t r = 0; r < k_mr; ++r) {
        uint16_t * o = out + (r/2)*8 + (r & 1)*4;
        if (r >= rows) {
            for (int64_t k = 0; k < kc; k += 4, o += 32) {
                vst1_u16(o, vdup_n_u16(0));
            }
            continue;
        }
        const uint16_t * s = (const uint16_t *) (a + r*stride);
        for (int64_t k = 0; k < k4; k += 4, o += 32) {
            vst1_u16(o, vld1_u16(s + k));
        }
        if (k4 < kc) {
            uint16_t tail[4] = { 0, 0, 0, 0 };
            memcpy(tail, s + k4, (kc - k4)*sizeof(uint16_t));
            vst1_u16(o, vld1_u16(tail));
        }
    }
}

// x -> hi = BF16(x), and with lo != nullptr lo = BF16(x - hi)
BF16_FN inline void split4(float32x4_t x, uint16_t * hi, uint16_t * lo) {
    const uint16x4_t h = vreinterpret_u16_bf16(vcvt_bf16_f32(x));
    vst1_u16(hi, h);
    if (lo != nullptr) {
        const float32x4_t hf     = vreinterpretq_f32_u32(vshll_n_u16(h, 16));
        const uint32x4_t  finite = vcaltq_f32(hf, vdupq_n_f32(INFINITY));  // inf - inf would turn an inf into a NaN
        const float32x4_t rest   = vreinterpretq_f32_u32(vandq_u32(finite, vreinterpretq_u32_f32(vsubq_f32(x, hf))));
        vst1_u16(lo, vreinterpret_u16_bf16(vcvt_bf16_f32(rest)));
    }
}

BF16_FN void pack_activations(const float * b, size_t stride, int64_t rows, int64_t kc, uint16_t * hi, uint16_t * lo) {
    const int64_t k4 = kc & ~(int64_t) 3;
    for (int64_t r = 0; r < k_nr; ++r) {
        const int64_t off = (r/2)*8 + (r & 1)*4;
        for (int64_t k = 0; k < kc; k += 4) {
            float32x4_t x = vdupq_n_f32(0.0f);
            if (r < rows) {
                if (k < k4) {
                    x = vld1q_f32(b + r*stride + k);
                } else {
                    float tail[4] = { 0, 0, 0, 0 };
                    memcpy(tail, b + r*stride + k, (kc - k4)*sizeof(float));
                    x = vld1q_f32(tail);
                }
            }
            split4(x, hi + k*8 + off, lo ? lo + k*8 + off : nullptr);
        }
    }
}

// out[iy][ix] = sum over k of the 8 weight rows times the 8 activation rows (hi, then lo if there is one)
BF16_FN void kernel_8x8(const uint16_t * a, const uint16_t * hi, const uint16_t * lo, int64_t kc, float * out) {
    float32x4_t c[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            c[i][j] = vdupq_n_f32(0.0f);
        }
    }
    float32x4_t c00 = c[0][0], c01 = c[0][1], c02 = c[0][2], c03 = c[0][3];
    float32x4_t c10 = c[1][0], c11 = c[1][1], c12 = c[1][2], c13 = c[1][3];
    float32x4_t c20 = c[2][0], c21 = c[2][1], c22 = c[2][2], c23 = c[2][3];
    float32x4_t c30 = c[3][0], c31 = c[3][1], c32 = c[3][2], c33 = c[3][3];
    for (const uint16_t * b = hi; b != nullptr; b = b == hi ? lo : nullptr) {
        for (int64_t k = 0; k < kc; k += 4) {
            const uint16_t *   pa = a + k*8;
            const uint16_t *   pb = b + k*8;
            const bfloat16x8_t a0 = vreinterpretq_bf16_u16(vld1q_u16(pa));
            const bfloat16x8_t a1 = vreinterpretq_bf16_u16(vld1q_u16(pa + 8));
            const bfloat16x8_t a2 = vreinterpretq_bf16_u16(vld1q_u16(pa + 16));
            const bfloat16x8_t a3 = vreinterpretq_bf16_u16(vld1q_u16(pa + 24));
            const bfloat16x8_t b0 = vreinterpretq_bf16_u16(vld1q_u16(pb));
            const bfloat16x8_t b1 = vreinterpretq_bf16_u16(vld1q_u16(pb + 8));
            const bfloat16x8_t b2 = vreinterpretq_bf16_u16(vld1q_u16(pb + 16));
            const bfloat16x8_t b3 = vreinterpretq_bf16_u16(vld1q_u16(pb + 24));
            c00 = vbfmmlaq_f32(c00, a0, b0); c01 = vbfmmlaq_f32(c01, a0, b1); c02 = vbfmmlaq_f32(c02, a0, b2); c03 = vbfmmlaq_f32(c03, a0, b3);
            c10 = vbfmmlaq_f32(c10, a1, b0); c11 = vbfmmlaq_f32(c11, a1, b1); c12 = vbfmmlaq_f32(c12, a1, b2); c13 = vbfmmlaq_f32(c13, a1, b3);
            c20 = vbfmmlaq_f32(c20, a2, b0); c21 = vbfmmlaq_f32(c21, a2, b1); c22 = vbfmmlaq_f32(c22, a2, b2); c23 = vbfmmlaq_f32(c23, a2, b3);
            c30 = vbfmmlaq_f32(c30, a3, b0); c31 = vbfmmlaq_f32(c31, a3, b1); c32 = vbfmmlaq_f32(c32, a3, b2); c33 = vbfmmlaq_f32(c33, a3, b3);
        }
    }
    // each register is { a0*b0, a0*b1, a1*b0, a1*b1 }
#define GGML_BF16_ROWS(j, c0, c1, c2, c3)            \
    vst1q_f32(out + (2*(j))*8,         vuzp1q_f32(c0, c1)); \
    vst1q_f32(out + (2*(j))*8 + 4,     vuzp1q_f32(c2, c3)); \
    vst1q_f32(out + (2*(j) + 1)*8,     vuzp2q_f32(c0, c1)); \
    vst1q_f32(out + (2*(j) + 1)*8 + 4, vuzp2q_f32(c2, c3));
    GGML_BF16_ROWS(0, c00, c10, c20, c30)
    GGML_BF16_ROWS(1, c01, c11, c21, c31)
    GGML_BF16_ROWS(2, c02, c12, c22, c32)
    GGML_BF16_ROWS(3, c03, c13, c23, c33)
#undef GGML_BF16_ROWS
}

BF16_FN void kernel_8x8i(const uint16_t * a, const uint16_t * hi, const uint16_t * lo, int64_t kc, float * out) {
    float32x4_t c[4][4];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) c[i][j] = vdupq_n_f32(0.0f);
    float32x4_t c00 = c[0][0], c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    float32x4_t c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
#define L(p) vreinterpretq_bf16_u16(vld1q_u16(p))
#define COL(j, q) { const bfloat16x8_t b = L(q + 8*j); c0##j = vbfmmlaq_f32(c0##j, a0, b); c1##j = vbfmmlaq_f32(c1##j, a1, b); c2##j = vbfmmlaq_f32(c2##j, a2, b); c3##j = vbfmmlaq_f32(c3##j, a3, b); }
    for (int64_t k = 0; k < kc; k += 4) {
        const uint16_t * pa = a + k*8; const uint16_t * ph = hi + k*8; const uint16_t * pl = lo + k*8;
        const bfloat16x8_t a0 = L(pa), a1 = L(pa + 8), a2 = L(pa + 16), a3 = L(pa + 24);
        COL(0, ph) COL(1, ph) COL(2, ph) COL(3, ph) COL(0, pl) COL(1, pl) COL(2, pl) COL(3, pl)
    }
#define ROWS(j) vst1q_f32(out + (2*(j))*8, vuzp1q_f32(c0##j, c1##j)); vst1q_f32(out + (2*(j))*8 + 4, vuzp1q_f32(c2##j, c3##j)); \
    vst1q_f32(out + (2*(j) + 1)*8, vuzp2q_f32(c0##j, c1##j)); vst1q_f32(out + (2*(j) + 1)*8 + 4, vuzp2q_f32(c2##j, c3##j));
    ROWS(0) ROWS(1) ROWS(2) ROWS(3)
#undef L
}

// ---- mode 3: F32 GEMM on packed panels, 8 weight rows x 12 activation rows, for CPUs without BF16
constexpr int64_t f_nr = 12;
inline void tr4(const float32x4_t r[4], float * o, size_t s) {
    const float32x4_t a = vtrn1q_f32(r[0], r[1]), b = vtrn2q_f32(r[0], r[1]), c = vtrn1q_f32(r[2], r[3]), d = vtrn2q_f32(r[2], r[3]);
#define D(x) vreinterpretq_f64_f32(x)
    vst1q_f32(o,       vreinterpretq_f32_f64(vtrn1q_f64(D(a), D(c)))); vst1q_f32(o + s,   vreinterpretq_f32_f64(vtrn1q_f64(D(b), D(d))));
    vst1q_f32(o + 2*s, vreinterpretq_f32_f64(vtrn2q_f64(D(a), D(c)))); vst1q_f32(o + 3*s, vreinterpretq_f32_f64(vtrn2q_f64(D(b), D(d))));
#undef D
}
inline float32x4_t ldw(const float * p) { return vld1q_f32(p); }
inline float32x4_t ldw(const ggml_bf16_t * p) { return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16((const uint16_t *) p), 16)); }
template <typename T> void f_pack(const T * s, size_t stride, int64_t rows, int64_t kc, int64_t w, float * out) {
    for (int64_t r = 0; r < w; r += 4) {
        int64_t k = 0;
        for (; k < kc; k += 4) {
            float32x4_t v[4];
            for (int q = 0; q < 4; ++q) {
                if (r + q >= rows) { v[q] = vdupq_n_f32(0.0f); continue; }
                const T * x = s + (r + q)*stride + k;
                if (k + 4 <= kc) { v[q] = ldw(x); } else { T tail[4]; memset(tail, 0, sizeof(tail)); memcpy(tail, x, (kc - k)*sizeof(T)); v[q] = ldw(tail); }
            }
            tr4(v, out + k*w + r, w);
        }
    }
}
void kernel_f32(const float * a, const float * b, int64_t kc, float * out) {
    float32x4_t p0 = vdupq_n_f32(0.0f), q0 = p0, p1 = vdupq_n_f32(0.0f), q1 = p1, p2 = vdupq_n_f32(0.0f), q2 = p2, p3 = vdupq_n_f32(0.0f), q3 = p3, p4 = vdupq_n_f32(0.0f), q4 = p4, p5 = vdupq_n_f32(0.0f), q5 = p5, p6 = vdupq_n_f32(0.0f), q6 = p6, p7 = vdupq_n_f32(0.0f), q7 = p7, p8 = vdupq_n_f32(0.0f), q8 = p8, p9 = vdupq_n_f32(0.0f), q9 = p9, p10 = vdupq_n_f32(0.0f), q10 = p10, p11 = vdupq_n_f32(0.0f), q11 = p11;
    for (int64_t k = 0; k < kc; ++k, a += 8, b += 12) {
        const float32x4_t a0 = vld1q_f32(a), a1 = vld1q_f32(a + 4), b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), b2 = vld1q_f32(b + 8);
        p0 = vfmaq_laneq_f32(p0, a0, b0, 0); q0 = vfmaq_laneq_f32(q0, a1, b0, 0);
        p1 = vfmaq_laneq_f32(p1, a0, b0, 1); q1 = vfmaq_laneq_f32(q1, a1, b0, 1);
        p2 = vfmaq_laneq_f32(p2, a0, b0, 2); q2 = vfmaq_laneq_f32(q2, a1, b0, 2);
        p3 = vfmaq_laneq_f32(p3, a0, b0, 3); q3 = vfmaq_laneq_f32(q3, a1, b0, 3);
        p4 = vfmaq_laneq_f32(p4, a0, b1, 0); q4 = vfmaq_laneq_f32(q4, a1, b1, 0);
        p5 = vfmaq_laneq_f32(p5, a0, b1, 1); q5 = vfmaq_laneq_f32(q5, a1, b1, 1);
        p6 = vfmaq_laneq_f32(p6, a0, b1, 2); q6 = vfmaq_laneq_f32(q6, a1, b1, 2);
        p7 = vfmaq_laneq_f32(p7, a0, b1, 3); q7 = vfmaq_laneq_f32(q7, a1, b1, 3);
        p8 = vfmaq_laneq_f32(p8, a0, b2, 0); q8 = vfmaq_laneq_f32(q8, a1, b2, 0);
        p9 = vfmaq_laneq_f32(p9, a0, b2, 1); q9 = vfmaq_laneq_f32(q9, a1, b2, 1);
        p10 = vfmaq_laneq_f32(p10, a0, b2, 2); q10 = vfmaq_laneq_f32(q10, a1, b2, 2);
        p11 = vfmaq_laneq_f32(p11, a0, b2, 3); q11 = vfmaq_laneq_f32(q11, a1, b2, 3);
    }
    vst1q_f32(out + 0, p0); vst1q_f32(out + 4, q0);
    vst1q_f32(out + 8, p1); vst1q_f32(out + 12, q1);
    vst1q_f32(out + 16, p2); vst1q_f32(out + 20, q2);
    vst1q_f32(out + 24, p3); vst1q_f32(out + 28, q3);
    vst1q_f32(out + 32, p4); vst1q_f32(out + 36, q4);
    vst1q_f32(out + 40, p5); vst1q_f32(out + 44, q5);
    vst1q_f32(out + 48, p6); vst1q_f32(out + 52, q6);
    vst1q_f32(out + 56, p7); vst1q_f32(out + 60, q7);
    vst1q_f32(out + 64, p8); vst1q_f32(out + 68, q8);
    vst1q_f32(out + 72, p9); vst1q_f32(out + 76, q9);
    vst1q_f32(out + 80, p10); vst1q_f32(out + 84, q10);
    vst1q_f32(out + 88, p11); vst1q_f32(out + 92, q11);
}

// Packed activations: k blocks of k_kc, in each block the panels of 8 rows, in each panel hi, then lo in mode 2
inline size_t panel_offset(int64_t k0, int64_t kc4, int64_t npanel, int64_t p, int parts) {
    return (size_t) (k0*k_nr*npanel + p*kc4*k_nr)*parts;
}

}  // namespace

#endif  // GGML_BF16_MMLA_IMPL

extern "C" {

bool ggml_cpu_bf16_mmla_applies(int64_t ne00, int64_t ne01, int64_t nrows1) {
#ifdef GGML_BF16_MMLA_IMPL
    return ne00 >= 32 && ne01 >= k_mr && nrows1 >= 4 && mode() != 0;
#else
    (void) ne00; (void) ne01; (void) nrows1;
    return false;
#endif
}

size_t ggml_cpu_bf16_mmla_wsize(int64_t ne00, int64_t nrows1) {
#ifdef GGML_BF16_MMLA_IMPL
    if (mode() == 3) return 64 + (size_t) (pad(ne00, 4)*pad(nrows1, f_nr))*sizeof(float);
    return 64 + (size_t) (pad(ne00, 4)*pad(nrows1, k_nr))*sizeof(uint16_t)*(mode() == 1 ? 1 : 2);
#else
    (void) ne00; (void) nrows1;
    return 0;
#endif
}

void ggml_cpu_bf16_mmla_prepare(int64_t ne00, int64_t nrows1, const float * B, size_t stride_B, void * work, int ith, int nth) {
#ifdef GGML_BF16_MMLA_IMPL
    if (mode() == 3) {
        const int64_t np = pad(nrows1, f_nr)/f_nr;
        float * w3 = (float *) GGML_PAD((uintptr_t) work, 64);
        for (int64_t p = np*ith/nth; p < np*(ith + 1)/nth; ++p) for (int64_t k0 = 0; k0 < ne00; k0 += k_kc) {
            const int64_t kc = ne00 - k0 < k_kc ? ne00 - k0 : k_kc, kc4 = pad(kc, 4), rows = nrows1 - p*f_nr < f_nr ? nrows1 - p*f_nr : f_nr;
            f_pack(B + p*f_nr*stride_B + k0, stride_B, rows, kc, f_nr, w3 + k0*f_nr*np + p*kc4*f_nr);
        }
        return;
    }
    const int     parts  = mode() == 1 ? 1 : 2;
    const int64_t npanel = pad(nrows1, k_nr)/k_nr;
    uint16_t *    w      = (uint16_t *) GGML_PAD((uintptr_t) work, 64);
    for (int64_t p = npanel*ith/nth; p < npanel*(ith + 1)/nth; ++p) {
        const int64_t rows = nrows1 - p*k_nr < k_nr ? nrows1 - p*k_nr : k_nr;
        for (int64_t k0 = 0; k0 < ne00; k0 += k_kc) {
            const int64_t kc  = ne00 - k0 < k_kc ? ne00 - k0 : k_kc;
            const int64_t kc4 = pad(kc, 4);
            uint16_t *    hi  = w + panel_offset(k0, kc4, npanel, p, parts);
            pack_activations(B + p*k_nr*stride_B + k0, stride_B, rows, kc, hi, parts == 2 ? hi + kc4*k_nr : nullptr);
        }
    }
#else
    (void) ne00; (void) nrows1; (void) B; (void) stride_B; (void) work; (void) ith; (void) nth;
#endif
}

void ggml_cpu_bf16_mmla_compute(const struct ggml_compute_params * params, int64_t ne00, int64_t ne01, int64_t nrows1,
                                const void * A, size_t stride_A, const void * work, float * C, size_t stride_C) {
#ifdef GGML_BF16_MMLA_IMPL
    if (params->ith == 0) {
        g_bf16_mmla_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (mode() == 3) {
        const int64_t np = pad(nrows1, f_nr)/f_nr;
        const float * w3 = (const float *) GGML_PAD((uintptr_t) work, 64);
        alignas(64) float wa3[8*2048], t3[8*f_nr];
        int64_t st = 64;
        while (st > 8 && (ne01 + st - 1)/st < 4*(int64_t) params->nth) st /= 2;
        const int64_t nch = (ne01 + st - 1)/st, pstep = k_nc/f_nr;
        for (int64_t c = params->ith; c < nch; c = ggml_threadpool_chunk_add(params->threadpool, 1)) {
            const int64_t i_end = (c + 1)*st < ne01 ? (c + 1)*st : ne01;
            for (int64_t p0 = 0; p0 < np; p0 += pstep) for (int64_t k0 = 0; k0 < ne00; k0 += k_kc) {
                const int64_t kc = ne00 - k0 < k_kc ? ne00 - k0 : k_kc, kc4 = pad(kc, 4);
                for (int64_t i = c*st; i < i_end; i += 8) {
                    const int64_t mr = i_end - i < 8 ? i_end - i : 8;
                    f_pack((const ggml_bf16_t *) A + i*stride_A + k0, stride_A, mr, kc, 8, wa3);
                    for (int64_t p = p0; p < np && p < p0 + pstep; ++p) {
                        const int64_t nr = nrows1 - p*f_nr < f_nr ? nrows1 - p*f_nr : f_nr;
                        kernel_f32(wa3, w3 + k0*f_nr*np + p*kc4*f_nr, kc, t3);
                        for (int64_t j = 0; j < nr; ++j) { float * d = C + (p*f_nr + j)*stride_C + i;
                            if (mr == 8) { vst1q_f32(d, k0 ? vaddq_f32(vld1q_f32(d), vld1q_f32(t3 + j*8)) : vld1q_f32(t3 + j*8)); vst1q_f32(d + 4, k0 ? vaddq_f32(vld1q_f32(d + 4), vld1q_f32(t3 + j*8 + 4)) : vld1q_f32(t3 + j*8 + 4)); }
                            else for (int64_t r = 0; r < mr; ++r) d[r] = k0 == 0 ? t3[j*8 + r] : d[r] + t3[j*8 + r]; }
                    }
                }
            }
        }
        return;
    }
    const int          parts  = mode() == 1 ? 1 : 2;
    const int64_t      npanel = pad(nrows1, k_nr)/k_nr;
    const uint16_t *   w      = (const uint16_t *) GGML_PAD((uintptr_t) work, 64);
    alignas(64) uint16_t wa[k_mr*4096];
    alignas(64) float    t[k_nr*k_mr];

    int64_t step = 64;  // weight rows per chunk
    while (step > k_mr && (ne01 + step - 1)/step < 4*(int64_t) params->nth) {
        step /= 2;
    }
    const int64_t nchunk = (ne01 + step - 1)/step;
    for (int64_t c = params->ith; c < nchunk; c = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t i_end = (c + 1)*step < ne01 ? (c + 1)*step : ne01;
        for (int64_t p0 = 0; p0 < npanel; p0 += k_nc/k_nr) {
            const int64_t p1 = p0 + k_nc/k_nr < npanel ? p0 + k_nc/k_nr : npanel;
            for (int64_t k0 = 0; k0 < ne00; k0 += k_kc) {
                const int64_t kc  = ne00 - k0 < k_kc ? ne00 - k0 : k_kc;
                const int64_t kc4 = pad(kc, 4);
                for (int64_t i = c*step; i < i_end; i += k_mr) {
                    const int64_t mr = i_end - i < k_mr ? i_end - i : k_mr;
                    pack_weights((const ggml_bf16_t *) A + i*stride_A + k0, stride_A, mr, kc, wa);
                    for (int64_t p = p0; p < p1; ++p) {
                        const int64_t    nr = nrows1 - p*k_nr < k_nr ? nrows1 - p*k_nr : k_nr;
                        const uint16_t * hi = w + panel_offset(k0, kc4, npanel, p, parts);
                        if (mode() == 4) kernel_8x8i(wa, hi, hi + kc4*k_nr, kc4, t); else
                        kernel_8x8(wa, hi, parts == 2 ? hi + kc4*k_nr : nullptr, kc4, t);
                        for (int64_t j = 0; j < nr; ++j) {
                            float * d = C + (p*k_nr + j)*stride_C + i;
                            for (int64_t r = 0; r < mr; ++r) {
                                d[r] = k0 == 0 ? t[j*k_mr + r] : d[r] + t[j*k_mr + r];
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void) params; (void) ne00; (void) ne01; (void) nrows1; (void) A; (void) stride_A; (void) work; (void) C; (void) stride_C;
    GGML_ABORT("ggml_cpu_bf16_mmla_compute: not built for this CPU");
#endif
}

int64_t ggml_cpu_bf16_mmla_count(void) {
    return g_bf16_mmla_count.load(std::memory_order_relaxed);
}

}  // extern "C"
