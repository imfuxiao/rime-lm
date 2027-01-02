// Copyright RIME Developers. Distributed under the BSD License.

#include "lm3_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include "lm_text_utils.h"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__APPLE__) && defined(__aarch64__)
#include <sys/sysctl.h>
#if defined(TARGET_OS_IOS) && TARGET_OS_IOS && __has_include(<os/proc.h>)
#include <os/proc.h>
#define RIME_LM3_HAS_OS_PROC 1
#endif
#elif defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace rime::lm {

namespace {

inline size_t Align64(size_t n) {
  return (n + 63u) & ~static_cast<size_t>(63u);
}

inline size_t CountTrailingZeros64(uint64_t bits) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
  unsigned long idx = 0;
  _BitScanForward64(&idx, bits);
  return static_cast<size_t>(idx);
#elif defined(_MSC_VER)
  unsigned long idx = 0;
  const uint32_t lo = static_cast<uint32_t>(bits);
  if (lo != 0u) {
    _BitScanForward(&idx, lo);
    return static_cast<size_t>(idx);
  }
  _BitScanForward(&idx, static_cast<uint32_t>(bits >> 32));
  return static_cast<size_t>(idx) + 32u;
#else
  return static_cast<size_t>(__builtin_ctzll(bits));
#endif
}

inline float SiluF32(float x) {
  return x / (1.0f + std::exp(-x));
}

void QuantizeRowInt8(const float* x, size_t n, int8_t* out_q, float* out_scale) {
  float max_abs = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
  float32x4_t vmax = vdupq_n_f32(0.0f);
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i + 4)));
    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i + 8)));
    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i + 12)));
  }
  for (; i + 4 <= n; i += 4) {
    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
  }
  max_abs = vmaxvq_f32(vmax);
  for (; i < n; ++i) {
    max_abs = std::max(max_abs, std::fabs(x[i]));
  }
#else
  for (size_t i = 0; i < n; ++i) {
    max_abs = std::max(max_abs, std::fabs(x[i]));
  }
#endif
  if (max_abs < 1e-12f) {
    *out_scale = 0.0f;
    std::memset(out_q, 0, n);
    return;
  }
  *out_scale = max_abs / 127.0f;
  const float inv = 127.0f / max_abs;
#if defined(__aarch64__) && defined(__ARM_NEON)
  const float32x4_t vinv = vdupq_n_f32(inv);
  const int32x4_t vmin = vdupq_n_s32(-127);
  const int32x4_t vmax_i = vdupq_n_s32(127);
  size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    int32x4_t q0 = vmaxq_s32(vmin, vminq_s32(vmax_i, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + k), vinv))));
    int32x4_t q1 = vmaxq_s32(vmin, vminq_s32(vmax_i, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + k + 4), vinv))));
    int32x4_t q2 = vmaxq_s32(vmin, vminq_s32(vmax_i, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + k + 8), vinv))));
    int32x4_t q3 = vmaxq_s32(vmin, vminq_s32(vmax_i, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + k + 12), vinv))));
    int16x8_t p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
    int16x8_t p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
    vst1q_s8(out_q + k, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
  }
  for (; k < n; ++k) {
    int v = static_cast<int>(std::nearbyint(x[k] * inv));
    out_q[k] = static_cast<int8_t>(std::clamp(v, -127, 127));
  }
#else
  for (size_t k = 0; k < n; ++k) {
    int v = static_cast<int>(std::nearbyint(x[k] * inv));
    out_q[k] = static_cast<int8_t>(std::clamp(v, -127, 127));
  }
#endif
}

void RmsNormRow(const float* x, const float* w, size_t n, float eps, float* out) {
  float sum_sq = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
  float32x4_t vacc = vdupq_n_f32(0.0f);
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t vx = vld1q_f32(x + i);
    vacc = vfmaq_f32(vacc, vx, vx);
  }
  sum_sq = vaddvq_f32(vacc);
  for (; i < n; ++i) {
    sum_sq += x[i] * x[i];
  }
#else
  for (size_t i = 0; i < n; ++i) {
    sum_sq += x[i] * x[i];
  }
#endif
  const float scale = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);
#if defined(__aarch64__) && defined(__ARM_NEON)
  const float32x4_t vs = vdupq_n_f32(scale);
  size_t k = 0;
  for (; k + 4 <= n; k += 4) {
    vst1q_f32(out + k, vmulq_f32(vmulq_f32(vld1q_f32(x + k), vs), vld1q_f32(w + k)));
  }
  for (; k < n; ++k) {
    out[k] = x[k] * scale * w[k];
  }
#else
  for (size_t k = 0; k < n; ++k) {
    out[k] = x[k] * scale * w[k];
  }
#endif
}

#if defined(__aarch64__) && defined(__ARM_NEON)
__attribute__((target("dotprod"))) int32_t DotI8DotProd(const int8_t* a,
                                                        const int8_t* b,
                                                        size_t n) {
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
    acc1 = vdotq_s32(acc1, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
  }
  for (; i + 16 <= n; i += 16) {
    acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
  }
  int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
  for (; i < n; ++i) {
    sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  }
  return sum;
}

// High-throughput 4-token x 4-row tiled INT8 DotProd GEMM (`Y[M, R] = X[M, C] @ W[R, C]^T`).
// Eliminates 75% of weight memory bandwidth during Tree-Attention & Span-Lookahead!
__attribute__((target("dotprod"))) void QLinearBatchDotProd(
    const Lm3QuantMatrix& w,
    const int8_t* x_q,       // [M, C]
    const float* x_scale,    // [M]
    size_t M,
    float* y_out) {          // [M, R]
  const size_t R = w.rows;
  const size_t C = w.cols;

  size_t m = 0;
  for (; m + 4 <= M; m += 4) {
    const int8_t* x0 = x_q + (m + 0) * C;
    const int8_t* x1 = x_q + (m + 1) * C;
    const int8_t* x2 = x_q + (m + 2) * C;
    const int8_t* x3 = x_q + (m + 3) * C;
    const float xs0 = x_scale[m + 0];
    const float xs1 = x_scale[m + 1];
    const float xs2 = x_scale[m + 2];
    const float xs3 = x_scale[m + 3];

    size_t r = 0;
    for (; r + 4 <= R; r += 4) {
      const int8_t* w0 = w.q + (r + 0) * C;
      const int8_t* w1 = w.q + (r + 1) * C;
      const int8_t* w2 = w.q + (r + 2) * C;
      const int8_t* w3 = w.q + (r + 3) * C;

      int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
      int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);
      int32x4_t a20 = vdupq_n_s32(0), a21 = vdupq_n_s32(0), a22 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
      int32x4_t a30 = vdupq_n_s32(0), a31 = vdupq_n_s32(0), a32 = vdupq_n_s32(0), a33 = vdupq_n_s32(0);

      size_t c = 0;
      for (; c + 16 <= C; c += 16) {
        int8x16_t vw0 = vld1q_s8(w0 + c);
        int8x16_t vw1 = vld1q_s8(w1 + c);
        int8x16_t vw2 = vld1q_s8(w2 + c);
        int8x16_t vw3 = vld1q_s8(w3 + c);

        int8x16_t vx0 = vld1q_s8(x0 + c);
        int8x16_t vx1 = vld1q_s8(x1 + c);
        int8x16_t vx2 = vld1q_s8(x2 + c);
        int8x16_t vx3 = vld1q_s8(x3 + c);

        a00 = vdotq_s32(a00, vx0, vw0); a01 = vdotq_s32(a01, vx0, vw1);
        a02 = vdotq_s32(a02, vx0, vw2); a03 = vdotq_s32(a03, vx0, vw3);

        a10 = vdotq_s32(a10, vx1, vw0); a11 = vdotq_s32(a11, vx1, vw1);
        a12 = vdotq_s32(a12, vx1, vw2); a13 = vdotq_s32(a13, vx1, vw3);

        a20 = vdotq_s32(a20, vx2, vw0); a21 = vdotq_s32(a21, vx2, vw1);
        a22 = vdotq_s32(a22, vx2, vw2); a23 = vdotq_s32(a23, vx2, vw3);

        a30 = vdotq_s32(a30, vx3, vw0); a31 = vdotq_s32(a31, vx3, vw1);
        a32 = vdotq_s32(a32, vx3, vw2); a33 = vdotq_s32(a33, vx3, vw3);
      }

      const float ws0 = Fp16ToFp32(w.scale_fp16[r + 0]);
      const float ws1 = Fp16ToFp32(w.scale_fp16[r + 1]);
      const float ws2 = Fp16ToFp32(w.scale_fp16[r + 2]);
      const float ws3 = Fp16ToFp32(w.scale_fp16[r + 3]);

      auto finish = [&](int32x4_t v, const int8_t* xp, const int8_t* wp, float s) {
        int32_t acc = vaddvq_s32(v);
        for (size_t rem = c; rem < C; ++rem) {
          acc += static_cast<int32_t>(xp[rem]) * static_cast<int32_t>(wp[rem]);
        }
        return static_cast<float>(acc) * s;
      };

      y_out[(m + 0) * R + r + 0] = finish(a00, x0, w0, xs0 * ws0);
      y_out[(m + 0) * R + r + 1] = finish(a01, x0, w1, xs0 * ws1);
      y_out[(m + 0) * R + r + 2] = finish(a02, x0, w2, xs0 * ws2);
      y_out[(m + 0) * R + r + 3] = finish(a03, x0, w3, xs0 * ws3);

      y_out[(m + 1) * R + r + 0] = finish(a10, x1, w0, xs1 * ws0);
      y_out[(m + 1) * R + r + 1] = finish(a11, x1, w1, xs1 * ws1);
      y_out[(m + 1) * R + r + 2] = finish(a12, x1, w2, xs1 * ws2);
      y_out[(m + 1) * R + r + 3] = finish(a13, x1, w3, xs1 * ws3);

      y_out[(m + 2) * R + r + 0] = finish(a20, x2, w0, xs2 * ws0);
      y_out[(m + 2) * R + r + 1] = finish(a21, x2, w1, xs2 * ws1);
      y_out[(m + 2) * R + r + 2] = finish(a22, x2, w2, xs2 * ws2);
      y_out[(m + 2) * R + r + 3] = finish(a23, x2, w3, xs2 * ws3);

      y_out[(m + 3) * R + r + 0] = finish(a30, x3, w0, xs3 * ws0);
      y_out[(m + 3) * R + r + 1] = finish(a31, x3, w1, xs3 * ws1);
      y_out[(m + 3) * R + r + 2] = finish(a32, x3, w2, xs3 * ws2);
      y_out[(m + 3) * R + r + 3] = finish(a33, x3, w3, xs3 * ws3);
    }
    for (; r < R; ++r) {
      const int8_t* wr = w.q + r * C;
      const float ws = Fp16ToFp32(w.scale_fp16[r]);
      y_out[(m + 0) * R + r] = static_cast<float>(DotI8DotProd(x0, wr, C)) * (xs0 * ws);
      y_out[(m + 1) * R + r] = static_cast<float>(DotI8DotProd(x1, wr, C)) * (xs1 * ws);
      y_out[(m + 2) * R + r] = static_cast<float>(DotI8DotProd(x2, wr, C)) * (xs2 * ws);
      y_out[(m + 3) * R + r] = static_cast<float>(DotI8DotProd(x3, wr, C)) * (xs3 * ws);
    }
  }

  for (; m < M; ++m) {
    const int8_t* xm = x_q + m * C;
    const float xs = x_scale[m];
    float* ym = y_out + m * R;
    size_t r = 0;
    for (; r + 4 <= R; r += 4) {
      const int8_t* w0 = w.q + (r + 0) * C;
      const int8_t* w1 = w.q + (r + 1) * C;
      const int8_t* w2 = w.q + (r + 2) * C;
      const int8_t* w3 = w.q + (r + 3) * C;
      int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
      size_t c = 0;
      for (; c + 32 <= C; c += 32) {
        int8x16_t vx0 = vld1q_s8(xm + c), vx1 = vld1q_s8(xm + c + 16);
        a0 = vdotq_s32(vdotq_s32(a0, vx0, vld1q_s8(w0 + c)), vx1, vld1q_s8(w0 + c + 16));
        a1 = vdotq_s32(vdotq_s32(a1, vx0, vld1q_s8(w1 + c)), vx1, vld1q_s8(w1 + c + 16));
        a2 = vdotq_s32(vdotq_s32(a2, vx0, vld1q_s8(w2 + c)), vx1, vld1q_s8(w2 + c + 16));
        a3 = vdotq_s32(vdotq_s32(a3, vx0, vld1q_s8(w3 + c)), vx1, vld1q_s8(w3 + c + 16));
      }
      int32_t d0 = vaddvq_s32(a0), d1 = vaddvq_s32(a1), d2 = vaddvq_s32(a2), d3 = vaddvq_s32(a3);
      for (; c < C; ++c) {
        int32_t xv = xm[c];
        d0 += w0[c] * xv; d1 += w1[c] * xv; d2 += w2[c] * xv; d3 += w3[c] * xv;
      }
      ym[r + 0] = static_cast<float>(d0) * (xs * Fp16ToFp32(w.scale_fp16[r + 0]));
      ym[r + 1] = static_cast<float>(d1) * (xs * Fp16ToFp32(w.scale_fp16[r + 1]));
      ym[r + 2] = static_cast<float>(d2) * (xs * Fp16ToFp32(w.scale_fp16[r + 2]));
      ym[r + 3] = static_cast<float>(d3) * (xs * Fp16ToFp32(w.scale_fp16[r + 3]));
    }
    for (; r < R; ++r) {
      ym[r] = static_cast<float>(DotI8DotProd(xm, w.q + r * C, C)) *
              (xs * Fp16ToFp32(w.scale_fp16[r]));
    }
  }
}
#endif

void QLinearBatch(const Lm3QuantMatrix& w,
                  const float* x,  // [M, C]
                  size_t M,
                  int8_t* x_q_scratch,
                  float* x_s_scratch,
                  float* y_out) {  // [M, R]
  const size_t C = w.cols;
  for (size_t m = 0; m < M; ++m) {
    QuantizeRowInt8(x + m * C, C, x_q_scratch + m * C, &x_s_scratch[m]);
  }
#if defined(__aarch64__) && defined(__ARM_NEON)
  static const bool kHasDotProd =
      (Lm3Model::DetectBestKernelBackend() == KernelBackend::kNeonDotProd);
  if (kHasDotProd) {
    QLinearBatchDotProd(w, x_q_scratch, x_s_scratch, M, y_out);
    return;
  }
#endif
  const size_t R = w.rows;
  for (size_t m = 0; m < M; ++m) {
    const int8_t* xm = x_q_scratch + m * C;
    const float xs = x_s_scratch[m];
    float* ym = y_out + m * R;
    for (size_t r = 0; r < R; ++r) {
      const int8_t* wr = w.q + r * C;
      int32_t acc = 0;
      for (size_t c = 0; c < C; ++c) {
        acc += static_cast<int32_t>(xm[c]) * static_cast<int32_t>(wr[c]);
      }
      ym[r] = static_cast<float>(acc) * (xs * Fp16ToFp32(w.scale_fp16[r]));
    }
  }
}

uint64_t HashTokenSequence(const uint32_t* ids, size_t n) {
  uint64_t h = 0x52494D454C4D3033ULL;
  for (size_t i = 0; i < n; ++i) {
    h = SplitMix64(h ^ (static_cast<uint64_t>(ids[i]) + 0x9E3779B97F4A7C15ULL));
  }
  return h == 0 ? 1ULL : h;
}

}  // namespace

Lm3Model::~Lm3Model() {
  Unload();
}

bool Lm3Model::HasLm3Magic(const rime::path& model_path) {
  if (model_path.empty())
    return false;
  std::ifstream ifs(model_path, std::ios::binary);
  if (!ifs.is_open())
    return false;
  char magic[8]{};
  ifs.read(magic, 8);
  return ifs.gcount() == 8 && std::memcmp(magic, kLmModelMagicV3, 8) == 0;
}

bool Lm3Model::Load(const rime::path& model_path) {
  Unload();
  if (model_path.empty())
    return false;

  auto mf = rime::New<ReadOnlyModelFile>(model_path);
  if (!mf || !mf->Open() || mf->size() < sizeof(Lm3ModelHeader)) {
    return false;
  }

  const uint8_t* base = mf->data();
  const size_t total_size = mf->size();
  Lm3ModelHeader hdr{};
  std::memcpy(&hdr, base, sizeof(Lm3ModelHeader));

  if (std::memcmp(hdr.magic, kLmModelMagicV3, 8) != 0 ||
      hdr.version != kLmModelVersionV3 ||
      hdr.endian != kLmModelEndian) {
    return false;
  }
  if (hdr.vocab_size < 16 || hdr.vocab_size > kLm3MaxVocabSize ||
      hdr.embed_dim == 0 || hdr.embed_dim > 256 ||
      hdr.ple_dim > 256 ||
      hdr.d_model == 0 || hdr.d_model > 1024 ||
      hdr.num_layers == 0 || hdr.num_layers > kLm3MaxLayers ||
      hdr.tier1_layers == 0 || hdr.tier1_layers > hdr.num_layers ||
      hdr.n_heads == 0 || hdr.n_kv_heads == 0 ||
      (hdr.d_model % hdr.n_heads) != 0 ||
      ((hdr.d_model / hdr.n_heads) % 2) != 0 ||
      (hdr.n_heads % hdr.n_kv_heads) != 0 ||
      hdr.d_ff_shared == 0 || hdr.d_ff_shared > 4096 ||
      hdr.num_experts == 0 || hdr.num_experts > kLm3MaxExperts ||
      hdr.d_ff_expert == 0 || hdr.d_ff_expert > 4096 ||
      hdr.span_layers > kLm3MaxSpanLayers ||
      hdr.d_span > 512) {
    return false;
  }
  if (hdr.pad_id >= hdr.vocab_size ||
      hdr.bos_id >= hdr.vocab_size ||
      hdr.eos_id >= hdr.vocab_size ||
      hdr.unk_id >= hdr.vocab_size ||
      hdr.comma_id >= hdr.vocab_size ||
      hdr.assoc_scan_vocab_size > hdr.vocab_size) {
    return false;
  }
  if ((hdr.flags & kLm3FlagHasSpanLookahead) &&
      (hdr.span_layers == 0 || hdr.d_span < 8 || (hdr.d_span % 8) != 0)) {
    return false;
  }

  if (hdr.total_file_size != 0 &&
      hdr.total_file_size != static_cast<uint64_t>(total_size)) {
    return false;
  }

  // Verify IEEE CRC32 checksum over [256 .. total_size)
  const uint32_t crc = Crc32Ieee(base + sizeof(Lm3ModelHeader),
                                 total_size - sizeof(Lm3ModelHeader));
  if (crc != hdr.file_crc32) {
    return false;
  }

  auto advance_aligned = [&](size_t* cur, size_t bytes, size_t* out_off) -> bool {
    if (*cur > total_size - 63u)
      return false;
    const size_t aligned = Align64(*cur);
    if (aligned > total_size || bytes > total_size - aligned)
      return false;
    const size_t end = aligned + bytes;
    if (end > total_size)
      return false;
    *out_off = aligned;
    *cur = (end <= total_size - 63u) ? Align64(end) : end;
    return true;
  };

  auto read_f32 = [&](size_t* cur, size_t cnt) -> const float* {
    if (cnt > total_size / sizeof(float))
      return nullptr;
    size_t off = 0;
    if (!advance_aligned(cur, cnt * sizeof(float), &off))
      return nullptr;
    return reinterpret_cast<const float*>(base + off);
  };

  auto read_qmat = [&](size_t* cur, uint32_t rows, uint32_t cols, Lm3QuantMatrix* out) -> bool {
    const size_t q_bytes = static_cast<size_t>(rows) * cols;
    size_t q_off = 0;
    if (!advance_aligned(cur, q_bytes, &q_off))
      return false;
    out->q = reinterpret_cast<const int8_t*>(base + q_off);
    const size_t s_bytes = static_cast<size_t>(rows) * sizeof(uint16_t);
    size_t s_off = 0;
    if (!advance_aligned(cur, s_bytes, &s_off))
      return false;
    out->scale_fp16 = reinterpret_cast<const uint16_t*>(base + s_off);
    out->rows = rows;
    out->cols = cols;
    return true;
  };

  const uint32_t D = hdr.d_model;
  const uint32_t E = hdr.embed_dim;
  const uint32_t D_ple = hdr.ple_dim;
  const uint32_t kv_dim = hdr.n_kv_heads * (D / hdr.n_heads);

  auto read_layer = [&](size_t* cur, LayerWeights* lw) -> bool {
    lw->norm1_w = read_f32(cur, D);
    if (!lw->norm1_w) return false;
    if (!read_qmat(cur, D, D, &lw->wq)) return false;
    if (!read_qmat(cur, kv_dim, D, &lw->wk)) return false;
    if (!read_qmat(cur, kv_dim, D, &lw->wv)) return false;
    if (!read_qmat(cur, D, D, &lw->wo)) return false;
    lw->norm2_w = read_f32(cur, D);
    if (!lw->norm2_w) return false;
    if (!read_qmat(cur, hdr.d_ff_shared, D, &lw->w_gate_shared)) return false;
    if (!read_qmat(cur, hdr.d_ff_shared, D, &lw->w_up_shared)) return false;
    if (!read_qmat(cur, D, hdr.d_ff_shared, &lw->w_down_shared)) return false;
    lw->router_w = read_f32(cur, static_cast<size_t>(hdr.num_experts) * D);
    if (!lw->router_w) return false;
    for (uint32_t e = 0; e < hdr.num_experts; ++e) {
      if (!read_qmat(cur, hdr.d_ff_expert, D, &lw->w_gate_exp[e])) return false;
      if (!read_qmat(cur, hdr.d_ff_expert, D, &lw->w_up_exp[e])) return false;
      if (!read_qmat(cur, D, hdr.d_ff_expert, &lw->w_down_exp[e])) return false;
    }
    return true;
  };

  // 1. Trie
  if (hdr.trie_offset > total_size ||
      hdr.trie_size > total_size - hdr.trie_offset) {
    return false;
  }
  try {
    vocab_trie_.map(base + hdr.trie_offset, static_cast<size_t>(hdr.trie_size));
  } catch (...) {
    return false;
  }
  if (vocab_trie_.num_keys() != hdr.vocab_size) {
    return false;
  }

  // 2. Hot Backbone
  if (hdr.hot_backbone_offset > total_size ||
      hdr.hot_backbone_bytes > total_size - hdr.hot_backbone_offset ||
      hdr.tier2_backbone_offset > total_size ||
      hdr.vocab_stats_offset > total_size ||
      hdr.vocab_matrix_offset > total_size ||
      hdr.ple_matrix_offset > total_size) {
    return false;
  }
  size_t cur = static_cast<size_t>(hdr.hot_backbone_offset);
  if (!read_qmat(&cur, D, E + D_ple, &w_in_)) return false;
  for (uint32_t l = 0; l < hdr.tier1_layers; ++l) {
    if (!read_layer(&cur, &layers_[l])) return false;
  }
  norm_exit1_w_ = read_f32(&cur, D);
  if (!norm_exit1_w_ || !read_qmat(&cur, E, D, &w_out1_)) return false;
  u_norm1_w_ = read_f32(&cur, E);
  if (!u_norm1_w_) return false;

  if (hdr.flags & kLm3FlagHasSpanLookahead) {
    const uint32_t Ds = hdr.d_span;
    const uint32_t Fs = 2u * Ds;
    if (!read_qmat(&cur, Ds, E, &w_span_in_)) return false;
    for (uint32_t sl = 0; sl < hdr.span_layers; ++sl) {
      auto& sw = span_layers_[sl];
      sw.norm1_w = read_f32(&cur, Ds);
      if (!sw.norm1_w) return false;
      if (!read_qmat(&cur, Ds, Ds, &sw.wq) || !read_qmat(&cur, Ds, Ds, &sw.wk) ||
          !read_qmat(&cur, Ds, Ds, &sw.wv) || !read_qmat(&cur, Ds, Ds, &sw.wo)) {
        return false;
      }
      sw.norm2_w = read_f32(&cur, Ds);
      if (!sw.norm2_w) return false;
      if (!read_qmat(&cur, Fs, Ds, &sw.w_gate) || !read_qmat(&cur, Fs, Ds, &sw.w_up) ||
          !read_qmat(&cur, Ds, Fs, &sw.w_down)) {
        return false;
      }
    }
    span_norm_out_w_ = read_f32(&cur, Ds);
    if (!span_norm_out_w_ || !read_qmat(&cur, E, Ds, &w_span_out_)) return false;
    u_span_norm_w_ = read_f32(&cur, E);
    if (!u_span_norm_w_) return false;
  }
  if (cur - static_cast<size_t>(hdr.hot_backbone_offset) != static_cast<size_t>(hdr.hot_backbone_bytes)) {
    return false;
  }

  // 3. Tier-2 Refinement Backbone
  cur = static_cast<size_t>(hdr.tier2_backbone_offset);
  for (uint32_t l = hdr.tier1_layers; l < hdr.num_layers; ++l) {
    if (!read_layer(&cur, &layers_[l])) return false;
  }
  norm_exit2_w_ = read_f32(&cur, D);
  if (!norm_exit2_w_ || !read_qmat(&cur, E, D, &w_out2_)) return false;
  u_norm2_w_ = read_f32(&cur, E);
  if (!u_norm2_w_) return false;

  // 4. Vocab stats
  const size_t V = hdr.vocab_size;
  cur = static_cast<size_t>(hdr.vocab_stats_offset);
  size_t stats_off = 0;
  if (!advance_aligned(&cur, V * sizeof(uint16_t), &stats_off)) return false;
  vocab_bias_fp16_ = reinterpret_cast<const uint16_t*>(base + stats_off);
  if (!advance_aligned(&cur, V * sizeof(uint16_t), &stats_off)) return false;
  unigram_logp_fp16_ = reinterpret_cast<const uint16_t*>(base + stats_off);
  if (!advance_aligned(&cur, V * sizeof(uint16_t), &stats_off)) return false;
  assoc_utility_fp16_ = reinterpret_cast<const uint16_t*>(base + stats_off);
  if (!advance_aligned(&cur, V, &stats_off)) return false;
  assoc_flags_ = base + stats_off;

  // 5 & 6. Vocab & PLE matrices
  cur = static_cast<size_t>(hdr.vocab_matrix_offset);
  if (!read_qmat(&cur, hdr.vocab_size, E, &vocab_mat_)) return false;
  cur = static_cast<size_t>(hdr.ple_matrix_offset);
  if (!read_qmat(&cur, hdr.vocab_size, D_ple, &ple_mat_)) return false;

  // 7. Embedded S2T / T2S
  trad_bmp_bits_.fill(0ULL);
  if ((hdr.flags & kLm3FlagHasS2tTable) && hdr.s2t_offset > 0) {
    if (hdr.s2t_offset > total_size)
      return false;
    cur = static_cast<size_t>(hdr.s2t_offset);
    size_t s2t_hdr_off = 0;
    if (!advance_aligned(&cur, 8u, &s2t_hdr_off))
      return false;
    uint16_t counts[4]{};
    std::memcpy(counts, base + s2t_hdr_off, 8u);
    const uint16_t n_s2t = counts[0];
    const uint16_t n_t2s = counts[1];
    const uint16_t n_phr = counts[2];
    const LmCharMapPair* s2t_ptr = nullptr;
    const LmCharMapPair* t2s_ptr = nullptr;
    const LmS2tPhraseEntry* phr_ptr = nullptr;
    size_t tbl_off = 0;
    if (!advance_aligned(&cur,
                         static_cast<size_t>(n_s2t) * sizeof(LmCharMapPair),
                         &tbl_off)) {
      return false;
    }
    if (n_s2t > 0) {
      s2t_ptr = reinterpret_cast<const LmCharMapPair*>(base + tbl_off);
    }
    if (!advance_aligned(&cur,
                         static_cast<size_t>(n_t2s) * sizeof(LmCharMapPair),
                         &tbl_off)) {
      return false;
    }
    if (n_t2s > 0) {
      t2s_ptr = reinterpret_cast<const LmCharMapPair*>(base + tbl_off);
    }
    if (n_phr > 0) {
      if (!advance_aligned(
              &cur, static_cast<size_t>(n_phr) * sizeof(LmS2tPhraseEntry),
              &tbl_off)) {
        return false;
      }
      phr_ptr = reinterpret_cast<const LmS2tPhraseEntry*>(base + tbl_off);
    }
    s2t_pair_count_ = n_s2t;
    t2s_pair_count_ = n_t2s;
    s2t_phrase_count_ = n_phr;
    s2t_pairs_ = s2t_ptr;
    t2s_pairs_ = t2s_ptr;
    s2t_phrases_ = phr_ptr;
    for (uint16_t k = 0; k < t2s_pair_count_; ++k) {
      const uint16_t tc = t2s_pairs_[k].src_bmp;
      const uint16_t sc = t2s_pairs_[k].dst_bmp;
      if (tc != sc) {
        trad_bmp_bits_[tc >> 6] |= (1ULL << (tc & 63u));
      }
    }
  }

  // 10. Ranker weights
  if (hdr.ranker_weights_offset > 0) {
    if (hdr.ranker_weights_offset > total_size ||
        sizeof(Lm3RankerWeights) >
            total_size - static_cast<size_t>(hdr.ranker_weights_offset)) {
      return false;
    }
    std::memcpy(&ranker_weights_,
                base + static_cast<size_t>(hdr.ranker_weights_offset),
                sizeof(Lm3RankerWeights));
  } else {
    ranker_weights_ = Lm3RankerWeights{1.35f, 0.85f, 0.42f, 0.22f, 1.85f, 1.60f, 1.0f, 1.25f, 1.75f, 0.14f, {}};
  }

  hdr_ = hdr;
  file_ = std::move(mf);
  model_path_ = model_path;
  PrecomputeRopeTables();

  // Default Hybrid Tier Policy:
  // - iOS: Tier-1 for keystroke-by-keystroke compose (<2.5ms), Tier-2 for post-commit 0-key association & 1-key prefix collapse (~1.8ms, 0B extra dirty RAM).
  // - macOS / Android / Desktop: Tier-2 for both compose and predict.
#if defined(__APPLE__) && TARGET_OS_IPHONE
  prefer_tier2_compose_ = false;
  prefer_tier2_predict_ = true;
#if defined(RIME_LM3_HAS_OS_PROC)
  const size_t avail_mem = os_proc_available_memory();
  if (avail_mem > 0 && avail_mem < (16ULL << 20)) {
    prefer_tier2_predict_ = false;
  }
#endif
#else
  prefer_tier2_compose_ = true;
  prefer_tier2_predict_ = true;
#endif
  if (const char* env_tier = std::getenv("RIME_LM3_FORCE_TIER")) {
    if (env_tier[0] == '1') {
      prefer_tier2_compose_ = false;
      prefer_tier2_predict_ = false;
    } else if (env_tier[0] == '2') {
      prefer_tier2_compose_ = true;
      prefer_tier2_predict_ = true;
    } else if (env_tier[0] == 'h' || env_tier[0] == 'H') {
      prefer_tier2_compose_ = false;
      prefer_tier2_predict_ = true;
    }
  }

  loaded_ = true;
  return true;
}

void Lm3Model::Unload() {
  TrimArena();
  vocab_trie_.clear();
  file_.reset();
  model_path_.clear();
  hdr_ = Lm3ModelHeader{};
  s2t_pairs_ = nullptr;
  t2s_pairs_ = nullptr;
  s2t_phrases_ = nullptr;
  s2t_pair_count_ = 0;
  t2s_pair_count_ = 0;
  s2t_phrase_count_ = 0;
  loaded_ = false;
}

void Lm3Model::PrecomputeRopeTables() {
  const size_t dh = hdr_.d_model / hdr_.n_heads;
  const size_t half = dh / 2;
  rope_cos_.resize(256 * half);
  rope_sin_.resize(256 * half);
  for (size_t t = 0; t < 256; ++t) {
    for (size_t k = 0; k < half; ++k) {
      const float freq = 1.0f / std::pow(hdr_.rope_theta, static_cast<float>(2 * k) / static_cast<float>(dh));
      const float ang = static_cast<float>(t) * freq;
      rope_cos_[t * half + k] = std::cos(ang);
      rope_sin_[t * half + k] = std::sin(ang);
    }
  }
  if (hdr_.d_span >= 8u && (hdr_.d_span % 8u) == 0u) {
    const size_t sdh = hdr_.d_span / 4u;
    const size_t shalf = sdh / 2u;
    span_rope_cos_.resize(128 * shalf);
    span_rope_sin_.resize(128 * shalf);
    for (size_t t = 0; t < 128; ++t) {
      for (size_t k = 0; k < shalf; ++k) {
        const float freq = 1.0f / std::pow(hdr_.rope_theta, static_cast<float>(2 * k) / static_cast<float>(sdh));
        const float ang = static_cast<float>(t) * freq;
        span_rope_cos_[t * shalf + k] = std::cos(ang);
        span_rope_sin_[t * shalf + k] = std::sin(ang);
      }
    }
  }
}

void Lm3Model::ApplyRopeInPlace(float* x, size_t n_heads, size_t pos) const {
  const size_t dh = hdr_.d_model / hdr_.n_heads;
  const size_t half = dh / 2;
  const size_t clamped_pos = std::min<size_t>(pos, 255u);
  const float* c = rope_cos_.data() + clamped_pos * half;
  const float* s = rope_sin_.data() + clamped_pos * half;
  for (size_t h = 0; h < n_heads; ++h) {
    float* v = x + h * dh;
    for (size_t k = 0; k < half; ++k) {
      const float x0 = v[2 * k];
      const float x1 = v[2 * k + 1];
      v[2 * k] = x0 * c[k] - x1 * s[k];
      v[2 * k + 1] = x0 * s[k] + x1 * c[k];
    }
  }
}

bool Lm3Model::EnsureArenaAllocated() {
  if (!loaded_)
    return false;
  if (arena_base_ != nullptr)
    return true;

#if defined(RIME_LM3_HAS_OS_PROC)
  // Respect iOS Jetsam headroom dynamically via os_proc_available_memory()!
  const size_t avail = os_proc_available_memory();
  if (avail > 0 && avail < (14u << 20)) {
    kv_slot_count_ = 8;
    kv_seq_cap_ = 48;
  } else {
    kv_slot_count_ = 28;
    kv_seq_cap_ = 48;
  }
#else
  kv_slot_count_ = 28;
  kv_seq_cap_ = 48;
#endif

  const size_t D = hdr_.d_model;
  const size_t E = hdr_.embed_dim;
  const size_t D_ple = hdr_.ple_dim;
  const size_t in_dim = E + D_ple;
  const size_t Ds = hdr_.d_span;
  const size_t Fs = 2u * Ds;
  const size_t kv_dim = hdr_.n_kv_heads * (hdr_.d_model / hdr_.n_heads);
  const size_t max_ff = std::max<size_t>(hdr_.d_ff_shared, hdr_.d_ff_expert);
  const size_t max_cols = std::max<size_t>(hdr_.d_model, max_ff);
  kv_layer_bytes_ = Align64(kv_seq_cap_ * kv_dim * sizeof(uint16_t));
  kv_slot_stride_ = Align64(sizeof(ContextKvSlot) + 2u * hdr_.num_layers * kv_layer_bytes_);

  // 1. scratch_base_: shared across temporally disjoint phases (RunLayerBatch, pre/post projections,
  //    and EncodeBidirectionalSpans) so ZERO large buffers ever touch the thread stack (iOS Thread 0 = 1008KB).
  const size_t per_node_floats = 4u * D + 2u * kv_dim + 2u * max_ff + 4u;
  const size_t run_layer_need =
      kLm3MaxTreeNodes * (per_node_floats * sizeof(float) + max_cols) + 4096u;
  const size_t pre_in_need =
      Align64(kLm3MaxTreeNodes * in_dim * sizeof(float)) +
      Align64(kLm3MaxTreeNodes * in_dim) +
      Align64(kLm3MaxTreeNodes * sizeof(float)) + 256u;
  const size_t post_exit_need =
      Align64(kLm3MaxTreeNodes * D * sizeof(float)) +
      Align64(kLm3MaxTreeNodes * E * sizeof(float)) +
      Align64(E * sizeof(float)) +
      Align64(kLm3MaxTreeNodes * D) +
      Align64(kLm3MaxTreeNodes * sizeof(float)) + 256u;
  const size_t span_max_qcols = std::max<size_t>(std::max<size_t>(E, Ds), Fs);
  const size_t span_need =
      Align64(32u * E * sizeof(float)) +
      6u * Align64(32u * Ds * sizeof(float)) +
      Align64(32u * std::max<size_t>(Ds, E) * sizeof(float)) +
      2u * Align64(32u * Fs * sizeof(float)) +
      3u * Align64(std::max<size_t>(Ds, 1u) * sizeof(float)) +
      Align64(32u * std::max<size_t>(span_max_qcols, 1u)) +
      Align64(32u * sizeof(float)) + 512u;
  scratch_bytes_ = Align64(
      std::max(std::max(run_layer_need, pre_in_need),
               std::max(post_exit_need, span_need)));

  // 2. caller_scratch_base_: strictly disjoint from scratch_base_ so x_seq (in EnsureContextKv)
  //    and x_tree + sub_u_q + sub_u_s (in ScoreTokenTree after EnsureContextKv returns) persist across RunLayerBatch.
  caller_scratch_bytes_ = Align64(
      Align64(kLm3MaxTreeNodes * D * sizeof(float)) +
      Align64(kLm3MaxTreeNodes * E) +
      Align64(kLm3MaxTreeNodes * sizeof(float)) + 256u);

  const size_t total = Align64(
      kv_slot_count_ * kv_slot_stride_ + scratch_bytes_ + caller_scratch_bytes_);
  constexpr size_t kMaxLm3DirtyArenaBytes = 16u << 20;  // 16 MB Jetsam safety cap
  if (total == 0u || total > kMaxLm3DirtyArenaBytes) {
    return false;
  }

#if defined(_WIN32)
  void* ptr = _aligned_malloc(total, 4096);
  if (!ptr) return false;
  std::memset(ptr, 0, total);
#else
  void* ptr = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  if (ptr == MAP_FAILED) return false;
#endif
  arena_base_ = static_cast<uint8_t*>(ptr);
  arena_bytes_ = total;
  scratch_base_ = arena_base_ + kv_slot_count_ * kv_slot_stride_;
  caller_scratch_base_ = scratch_base_ + scratch_bytes_;
  return true;
}

void Lm3Model::TrimArena() {
  if (!arena_base_)
    return;
#if defined(_WIN32)
  _aligned_free(arena_base_);
#else
  munmap(arena_base_, arena_bytes_);
#endif
  arena_base_ = nullptr;
  arena_bytes_ = 0;
  scratch_base_ = nullptr;
  scratch_bytes_ = 0;
  caller_scratch_base_ = nullptr;
  caller_scratch_bytes_ = 0;
}

uint16_t* Lm3Model::SlotK(ContextKvSlot* slot, size_t layer) const {
  uint8_t* p = reinterpret_cast<uint8_t*>(slot) + Align64(sizeof(ContextKvSlot));
  return reinterpret_cast<uint16_t*>(p + (2u * layer) * kv_layer_bytes_);
}
uint16_t* Lm3Model::SlotV(ContextKvSlot* slot, size_t layer) const {
  uint8_t* p = reinterpret_cast<uint8_t*>(slot) + Align64(sizeof(ContextKvSlot));
  return reinterpret_cast<uint16_t*>(p + (2u * layer + 1u) * kv_layer_bytes_);
}
const uint16_t* Lm3Model::SlotK(const ContextKvSlot* slot, size_t layer) const {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(slot) + Align64(sizeof(ContextKvSlot));
  return reinterpret_cast<const uint16_t*>(p + (2u * layer) * kv_layer_bytes_);
}
const uint16_t* Lm3Model::SlotV(const ContextKvSlot* slot, size_t layer) const {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(slot) + Align64(sizeof(ContextKvSlot));
  return reinterpret_cast<const uint16_t*>(p + (2u * layer + 1u) * kv_layer_bytes_);
}

KernelBackend Lm3Model::DetectBestKernelBackend() {
#if defined(__aarch64__) && defined(__ARM_NEON)
#if defined(__APPLE__)
  int has_dotprod = 0;
  size_t sz = sizeof(has_dotprod);
  if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &has_dotprod, &sz, nullptr,
                   0) == 0 &&
      has_dotprod == 1) {
    return KernelBackend::kNeonDotProd;
  }
  return KernelBackend::kNeonBaseline;
#elif defined(__linux__)
  unsigned long hwcap = getauxval(AT_HWCAP);
  constexpr unsigned long kHwcapAsimddp = 1UL << 20;
  if ((hwcap & kHwcapAsimddp) != 0) {
    return KernelBackend::kNeonDotProd;
  }
  return KernelBackend::kNeonBaseline;
#else
  return KernelBackend::kNeonBaseline;
#endif
#else
  return KernelBackend::kScalar;
#endif
}

Lm3Model::HotPrefetchHandle Lm3Model::MakeHotPrefetchHandle() const {
  HotPrefetchHandle h{};
  if (!loaded_ || !file_)
    return h;
  h.file_pin = file_;
  h.base = file_->data();
  h.file_size = file_->size();
  h.ranges[0] = {0u, static_cast<size_t>(hdr_.hot_backbone_offset + hdr_.hot_backbone_bytes)};
  h.ranges[1] = {static_cast<size_t>(hdr_.vocab_stats_offset),
                 static_cast<size_t>(hdr_.vocab_matrix_offset)};
  h.range_count = 2;
  return h;
}

void Lm3Model::ExecuteHotPrefetch(const HotPrefetchHandle& handle,
                                  const std::atomic<uint64_t>* cancel_epoch,
                                  uint64_t expected_epoch) {
  if (!handle.valid())
    return;
  constexpr size_t kPrefetchChunkBytes = 2u * 1024u * 1024u;
#if defined(_WIN32)
  struct Win32MemRange {
    PVOID VirtualAddress;
    SIZE_T NumberOfBytes;
  };
  using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, Win32MemRange*, ULONG);
  static PrefetchFn s_prefetch_fn = []() -> PrefetchFn {
    HMODULE kernel32 = ::GetModuleHandleW(L"kernel32.dll");
    if (!kernel32)
      return nullptr;
    return reinterpret_cast<PrefetchFn>(
        ::GetProcAddress(kernel32, "PrefetchVirtualMemory"));
  }();
  if (!s_prefetch_fn)
    return;
#endif
  for (size_t i = 0; i < handle.range_count; ++i) {
    size_t off = handle.ranges[i].first;
    const size_t end = std::min(handle.ranges[i].second, handle.file_size);
    while (off < end) {
      if (cancel_epoch &&
          cancel_epoch->load(std::memory_order_acquire) != expected_epoch) {
        return;
      }
      const size_t chunk = std::min(kPrefetchChunkBytes, end - off);
#if defined(_WIN32)
      Win32MemRange entry{
          const_cast<uint8_t*>(handle.base + off),
          static_cast<SIZE_T>(chunk),
      };
      (void)s_prefetch_fn(::GetCurrentProcess(), 1, &entry, 0);
#else
      (void)::madvise(const_cast<uint8_t*>(handle.base + off), chunk,
                      MADV_WILLNEED);
#endif
      off += chunk;
    }
  }
}

// ============================================================================
// Embedded S2T / T2S Conversion
// ============================================================================

namespace {
uint16_t MapBmpChar(const LmCharMapPair* pairs, uint16_t cnt, uint16_t cp) {
  int lo = 0, hi = static_cast<int>(cnt) - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) >> 1;
    if (pairs[mid].src_bmp == cp) return pairs[mid].dst_bmp;
    if (pairs[mid].src_bmp < cp) lo = mid + 1;
    else hi = mid - 1;
  }
  return cp;
}

int CompareBmp4(const uint16_t a[4], const uint16_t b[4]) {
  for (int i = 0; i < 4; ++i) {
    if (a[i] != b[i]) {
      return (a[i] < b[i]) ? -1 : 1;
    }
  }
  return 0;
}

const LmS2tPhraseEntry* LookupS2tPhrase(const LmS2tPhraseEntry* phrases,
                                        uint16_t cnt,
                                        const uint16_t key[4]) {
  int lo = 0, hi = static_cast<int>(cnt) - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) >> 1;
    const int cmp = CompareBmp4(phrases[mid].src_bmp, key);
    if (cmp == 0) return &phrases[mid];
    if (cmp < 0) lo = mid + 1;
    else hi = mid - 1;
  }
  return nullptr;
}
}  // namespace

std::string_view Lm3Model::ConvertT2SToBuffer(std::string_view input,
                                              char* out_buf,
                                              size_t out_cap) const {
  if (input.empty() || t2s_pair_count_ == 0 || out_cap == 0)
    return input;
  size_t pos = 0, out_len = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(input, &pos, &cp)) {
    if (cp <= 0xFFFFu) {
      cp = MapBmpChar(t2s_pairs_, t2s_pair_count_, static_cast<uint16_t>(cp));
    }
    char tmp[4];
    const size_t n = EncodeUtf8ToBuffer(cp, tmp, sizeof(tmp));
    if (out_len + n > out_cap) return input;
    std::memcpy(out_buf + out_len, tmp, n);
    out_len += n;
  }
  return std::string_view(out_buf, out_len);
}

std::string_view Lm3Model::ConvertS2TToBuffer(std::string_view input,
                                              char* out_buf,
                                              size_t out_cap) const {
  if (input.empty() || (s2t_pair_count_ == 0 && s2t_phrase_count_ == 0) ||
      out_cap == 0) {
    return input;
  }
  size_t pos = 0, out_len = 0;
  while (pos < input.size()) {
    if (s2t_phrases_ != nullptr && s2t_phrase_count_ > 0) {
      uint32_t la_cps[4]{};
      size_t la_ends[4]{};
      size_t la_cnt = 0;
      size_t scan = pos;
      while (la_cnt < 4 && scan < input.size()) {
        uint32_t next_cp = 0;
        if (!DecodeNextUtf8(input, &scan, &next_cp) || next_cp > 0xFFFFu) {
          break;
        }
        la_cps[la_cnt] = next_cp;
        la_ends[la_cnt] = scan;
        ++la_cnt;
      }
      bool matched_phrase = false;
      for (size_t plen = la_cnt; plen >= 2; --plen) {
        uint16_t key[4]{0, 0, 0, 0};
        for (size_t k = 0; k < plen; ++k) {
          key[k] = static_cast<uint16_t>(la_cps[k]);
        }
        if (const auto* hit =
                LookupS2tPhrase(s2t_phrases_, s2t_phrase_count_, key)) {
          for (size_t k = 0; k < plen; ++k) {
            char tmp[4];
            const size_t n = EncodeUtf8ToBuffer(hit->dst_bmp[k], tmp, sizeof(tmp));
            if (out_len + n > out_cap) return input;
            std::memcpy(out_buf + out_len, tmp, n);
            out_len += n;
          }
          pos = la_ends[plen - 1];
          matched_phrase = true;
          break;
        }
      }
      if (matched_phrase) {
        continue;
      }
    }

    uint32_t cp = 0;
    if (!DecodeNextUtf8(input, &pos, &cp)) {
      break;
    }
    if (cp <= 0xFFFFu && s2t_pair_count_ > 0) {
      cp = MapBmpChar(s2t_pairs_, s2t_pair_count_, static_cast<uint16_t>(cp));
    }
    char tmp[4];
    const size_t n = EncodeUtf8ToBuffer(cp, tmp, sizeof(tmp));
    if (out_len + n > out_cap) return input;
    std::memcpy(out_buf + out_len, tmp, n);
    out_len += n;
  }
  return std::string_view(out_buf, out_len);
}

std::string Lm3Model::ConvertT2S(std::string_view input) const {
  std::string buf(input.size() + 16, '\0');
  auto sv = ConvertT2SToBuffer(input, buf.data(), buf.size());
  return std::string(sv);
}

std::string Lm3Model::ConvertS2T(std::string_view input) const {
  std::string buf(input.size() + 16, '\0');
  auto sv = ConvertS2TToBuffer(input, buf.data(), buf.size());
  return std::string(sv);
}

bool Lm3Model::LooksTraditional(std::string_view input) const {
  size_t pos = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(input, &pos, &cp)) {
    if (cp <= 0xFFFFu && (trad_bmp_bits_[cp >> 6] & (1ULL << (cp & 63u))))
      return true;
  }
  return false;
}

bool Lm3Model::LooksSimplifiedOnly(std::string_view input) const {
  if (s2t_pair_count_ == 0) return false;
  size_t pos = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(input, &pos, &cp)) {
    if (cp <= 0xFFFFu) {
      uint16_t u16 = static_cast<uint16_t>(cp);
      if (!(trad_bmp_bits_[u16 >> 6] & (1ULL << (u16 & 63u))) &&
          MapBmpChar(s2t_pairs_, s2t_pair_count_, u16) != u16) {
        return true;
      }
    }
  }
  return false;
}

size_t Lm3Model::CountTraditionalChars(std::string_view input) const {
  size_t pos = 0;
  uint32_t cp = 0;
  size_t cnt = 0;
  while (DecodeNextUtf8(input, &pos, &cp)) {
    if (cp <= 0xFFFFu && (trad_bmp_bits_[cp >> 6] & (1ULL << (cp & 63u)))) {
      ++cnt;
    }
  }
  return cnt;
}

// ============================================================================
// Viterbi Max-Likelihood Unigram Tokenizer (Cures all FMM boundary bugs!)
// ============================================================================

bool Lm3Model::LookupTokenId(std::string_view token, uint32_t* out_id) const {
  if (!loaded_ || token.empty())
    return false;
  marisa::Agent ag;
  ag.set_query(token.data(), token.size());
  if (!vocab_trie_.lookup(ag))
    return false;
  const uint32_t id = static_cast<uint32_t>(ag.key().id());
  if (id >= hdr_.vocab_size)
    return false;
  if (out_id) *out_id = id;
  return true;
}

std::string Lm3Model::GetTokenString(uint32_t token_id) {
  if (!loaded_ || token_id >= hdr_.vocab_size)
    return {};
  marisa::Agent ag;
  ag.set_query(static_cast<size_t>(token_id));
  vocab_trie_.reverse_lookup(ag);
  return std::string(ag.key().ptr(), ag.key().length());
}

float Lm3Model::UnigramById(uint32_t vid) const {
  if (!loaded_ || vid >= hdr_.vocab_size || !unigram_logp_fp16_)
    return -14.0f;
  return Fp16ToFp32(unigram_logp_fp16_[vid]);
}

float Lm3Model::AssocUtilityById(uint32_t vid) const {
  if (!loaded_ || vid >= hdr_.vocab_size || !assoc_utility_fp16_)
    return 0.0f;
  return Fp16ToFp32(assoc_utility_fp16_[vid]);
}

uint8_t Lm3Model::AssocFlagsById(uint32_t vid) const {
  if (!loaded_ || vid >= hdr_.vocab_size || !assoc_flags_)
    return 0u;
  return assoc_flags_[vid];
}

size_t Lm3Model::TokenizeViterbi(std::string_view text,
                                 uint32_t* out_ids,
                                 size_t max_tokens,
                                 bool keep_tail) const {
  if (!loaded_ || text.empty() || !out_ids || max_tokens == 0)
    return 0;

  // Locate UTF-8 character byte offsets [0..N_chars]
  uint16_t char_off[256];
  size_t n_chars = 0;
  size_t pos = 0;
  uint32_t cp = 0;
  while (pos < text.size() && n_chars < 254) {
    char_off[n_chars++] = static_cast<uint16_t>(pos);
    if (!DecodeNextUtf8(text, &pos, &cp)) break;
  }
  char_off[n_chars] = static_cast<uint16_t>(pos);
  if (n_chars == 0)
    return 0;

  float dp_sc[256];
  uint16_t dp_prev[256];
  int32_t dp_tid[256];
  for (size_t i = 0; i <= n_chars; ++i) {
    dp_sc[i] = -1e18f;
    dp_prev[i] = 0;
    dp_tid[i] = static_cast<int32_t>(hdr_.unk_id);
  }
  dp_sc[0] = 0.0f;

  marisa::Agent ag;
  const float pen = hdr_.split_penalty;

  for (size_t i = 0; i < n_chars; ++i) {
    const float base = dp_sc[i];
    if (base <= -1e17f) continue;
    const size_t b_start = char_off[i];
    const size_t b_end = char_off[std::min<size_t>(n_chars, i + 12)];
    ag.set_query(text.data() + b_start, b_end - b_start);
    bool matched_any = false;
    while (vocab_trie_.common_prefix_search(ag)) {
      const size_t match_bytes = ag.key().length();
      const size_t target_byte = b_start + match_bytes;
      // Find matching char boundary
      size_t j = i + 1;
      while (j <= n_chars && char_off[j] < target_byte) ++j;
      if (j <= n_chars && char_off[j] == target_byte) {
        matched_any = true;
        const uint32_t tid = static_cast<uint32_t>(ag.key().id());
        if (tid < hdr_.vocab_size) {
          const float sc = base + UnigramById(tid) - pen;
          if (sc > dp_sc[j]) {
            dp_sc[j] = sc;
            dp_prev[j] = static_cast<uint16_t>(i);
            dp_tid[j] = static_cast<int32_t>(tid);
          }
        }
      }
    }
    if (!matched_any) {
      const unsigned char ch = static_cast<unsigned char>(text[b_start]);
      const bool is_ws = (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r');
      const float sc = base - 16.0f - pen;
      if (sc > dp_sc[i + 1]) {
        dp_sc[i + 1] = sc;
        dp_prev[i + 1] = static_cast<uint16_t>(i);
        dp_tid[i + 1] = is_ws ? -1 : static_cast<int32_t>(hdr_.unk_id);
      }
    }
  }

  uint32_t rev[256];
  size_t cnt = 0;
  size_t cur = n_chars;
  while (cur > 0 && cnt < 255) {
    if (dp_tid[cur] >= 0) {
      rev[cnt++] = static_cast<uint32_t>(dp_tid[cur]);
    }
    cur = dp_prev[cur];
  }
  const size_t keep = std::min(cnt, max_tokens);
  if (keep_tail) {
    // Preceding editor history: keep the `keep` tokens closest to the cursor.
    for (size_t k = 0; k < keep; ++k) {
      out_ids[k] = rev[keep - 1 - k];
    }
  } else {
    // Forward candidate word / sentence: keep the leading `keep` tokens so
    // token[0] always attaches contiguously to the preceding context.
    for (size_t k = 0; k < keep; ++k) {
      out_ids[k] = rev[cnt - 1 - k];
    }
  }
  return keep;
}

std::vector<std::string> Lm3Model::SegmentWordsViterbi(std::string_view text) {
  std::vector<std::string> out;
  uint32_t ids[128];
  const size_t n = TokenizeViterbi(text, ids, 128);
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (ids[i] != hdr_.unk_id && ids[i] != hdr_.pad_id && ids[i] != hdr_.bos_id) {
      out.push_back(GetTokenString(ids[i]));
    }
  }
  return out;
}

// ============================================================================
// Pure Neural Single-Token & Grammar Output Scoring
// ============================================================================

Lm3GrammarScore Lm3Model::ScoreWordForGrammar(
    std::string_view cleaned_simplified_ctx,
    std::string_view simplified_word,
    bool allow_new_ctx,
    bool* out_created_new,
    size_t* out_steps,
    bool speculative) {
  if (out_created_new) *out_created_new = false;
  if (out_steps) *out_steps = 0u;
  Lm3GrammarScore res;
  if (!loaded_ || simplified_word.empty())
    return res;

  uint32_t vid = 0;
  const bool in_v = LookupTokenId(simplified_word, &vid);
  uint32_t oov_sub[12];
  const size_t n_sub = in_v ? 0u : TokenizeViterbi(simplified_word, oov_sub, 12);

  ContextKvSlot* slot = EnsureContextKv(
      cleaned_simplified_ctx, /*need_tier2=*/false, allow_new_ctx,
      out_created_new, out_steps, speculative);

  if (slot) {
    if (in_v) {
      res.unigram_logp = UnigramById(vid);
      res.cond_logp = ScoreTokenIdWithU(slot->u1_q, slot->u1_scale, vid);
      res.oov_split_credit = 0.0f;
      return res;
    }
    if (n_sub > 0) {
      float cond_sum = ScoreTokenIdWithU(slot->u1_q, slot->u1_scale, oov_sub[0]);
      float uni_sum = UnigramById(oov_sub[0]);
      for (size_t k = 1; k < n_sub; ++k) {
        const float u_k = UnigramById(oov_sub[k]);
        uni_sum += u_k;
        cond_sum += std::min(-0.15f, u_k + 1.15f);
      }
      res.cond_logp = cond_sum;
      res.unigram_logp = uni_sum;
      res.oov_split_credit =
          (n_sub >= 2) ? (0.55f * static_cast<float>(n_sub - 1)) : 0.0f;
      return res;
    }
  }

  // Budget-exhausted fallback: unigram prior
  if (in_v) {
    const float u = UnigramById(vid);
    res.unigram_logp = u;
    res.cond_logp = std::min(-0.10f, u);
  } else if (n_sub > 0) {
    float u_sum = 0.0f;
    float c_sum = 0.0f;
    for (size_t k = 0; k < n_sub; ++k) {
      const float u_k = UnigramById(oov_sub[k]);
      u_sum += u_k;
      c_sum += std::min(-0.15f, u_k + 0.8f);
    }
    res.unigram_logp = u_sum;
    res.cond_logp = c_sum;
    res.oov_split_credit =
        (n_sub >= 2) ? (0.55f * static_cast<float>(n_sub - 1)) : 0.0f;
  }
  return res;
}

float Lm3Model::ScoreTokenIdWithU(const int8_t* u_q,
                                  float u_scale,
                                  uint32_t vid) const {
  if (vid >= hdr_.vocab_size) return -16.0f;
  const int8_t* w_row = vocab_mat_.q + static_cast<size_t>(vid) * hdr_.embed_dim;
  int32_t dot = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
  static const bool kHasDot =
      (Lm3Model::DetectBestKernelBackend() == KernelBackend::kNeonDotProd);
  if (kHasDot) {
    dot = DotI8DotProd(w_row, u_q, hdr_.embed_dim);
  } else
#endif
  {
    for (size_t i = 0; i < hdr_.embed_dim; ++i) {
      dot += static_cast<int32_t>(w_row[i]) * static_cast<int32_t>(u_q[i]);
    }
  }
  const float ws = Fp16ToFp32(vocab_mat_.scale_fp16[vid]);
  const float bias = Fp16ToFp32(vocab_bias_fp16_[vid]);
  float sc = static_cast<float>(dot) * (ws * u_scale) + bias;
  if (vid == hdr_.unk_id) {
    // Disperse aggregate <UNK> bucket mass so obscure OOV characters never outscore
    // valid in-vocabulary candidates.
    sc -= 8.5f;
  }
  return sc;
}

// ============================================================================
// Transformer GQA + MoE Layer Execution (Supports Arbitrary Tree Causal Mask!)
// ============================================================================

void Lm3Model::RunLayerBatch(size_t layer_idx,
                             float* x_batch,
                             const uint16_t* ctx_k,
                             const uint16_t* ctx_v,
                             size_t ctx_len,
                             uint16_t* tree_k_out,
                             uint16_t* tree_v_out,
                             const uint16_t* node_pos,
                             const uint64_t* anc_mask,
                             size_t M,
                             int topk_experts) {
  const auto& lw = layers_[layer_idx];
  const size_t D = hdr_.d_model;
  const size_t Hq = hdr_.n_heads;
  const size_t Hkv = hdr_.n_kv_heads;
  const size_t Dh = D / Hq;
  const size_t kv_dim = Hkv * Dh;
  const size_t kv_group = Hq / Hkv;

  // Partition scratch buffer cleanly (0 heap allocations!)
  float* h_norm = reinterpret_cast<float*>(scratch_base_);                 // [M, D]
  float* q_buf = h_norm + M * D;                                           // [M, D]
  float* k_buf = q_buf + M * D;                                            // [M, kv_dim]
  float* v_buf = k_buf + M * kv_dim;                                       // [M, kv_dim]
  float* attn_out = v_buf + M * kv_dim;                                    // [M, D]
  float* ffn_g = attn_out + M * D;                                         // [M, max_ff]
  float* ffn_u = ffn_g + M * std::max(hdr_.d_ff_shared, hdr_.d_ff_expert); // [M, max_ff]
  float* proj_tmp = ffn_u + M * std::max(hdr_.d_ff_shared, hdr_.d_ff_expert); // [M, D]
  float* x_s_tmp = proj_tmp + M * D;                                       // [M]
  int8_t* x_q_tmp = reinterpret_cast<int8_t*>(x_s_tmp + M + 16);           // [M, max_cols]

  for (size_t m = 0; m < M; ++m) {
    RmsNormRow(x_batch + m * D, lw.norm1_w, D, hdr_.rms_eps, h_norm + m * D);
  }
  QLinearBatch(lw.wq, h_norm, M, x_q_tmp, x_s_tmp, q_buf);
  QLinearBatch(lw.wk, h_norm, M, x_q_tmp, x_s_tmp, k_buf);
  QLinearBatch(lw.wv, h_norm, M, x_q_tmp, x_s_tmp, v_buf);

  for (size_t m = 0; m < M; ++m) {
    ApplyRopeInPlace(q_buf + m * D, Hq, node_pos[m]);
    ApplyRopeInPlace(k_buf + m * kv_dim, Hkv, node_pos[m]);
    if (tree_k_out && tree_v_out) {
      uint16_t* dst_k = tree_k_out + m * kv_dim;
      uint16_t* dst_v = tree_v_out + m * kv_dim;
      const float* sk = k_buf + m * kv_dim;
      const float* sv = v_buf + m * kv_dim;
      for (size_t j = 0; j < kv_dim; ++j) {
        dst_k[j] = Fp32ToFp16(sk[j]);
        dst_v[j] = Fp32ToFp16(sv[j]);
      }
    }
  }

  // Grouped-Query Tree Attention over [ctx_len + M] keys
  const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(Dh));
  float scores[256 + kLm3MaxTreeNodes];

  for (size_t m = 0; m < M; ++m) {
    const uint64_t vis_bits = anc_mask[m];
    for (size_t h = 0; h < Hq; ++h) {
      const size_t kvh = h / kv_group;
      const float* qh = q_buf + m * D + h * Dh;
      float max_sc = -1e30f;

      // 1. Attend to cached preceding context [0 .. ctx_len)
      for (size_t t = 0; t < ctx_len; ++t) {
        const uint16_t* kh_fp16 = ctx_k + t * kv_dim + kvh * Dh;
        float dot = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vacc = vdupq_n_f32(0.0f);
        size_t d = 0;
        for (; d + 8 <= Dh; d += 8) {
          uint16x8_t ku = vld1q_u16(kh_fp16 + d);
          float32x4_t kl = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(ku)));
          float32x4_t kh = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(ku)));
          vacc = vfmaq_f32(vacc, vld1q_f32(qh + d), kl);
          vacc = vfmaq_f32(vacc, vld1q_f32(qh + d + 4), kh);
        }
        dot = vaddvq_f32(vacc);
        for (; d < Dh; ++d) {
          dot += qh[d] * Fp16ToFp32(kh_fp16[d]);
        }
#else
        for (size_t d = 0; d < Dh; ++d) {
          dot += qh[d] * Fp16ToFp32(kh_fp16[d]);
        }
#endif
        const float sc = dot * inv_sqrt_dh;
        scores[t] = sc;
        if (sc > max_sc) max_sc = sc;
      }

      // 2. Attend to visible ancestor nodes in the tree (n <= m where bit n is set)
      size_t active_idx[kLm3MaxTreeNodes];
      size_t n_vis_tree = 0;
      uint64_t bits = vis_bits;
      while (bits != 0) {
        const size_t n = CountTrailingZeros64(bits);
        bits &= (bits - 1ULL);
        const float* kh = k_buf + n * kv_dim + kvh * Dh;
        float dot = 0.0f;
        for (size_t d = 0; d < Dh; ++d) dot += qh[d] * kh[d];
        const float sc = dot * inv_sqrt_dh;
        scores[ctx_len + n_vis_tree] = sc;
        active_idx[n_vis_tree++] = n;
        if (sc > max_sc) max_sc = sc;
      }

      // Softmax & weighted Value sum
      float sum_exp = 0.0f;
      const size_t tot_k = ctx_len + n_vis_tree;
      for (size_t k = 0; k < tot_k; ++k) {
        scores[k] = std::exp(scores[k] - max_sc);
        sum_exp += scores[k];
      }
      const float inv_sum = 1.0f / std::max(sum_exp, 1e-12f);

      float* out_h = attn_out + m * D + h * Dh;
      std::memset(out_h, 0, Dh * sizeof(float));
      for (size_t t = 0; t < ctx_len; ++t) {
        const float w = scores[t] * inv_sum;
        const uint16_t* vh_fp16 = ctx_v + t * kv_dim + kvh * Dh;
        for (size_t d = 0; d < Dh; ++d) {
          out_h[d] += w * Fp16ToFp32(vh_fp16[d]);
        }
      }
      for (size_t idx = 0; idx < n_vis_tree; ++idx) {
        const float w = scores[ctx_len + idx] * inv_sum;
        const float* vh = v_buf + active_idx[idx] * kv_dim + kvh * Dh;
        for (size_t d = 0; d < Dh; ++d) {
          out_h[d] += w * vh[d];
        }
      }
    }
  }

  QLinearBatch(lw.wo, attn_out, M, x_q_tmp, x_s_tmp, proj_tmp);
  for (size_t i = 0; i < M * D; ++i) {
    x_batch[i] += proj_tmp[i];
  }

  // Pre-FFN RMSNorm + Shared SwiGLU Expert
  for (size_t m = 0; m < M; ++m) {
    RmsNormRow(x_batch + m * D, lw.norm2_w, D, hdr_.rms_eps, h_norm + m * D);
  }
  QLinearBatch(lw.w_gate_shared, h_norm, M, x_q_tmp, x_s_tmp, ffn_g);
  QLinearBatch(lw.w_up_shared, h_norm, M, x_q_tmp, x_s_tmp, ffn_u);
  const size_t F_sh = hdr_.d_ff_shared;
  for (size_t i = 0; i < M * F_sh; ++i) {
    ffn_g[i] = SiluF32(ffn_g[i]) * ffn_u[i];
  }
  QLinearBatch(lw.w_down_shared, ffn_g, M, x_q_tmp, x_s_tmp, proj_tmp);

  // Sparse MoE Router: group tokens per active expert so ONLY winning experts are touched from mmap!
  const uint32_t E_cnt = hdr_.num_experts;
  uint16_t exp_toks[kLm3MaxExperts][kLm3MaxTreeNodes];
  float exp_weights[kLm3MaxExperts][kLm3MaxTreeNodes];
  size_t exp_counts[kLm3MaxExperts]{};

  for (size_t m = 0; m < M; ++m) {
    const float* hm = h_norm + m * D;
    float r_log[kLm3MaxExperts];
    float r_max = -1e30f;
    for (uint32_t e = 0; e < E_cnt; ++e) {
      const float* rw = lw.router_w + e * D;
      float dot = 0.0f;
      for (size_t d = 0; d < D; ++d) dot += hm[d] * rw[d];
      r_log[e] = dot;
      if (dot > r_max) r_max = dot;
    }
    float r_sum = 0.0f;
    for (uint32_t e = 0; e < E_cnt; ++e) {
      r_log[e] = std::exp(r_log[e] - r_max);
      r_sum += r_log[e];
    }
    for (uint32_t e = 0; e < E_cnt; ++e) r_log[e] /= std::max(r_sum, 1e-12f);

    // Pick Top-1 (Tier-1) or Top-2 (Tier-2) experts
    uint32_t best0 = 0, best1 = 0;
    for (uint32_t e = 1; e < E_cnt; ++e) {
      if (r_log[e] > r_log[best0]) best0 = e;
    }
    exp_toks[best0][exp_counts[best0]] = static_cast<uint16_t>(m);
    exp_weights[best0][exp_counts[best0]] = r_log[best0];
    exp_counts[best0]++;

    if (topk_experts >= 2 && E_cnt >= 2) {
      best1 = (best0 == 0) ? 1 : 0;
      for (uint32_t e = 0; e < E_cnt; ++e) {
        if (e != best0 && r_log[e] > r_log[best1]) best1 = e;
      }
      exp_toks[best1][exp_counts[best1]] = static_cast<uint16_t>(m);
      exp_weights[best1][exp_counts[best1]] = r_log[best1];
      exp_counts[best1]++;
    }
  }

  // Execute ONLY non-empty experts in batched GEMM!
  float* exp_in = attn_out;  // reuse [M, D] scratch
  const size_t F_ex = hdr_.d_ff_expert;
  for (uint32_t e = 0; e < E_cnt; ++e) {
    const size_t cnt = exp_counts[e];
    if (cnt == 0) continue;
    for (size_t idx = 0; idx < cnt; ++idx) {
      std::memcpy(exp_in + idx * D, h_norm + exp_toks[e][idx] * D, D * sizeof(float));
    }
    QLinearBatch(lw.w_gate_exp[e], exp_in, cnt, x_q_tmp, x_s_tmp, ffn_g);
    QLinearBatch(lw.w_up_exp[e], exp_in, cnt, x_q_tmp, x_s_tmp, ffn_u);
    for (size_t i = 0; i < cnt * F_ex; ++i) {
      ffn_g[i] = SiluF32(ffn_g[i]) * ffn_u[i];
    }
    // Reuse q_buf [cnt, D] for expert down-projection output
    QLinearBatch(lw.w_down_exp[e], ffn_g, cnt, x_q_tmp, x_s_tmp, q_buf);
    for (size_t idx = 0; idx < cnt; ++idx) {
      const size_t m = exp_toks[e][idx];
      const float gw = exp_weights[e][idx];
      const float* eo = q_buf + idx * D;
      float* dst = proj_tmp + m * D;
      for (size_t d = 0; d < D; ++d) {
        dst[d] += gw * eo[d];
      }
    }
  }

  for (size_t i = 0; i < M * D; ++i) {
    x_batch[i] += proj_tmp[i];
  }
}

// ============================================================================
// Context KV Cache Population & O(1) Reuse
// ============================================================================

Lm3Model::ContextKvSlot* Lm3Model::EnsureContextKv(
    std::string_view cleaned_simplified_ctx,
    bool need_tier2,
    bool allow_new_slot,
    bool* out_created_new,
    size_t* out_steps,
    bool speculative) {
  if (out_created_new) *out_created_new = false;
  if (out_steps) *out_steps = 0u;
  if (!EnsureArenaAllocated())
    return nullptr;

  uint32_t raw_ids[64];
  size_t n_raw = 0;
  if (!cleaned_simplified_ctx.empty()) {
    n_raw = TokenizeViterbi(cleaned_simplified_ctx, raw_ids, 64,
                            /*keep_tail=*/true);
    if (n_raw > kv_seq_cap_ - 1u) {
      const size_t drop = n_raw - (kv_seq_cap_ - 1u);
      std::memmove(raw_ids, raw_ids + drop, (kv_seq_cap_ - 1u) * sizeof(uint32_t));
      n_raw = kv_seq_cap_ - 1u;
    }
  }

  uint32_t seq[64];
  seq[0] = hdr_.bos_id;
  for (size_t i = 0; i < n_raw; ++i) seq[1 + i] = raw_ids[i];
  const size_t seq_len = 1u + n_raw;
  const uint64_t h = HashTokenSequence(seq, seq_len);

  ContextKvSlot* hit = nullptr;
  ContextKvSlot* victim = nullptr;
  ContextKvSlot* best_parent = nullptr;
  size_t best_prefix_len = 0;

  // Partition speculative allocations into the last quarter of the KV ring so
  // secondary speculative passes never evict primary beam KV slots.
  const size_t spec_slots = std::max<size_t>(4u, kv_slot_count_ / 4u);
  const size_t primary_end =
      (kv_slot_count_ > spec_slots) ? (kv_slot_count_ - spec_slots) : kv_slot_count_;
  const size_t evict_begin = speculative ? primary_end : 0u;
  const size_t evict_end = speculative ? kv_slot_count_ : primary_end;

  for (size_t s = 0; s < kv_slot_count_; ++s) {
    auto* sl = reinterpret_cast<ContextKvSlot*>(arena_base_ + s * kv_slot_stride_);
    if (sl->valid && sl->ctx_hash == h && sl->seq_len == seq_len &&
        std::memcmp(sl->seq_ids, seq, seq_len * sizeof(uint32_t)) == 0) {
      if (!need_tier2 || sl->tier2_ready) {
        sl->lru_clock = ++lru_tick_;
        return sl;
      }
      hit = sl;
    }
    if (sl->valid && sl->seq_len < seq_len && sl->seq_len > best_prefix_len &&
        (!need_tier2 || sl->tier2_ready)) {
      if (std::memcmp(sl->seq_ids, seq, sl->seq_len * sizeof(uint32_t)) == 0) {
        best_parent = sl;
        best_prefix_len = sl->seq_len;
      }
    }
    if (s >= evict_begin && s < evict_end) {
      if (!sl->valid) {
        if (!victim) victim = sl;
      } else if (!victim || sl->lru_clock < victim->lru_clock) {
        victim = sl;
      }
    }
  }

  if (!hit && !allow_new_slot) {
    return nullptr;
  }

  ContextKvSlot* slot = hit ? hit : victim;
  if (!slot) return nullptr;

  // Incremental prefix KV reuse: copy longest cached prefix KV and run ONLY delta new tokens!
  const size_t p_len = (hit == nullptr && best_parent != nullptr) ? best_prefix_len : 0u;
  const size_t delta = seq_len - p_len;
  if (out_steps) *out_steps = delta;
  if (out_created_new && !hit) *out_created_new = true;
  const size_t kv_dim = hdr_.n_kv_heads * (hdr_.d_model / hdr_.n_heads);
  const size_t max_l = need_tier2 ? hdr_.num_layers : hdr_.tier1_layers;

  if (p_len > 0 && slot != best_parent) {
    const size_t copy_bytes = p_len * kv_dim * sizeof(uint16_t);
    for (size_t l = 0; l < max_l; ++l) {
      std::memcpy(SlotK(slot, l), SlotK(best_parent, l), copy_bytes);
      std::memcpy(SlotV(slot, l), SlotV(best_parent, l), copy_bytes);
    }
  }

  const size_t D = hdr_.d_model;
  const size_t E = hdr_.embed_dim;
  const size_t D_ple = hdr_.ple_dim;
  const size_t in_dim = E + D_ple;

  float* x_seq = reinterpret_cast<float*>(caller_scratch_base_);
  {
    uint8_t* pre_p = scratch_base_;
    float* in_concat = reinterpret_cast<float*>(pre_p);
    pre_p += Align64(kLm3MaxTreeNodes * in_dim * sizeof(float));
    int8_t* q_tmp = reinterpret_cast<int8_t*>(pre_p);
    pre_p += Align64(kLm3MaxTreeNodes * in_dim);
    float* s_tmp = reinterpret_cast<float*>(pre_p);

    for (size_t m = 0; m < delta; ++m) {
      const uint32_t tid = seq[p_len + m];
      float* dst = in_concat + m * in_dim;
      const int8_t* vq = vocab_mat_.q + static_cast<size_t>(tid) * E;
      const float vs = Fp16ToFp32(vocab_mat_.scale_fp16[tid]);
      for (size_t j = 0; j < E; ++j) dst[j] = static_cast<float>(vq[j]) * vs;

      const int8_t* pq = ple_mat_.q + static_cast<size_t>(tid) * D_ple;
      const float ps = Fp16ToFp32(ple_mat_.scale_fp16[tid]);
      for (size_t j = 0; j < D_ple; ++j) dst[E + j] = static_cast<float>(pq[j]) * ps;
    }
    QLinearBatch(w_in_, in_concat, delta, q_tmp, s_tmp, x_seq);
  }

  uint16_t pos_arr[64];
  uint64_t causal_mask[64];
  for (size_t m = 0; m < delta; ++m) {
    pos_arr[m] = static_cast<uint16_t>(p_len + m);
    causal_mask[m] = (m == 63) ? ~0ULL : ((1ULL << (m + 1u)) - 1ULL);
  }

  auto project_exit_u = [&](const float* norm_ew, const Lm3QuantMatrix& w_out,
                            const float* u_nw, int8_t* dst_uq, float* dst_us) {
    uint8_t* ex_p = scratch_base_;
    float* h_last = reinterpret_cast<float*>(ex_p);
    ex_p += Align64(D * sizeof(float));
    float* u_raw = reinterpret_cast<float*>(ex_p);
    ex_p += Align64(E * sizeof(float));
    float* u_nrm = reinterpret_cast<float*>(ex_p);
    ex_p += Align64(E * sizeof(float));
    int8_t* hq = reinterpret_cast<int8_t*>(ex_p);
    float hs = 0.0f;
    RmsNormRow(x_seq + (delta - 1) * D, norm_ew, D, hdr_.rms_eps, h_last);
    QLinearBatch(w_out, h_last, 1, hq, &hs, u_raw);
    RmsNormRow(u_raw, u_nw, E, hdr_.rms_eps, u_nrm);
    QuantizeRowInt8(u_nrm, E, dst_uq, dst_us);
  };

  for (size_t l = 0; l < max_l; ++l) {
    const int tk = (l < hdr_.tier1_layers) ? 1 : 2;
    RunLayerBatch(l, x_seq,
                  p_len > 0 ? SlotK(slot, l) : nullptr,
                  p_len > 0 ? SlotV(slot, l) : nullptr,
                  p_len,
                  SlotK(slot, l) + p_len * kv_dim,
                  SlotV(slot, l) + p_len * kv_dim,
                  pos_arr, causal_mask, delta, tk);
    if (l + 1 == hdr_.tier1_layers) {
      project_exit_u(norm_exit1_w_, w_out1_, u_norm1_w_, slot->u1_q, &slot->u1_scale);
    }
  }
  if (need_tier2) {
    project_exit_u(norm_exit2_w_, w_out2_, u_norm2_w_, slot->u2_q, &slot->u2_scale);
  }

  slot->last_token_id = (n_raw >= 1) ? raw_ids[n_raw - 1] : 0u;
  std::memcpy(slot->seq_ids, seq, seq_len * sizeof(uint32_t));
  slot->ctx_hash = h;
  slot->seq_len = static_cast<uint16_t>(seq_len);
  slot->tier2_ready = need_tier2 ? 1u : 0u;
  slot->valid = 1u;
  slot->lru_clock = ++lru_tick_;
  if (out_created_new) *out_created_new = (hit == nullptr);
  if (out_steps) *out_steps = delta;
  return slot;
}

// ============================================================================
// Single-Pass Tree-Attention Batch Candidate Scoring
// ============================================================================

bool Lm3Model::ScoreTokenTree(std::string_view cleaned_simplified_ctx,
                              const Lm3TreeNode* nodes,
                              size_t num_nodes,
                              bool use_tier2,
                              Lm3TreeScoreOut* out_scores) {
  if (!loaded_ || !nodes || !out_scores || num_nodes == 0 || num_nodes > kLm3MaxTreeNodes)
    return false;
  for (size_t i = 0; i < num_nodes; ++i) {
    if (nodes[i].token_id >= hdr_.vocab_size) {
      return false;
    }
    if (nodes[i].parent_idx < -1 ||
        (nodes[i].parent_idx >= 0 &&
         static_cast<size_t>(nodes[i].parent_idx) >= i)) {
      return false;
    }
  }

  ContextKvSlot* slot = EnsureContextKv(cleaned_simplified_ctx, use_tier2);
  if (!slot)
    return false;

  // Root nodes (parent_idx == -1) are scored in O(1) directly from slot->u_q!
  // Only internal nodes that have children (or boundary checks) need to enter the Transformer forward tree!
  const int8_t* root_u = use_tier2 ? slot->u2_q : slot->u1_q;
  const float root_us = use_tier2 ? slot->u2_scale : slot->u1_scale;

  bool needs_state[kLm3MaxTreeNodes]{};
  for (size_t i = 0; i < num_nodes; ++i) {
    if (nodes[i].want_boundary) {
      needs_state[i] = true;
    }
    if (nodes[i].parent_idx >= 0 && static_cast<size_t>(nodes[i].parent_idx) < i) {
      needs_state[nodes[i].parent_idx] = true;
    }
  }

  int16_t node_to_sub[kLm3MaxTreeNodes];
  uint16_t sub_to_node[kLm3MaxTreeNodes];
  uint16_t sub_pos[kLm3MaxTreeNodes];
  uint64_t sub_mask[kLm3MaxTreeNodes];
  size_t M = 0;

  for (size_t i = 0; i < num_nodes; ++i) {
    if (!needs_state[i]) {
      node_to_sub[i] = -1;
      continue;
    }
    const size_t m = M++;
    node_to_sub[i] = static_cast<int16_t>(m);
    sub_to_node[m] = static_cast<uint16_t>(i);
    sub_pos[m] = static_cast<uint16_t>(
        std::min<size_t>(static_cast<size_t>(slot->seq_len) + nodes[i].depth,
                         255u));
    uint64_t mask = (1ULL << m);
    if (nodes[i].parent_idx >= 0) {
      const int16_t pm = node_to_sub[nodes[i].parent_idx];
      if (pm >= 0) mask |= sub_mask[pm];
    }
    sub_mask[m] = mask;
  }

  const size_t D = hdr_.d_model;
  const size_t E = hdr_.embed_dim;
  const size_t D_ple = hdr_.ple_dim;
  const size_t in_dim = E + D_ple;

  uint8_t* c_ptr = caller_scratch_base_;
  float* x_tree = reinterpret_cast<float*>(c_ptr);
  c_ptr += Align64(kLm3MaxTreeNodes * D * sizeof(float));
  int8_t* sub_u_q_flat = reinterpret_cast<int8_t*>(c_ptr);
  c_ptr += Align64(kLm3MaxTreeNodes * E);
  float* sub_u_s = reinterpret_cast<float*>(c_ptr);
  if (M > 0) {
    std::memset(sub_u_s, 0, M * sizeof(float));
    {
      uint8_t* pre_p = scratch_base_;
      float* in_buf = reinterpret_cast<float*>(pre_p);
      pre_p += Align64(kLm3MaxTreeNodes * in_dim * sizeof(float));
      int8_t* q_tmp = reinterpret_cast<int8_t*>(pre_p);
      pre_p += Align64(kLm3MaxTreeNodes * in_dim);
      float* s_tmp = reinterpret_cast<float*>(pre_p);

      for (size_t m = 0; m < M; ++m) {
        const uint32_t tid = nodes[sub_to_node[m]].token_id;
        float* dst = in_buf + m * in_dim;
        const int8_t* vq = vocab_mat_.q + static_cast<size_t>(tid) * E;
        const float vs = Fp16ToFp32(vocab_mat_.scale_fp16[tid]);
        for (size_t j = 0; j < E; ++j) dst[j] = static_cast<float>(vq[j]) * vs;
        const int8_t* pq = ple_mat_.q + static_cast<size_t>(tid) * D_ple;
        const float ps = Fp16ToFp32(ple_mat_.scale_fp16[tid]);
        for (size_t j = 0; j < D_ple; ++j) dst[E + j] = static_cast<float>(pq[j]) * ps;
      }
      QLinearBatch(w_in_, in_buf, M, q_tmp, s_tmp, x_tree);
    }

    const size_t max_l = use_tier2 ? hdr_.num_layers : hdr_.tier1_layers;
    for (size_t l = 0; l < max_l; ++l) {
      const int tk = (l < hdr_.tier1_layers) ? 1 : 2;
      RunLayerBatch(l, x_tree, SlotK(slot, l), SlotV(slot, l), slot->seq_len,
                    nullptr, nullptr, sub_pos, sub_mask, M, tk);
    }

    const float* exit_nw = use_tier2 ? norm_exit2_w_ : norm_exit1_w_;
    const Lm3QuantMatrix& w_out = use_tier2 ? w_out2_ : w_out1_;
    const float* u_nw = use_tier2 ? u_norm2_w_ : u_norm1_w_;

    uint8_t* post_p = scratch_base_;
    float* h_exit = reinterpret_cast<float*>(post_p);
    post_p += Align64(kLm3MaxTreeNodes * D * sizeof(float));
    float* u_raw = reinterpret_cast<float*>(post_p);
    post_p += Align64(kLm3MaxTreeNodes * E * sizeof(float));
    float* u_nrm = reinterpret_cast<float*>(post_p);
    post_p += Align64(E * sizeof(float));
    int8_t* h_q = reinterpret_cast<int8_t*>(post_p);
    post_p += Align64(kLm3MaxTreeNodes * D);
    float* h_s = reinterpret_cast<float*>(post_p);

    for (size_t m = 0; m < M; ++m) {
      RmsNormRow(x_tree + m * D, exit_nw, D, hdr_.rms_eps, h_exit + m * D);
    }
    QLinearBatch(w_out, h_exit, M, h_q, h_s, u_raw);
    for (size_t m = 0; m < M; ++m) {
      RmsNormRow(u_raw + m * E, u_nw, E, hdr_.rms_eps, u_nrm);
      QuantizeRowInt8(u_nrm, E, sub_u_q_flat + m * E, &sub_u_s[m]);
    }
  }

  // Score every node in O(1) dot product from its parent's quantized `u_q`!
  for (size_t i = 0; i < num_nodes; ++i) {
    const auto& nd = nodes[i];
    const int8_t* pu = root_u;
    float pus = root_us;
    if (nd.parent_idx >= 0) {
      const int16_t pm = node_to_sub[nd.parent_idx];
      if (pm >= 0) {
        pu = sub_u_q_flat + static_cast<size_t>(pm) * E;
        pus = sub_u_s[pm];
      }
    }

    out_scores[i].node_logp = ScoreTokenIdWithU(pu, pus, nd.token_id);
    out_scores[i].boundary_logp = 0.0f;

    if (nd.want_boundary) {
      const int16_t self_m = node_to_sub[i];
      if (self_m >= 0) {
        const int8_t* self_uq = sub_u_q_flat + static_cast<size_t>(self_m) * E;
        const float eos_lp = ScoreTokenIdWithU(self_uq, sub_u_s[self_m], hdr_.eos_id);
        const float com_lp = ScoreTokenIdWithU(self_uq, sub_u_s[self_m], hdr_.comma_id);
        out_scores[i].boundary_logp = std::max(eos_lp, com_lp);
      }
    }
  }
  return true;
}

float Lm3Model::ComputeTwoCharOovCohesion(std::string_view simplified_word,
                                          bool dict_weighted,
                                          double entry_weight) const {
  if (!loaded_ || CountUtf8Codepoints(simplified_word) != 2u)
    return 0.0f;
  if (dict_weighted && entry_weight < -15.5)
    return 0.0f;
  uint32_t dummy_tid = 0;
  if (LookupTokenId(simplified_word, &dummy_tid))
    return 0.0f;
  uint32_t sub[8];
  const size_t ns = TokenizeViterbi(simplified_word, sub, 8);
  if (ns != 2u || sub[0] < 4u || sub[1] < 4u)
    return 0.0f;
  // Exclude compositional phrases led by ultra-high-frequency demonstratives /
  // adverbs (e.g. "这"/"那"/"一"/"不"/"还", uni > -7.8) or ending in grammatical
  // particles (uni > -7.2), whose true lexicalized words ("这还", "这个") are
  // already in-vocab while dictionary leftovers ("这孩") are compositional.
  if (UnigramById(sub[0]) > -7.8f || UnigramById(sub[1]) > -7.2f)
    return 0.0f;
  return 1.35f;
}

float Lm3Model::ScoreSentenceWords(std::string_view cleaned_simplified_ctx,
                                   const std::vector<std::string>& simplified_words,
                                   bool include_clause_end,
                                   bool use_tier2) {
  if (!loaded_ || simplified_words.empty())
    return -20.0f;

  std::string full_simp;
  float oov_bonus = 0.0f;
  for (const auto& w : simplified_words) {
    if (w.empty()) continue;
    full_simp += w;
    oov_bonus += ComputeTwoCharOovCohesion(w);
  }
  if (full_simp.empty()) return -20.0f;

  uint32_t seq_ids[kLm3MaxTreeNodes];
  const size_t n_toks = TokenizeViterbi(full_simp, seq_ids, kLm3MaxTreeNodes);
  if (n_toks == 0) return -20.0f;

  Lm3TreeNode tree[kLm3MaxTreeNodes];
  Lm3TreeScoreOut outs[kLm3MaxTreeNodes];
  for (size_t i = 0; i < n_toks; ++i) {
    tree[i].token_id = seq_ids[i];
    tree[i].parent_idx = (i == 0) ? -1 : static_cast<int16_t>(i - 1);
    tree[i].depth = static_cast<uint16_t>(i);
    tree[i].want_boundary = (include_clause_end && (i + 1 == n_toks)) ? 1u : 0u;
  }

  if (!ScoreTokenTree(cleaned_simplified_ctx, tree, n_toks, use_tier2, outs))
    return -20.0f;

  float total = oov_bonus;
  for (size_t i = 0; i < n_toks; ++i) {
    total += outs[i].node_logp;
  }
  if (include_clause_end) {
    total += 0.78f * std::min(-0.05f, outs[n_toks - 1].boundary_logp);
  }
  return total;
}

// ============================================================================
// Bidirectional Span-Pool Lookahead Encoder (< 80 us Whole-Sentence Forward!)
// ============================================================================

bool Lm3Model::EncodeBidirectionalSpans(const Lm3SpanPool* spans,
                                        size_t num_spans,
                                        float* out_span_vectors) {
  if (!loaded_ || !(hdr_.flags & kLm3FlagHasSpanLookahead) ||
      !spans || !out_span_vectors || num_spans == 0 || num_spans > 32) {
    return false;
  }

  const size_t E = hdr_.embed_dim;
  if (num_spans < 2 || hdr_.span_layers < 2) {
    // A single isolated span has zero cross-span Cloze neighbors (t != s); emit neutral 0.
    std::memset(out_span_vectors, 0, num_spans * E * sizeof(float));
    return true;
  }

  if (!EnsureArenaAllocated()) {
    return false;
  }

  const size_t Ds = hdr_.d_span;
  const size_t Fs = 2u * Ds;
  const size_t Hs = 4u;
  const size_t Dhs = Ds / Hs;
  const size_t shalf = Dhs / 2u;
  const size_t span_max_qcols = std::max<size_t>(std::max<size_t>(E, Ds), Fs);

  uint8_t* sp_ptr = scratch_base_;
  float* pooled = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(32u * E * sizeof(float));
  float* z = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(32u * Ds * sizeof(float));
  float* h = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(32u * Ds * sizeof(float));
  float* q = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(32u * Ds * sizeof(float));
  float* k = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(32u * Ds * sizeof(float));
  float* v = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(32u * Ds * sizeof(float));
  float* ao = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(32u * Ds * sizeof(float));
  float* tmp = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(32u * std::max<size_t>(Ds, E) * sizeof(float));
  float* fg = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(32u * Fs * sizeof(float));
  float* fu = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(32u * Fs * sizeof(float));
  float* ones_row = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(std::max<size_t>(Ds, 1u) * sizeof(float));
  float* q_norm_row = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(std::max<size_t>(Ds, 1u) * sizeof(float));
  float* q_base_row = reinterpret_cast<float*>(sp_ptr);
  sp_ptr += Align64(std::max<size_t>(Ds, 1u) * sizeof(float));
  int8_t* q_scr = reinterpret_cast<int8_t*>(sp_ptr);
  sp_ptr += Align64(32u * std::max<size_t>(span_max_qcols, 1u));
  float* s_scr = reinterpret_cast<float*>(sp_ptr);

  std::memset(pooled, 0, num_spans * E * sizeof(float));

  for (size_t s = 0; s < num_spans; ++s) {
    float* dst = pooled + s * E;
    for (size_t k_idx = 0; k_idx < spans[s].count; ++k_idx) {
      const uint32_t tid = spans[s].cands[k_idx].token_id;
      const float pw = spans[s].cands[k_idx].prior_weight;
      if (tid >= hdr_.vocab_size || pw <= 0.0f) continue;
      const int8_t* vq = vocab_mat_.q + static_cast<size_t>(tid) * E;
      const float vs = Fp16ToFp32(vocab_mat_.scale_fp16[tid]) * pw;
      for (size_t j = 0; j < E; ++j) {
        dst[j] += static_cast<float>(vq[j]) * vs;
      }
    }
  }

  QLinearBatch(w_span_in_, pooled, num_spans, q_scr, s_scr, z);

  // Layer 0: Strict per-span nonlinear candidate-pool refinement (ZERO cross-span mixing
  // so neighbor t != s never absorbs span s and cannot reflect self-pool info back in Layer 1!)
  {
    const auto& sw0 = span_layers_[0];
    for (size_t s = 0; s < num_spans; ++s) {
      RmsNormRow(z + s * Ds, sw0.norm1_w, Ds, hdr_.rms_eps, h + s * Ds);
    }
    QLinearBatch(sw0.wv, h, num_spans, q_scr, s_scr, v);
    QLinearBatch(sw0.wo, v, num_spans, q_scr, s_scr, tmp);
    for (size_t i = 0; i < num_spans * Ds; ++i) z[i] += tmp[i];

    for (size_t s = 0; s < num_spans; ++s) {
      RmsNormRow(z + s * Ds, sw0.norm2_w, Ds, hdr_.rms_eps, h + s * Ds);
    }
    QLinearBatch(sw0.w_gate, h, num_spans, q_scr, s_scr, fg);
    QLinearBatch(sw0.w_up, h, num_spans, q_scr, s_scr, fu);
    for (size_t i = 0; i < num_spans * Fs; ++i) fg[i] = SiluF32(fg[i]) * fu[i];
    QLinearBatch(sw0.w_down, fg, num_spans, q_scr, s_scr, tmp);
    for (size_t i = 0; i < num_spans * Ds; ++i) z[i] += tmp[i];
  }

  // Layer 1: Zero-Leakage Cloze Cross-Span Readout (query from pure positional seed,
  // strictly mask out t == s, and omit z[s] self-residual => I(out[s]; pooled[s]) == 0!)
  {
    const auto& sw1 = span_layers_[1];
    for (size_t s = 0; s < num_spans; ++s) {
      RmsNormRow(z + s * Ds, sw1.norm1_w, Ds, hdr_.rms_eps, h + s * Ds);
    }
    QLinearBatch(sw1.wk, h, num_spans, q_scr, s_scr, k);
    QLinearBatch(sw1.wv, h, num_spans, q_scr, s_scr, v);

    for (size_t d = 0; d < Ds; ++d) ones_row[d] = 1.0f;
    RmsNormRow(ones_row, sw1.norm1_w, Ds, hdr_.rms_eps, q_norm_row);
    QLinearBatch(sw1.wq, q_norm_row, 1, q_scr, s_scr, q_base_row);
    for (size_t s = 0; s < num_spans; ++s) {
      std::memcpy(q + s * Ds, q_base_row, Ds * sizeof(float));
    }

    // Apply span RoPE at position s to both positional queries q[s] and content keys k[s]
    for (size_t s = 0; s < num_spans; ++s) {
      const float* rc = span_rope_cos_.data() + s * shalf;
      const float* rs = span_rope_sin_.data() + s * shalf;
      for (size_t head = 0; head < Hs; ++head) {
        float* qv = q + s * Ds + head * Dhs;
        float* kv = k + s * Ds + head * Dhs;
        for (size_t j = 0; j < shalf; ++j) {
          float q0 = qv[2 * j], q1 = qv[2 * j + 1];
          qv[2 * j] = q0 * rc[j] - q1 * rs[j];
          qv[2 * j + 1] = q0 * rs[j] + q1 * rc[j];
          float k0 = kv[2 * j], k1 = kv[2 * j + 1];
          kv[2 * j] = k0 * rc[j] - k1 * rs[j];
          kv[2 * j + 1] = k0 * rs[j] + k1 * rc[j];
        }
      }
    }

    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(Dhs));
    for (size_t s = 0; s < num_spans; ++s) {
      for (size_t head = 0; head < Hs; ++head) {
        const float* qh = q + s * Ds + head * Dhs;
        float sc[32];
        float msc = -1e30f;
        for (size_t t = 0; t < num_spans; ++t) {
          if (t == s) {
            sc[t] = -1e30f;
            continue;
          }
          const float* kh = k + t * Ds + head * Dhs;
          float dot = 0.0f;
          for (size_t d = 0; d < Dhs; ++d) dot += qh[d] * kh[d];
          sc[t] = dot * inv_sqrt;
          if (sc[t] > msc) msc = sc[t];
        }
        float sexp = 0.0f;
        for (size_t t = 0; t < num_spans; ++t) {
          if (t == s) {
            sc[t] = 0.0f;
            continue;
          }
          sc[t] = std::exp(sc[t] - msc);
          sexp += sc[t];
        }
        float* oh = ao + s * Ds + head * Dhs;
        std::memset(oh, 0, Dhs * sizeof(float));
        const float inv_s = 1.0f / std::max(sexp, 1e-12f);
        for (size_t t = 0; t < num_spans; ++t) {
          if (t == s) continue;
          const float w = sc[t] * inv_s;
          const float* vh = v + t * Ds + head * Dhs;
          for (size_t d = 0; d < Dhs; ++d) oh[d] += w * vh[d];
        }
      }
    }
    // Overwrite z directly (NO + z[s] self-residual!)
    QLinearBatch(sw1.wo, ao, num_spans, q_scr, s_scr, z);

    for (size_t s = 0; s < num_spans; ++s) {
      RmsNormRow(z + s * Ds, sw1.norm2_w, Ds, hdr_.rms_eps, h + s * Ds);
    }
    QLinearBatch(sw1.w_gate, h, num_spans, q_scr, s_scr, fg);
    QLinearBatch(sw1.w_up, h, num_spans, q_scr, s_scr, fu);
    for (size_t i = 0; i < num_spans * Fs; ++i) fg[i] = SiluF32(fg[i]) * fu[i];
    QLinearBatch(sw1.w_down, fg, num_spans, q_scr, s_scr, tmp);
    for (size_t i = 0; i < num_spans * Ds; ++i) z[i] += tmp[i];
  }

  for (size_t s = 0; s < num_spans; ++s) {
    RmsNormRow(z + s * Ds, span_norm_out_w_, Ds, hdr_.rms_eps, h + s * Ds);
  }
  QLinearBatch(w_span_out_, h, num_spans, q_scr, s_scr, tmp);
  for (size_t s = 0; s < num_spans; ++s) {
    RmsNormRow(tmp + s * E, u_span_norm_w_, E, hdr_.rms_eps, out_span_vectors + s * E);
  }
  return true;
}

float Lm3Model::ScoreCandidateLookahead(const float* span_vec_e, uint32_t token_id) const {
  if (!loaded_ || !span_vec_e || token_id < 4u || token_id >= hdr_.vocab_size)
    return 0.0f;
  const size_t E = hdr_.embed_dim;
  const int8_t* vq = vocab_mat_.q + static_cast<size_t>(token_id) * E;
  const float vs = Fp16ToFp32(vocab_mat_.scale_fp16[token_id]);
  float dot = 0.0f;
  for (size_t j = 0; j < E; ++j) {
    dot += span_vec_e[j] * (static_cast<float>(vq[j]) * vs);
  }
  return dot * 0.25f;
}

float Lm3Model::ScoreWordLookahead(const float* span_vec_e,
                                   std::string_view simplified_word) const {
  if (!loaded_ || !span_vec_e || simplified_word.empty())
    return 0.0f;
  uint32_t tid = 0;
  if (LookupTokenId(simplified_word, &tid)) {
    return ScoreCandidateLookahead(span_vec_e, tid);
  }
  uint32_t sub[8];
  const size_t n = TokenizeViterbi(simplified_word, sub, 8);
  if (n == 0) return 0.0f;
  float sum = 0.0f;
  for (size_t i = 0; i < n; ++i) sum += ScoreCandidateLookahead(span_vec_e, sub[i]);
  return sum / static_cast<float>(n);
}

// ============================================================================
// 0-Key Next-Word Prediction + 2-Step Phrase Rollout + <0.15ms 1-Key Collapse
// ============================================================================

bool Lm3Model::PredictTopK(std::string_view cleaned_simplified_ctx,
                           size_t top_k,
                           bool use_tier2,
                           std::vector<NeuralCandidate>* out_candidates,
                           float* out_min_logp) {
  if (!loaded_ || !out_candidates || top_k == 0)
    return false;
  out_candidates->clear();

  ContextKvSlot* slot = EnsureContextKv(cleaned_simplified_ctx, use_tier2);
  if (!slot)
    return false;

  const int8_t* u_q = use_tier2 ? slot->u2_q : slot->u1_q;
  const float u_s = use_tier2 ? slot->u2_scale : slot->u1_scale;
  const size_t scan_v = hdr_.vocab_size;

  // L1-cache-resident 4096-row tiled INT8 DotProd vocabulary scan inside scratch_base_
  // (0 bytes of heap malloc -> zero libmalloc LARGE-magazine retention across 160K+ vocabs!).
  constexpr size_t kVocabTileRows = 4096u;
  constexpr size_t kTopPoolCap = 96u;
  float* tile_scores = reinterpret_cast<float*>(scratch_base_);

  struct ScoredVid {
    uint32_t vid;
    float logp;
  };
  auto min_heap_cmp = [](const ScoredVid& a, const ScoredVid& b) {
    return a.logp > b.logp;  // min-heap: smallest logp sits at top_heap[0]
  };
  ScoredVid top_heap[kTopPoolCap];
  size_t heap_sz = 0;

#if defined(__aarch64__) && defined(__ARM_NEON)
  static const bool kHasDot =
      (Lm3Model::DetectBestKernelBackend() == KernelBackend::kNeonDotProd);
#endif
  for (size_t v0 = 0; v0 < scan_v; v0 += kVocabTileRows) {
    const size_t tile_n = std::min<size_t>(kVocabTileRows, scan_v - v0);
    Lm3QuantMatrix tile_mat{
        vocab_mat_.q + v0 * hdr_.embed_dim,
        vocab_mat_.scale_fp16 + v0,
        static_cast<uint32_t>(tile_n),
        hdr_.embed_dim,
    };
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (kHasDot) {
      QLinearBatchDotProd(tile_mat, u_q, &u_s, 1, tile_scores);
    } else
#endif
    {
      for (size_t i = 0; i < tile_n; ++i) {
        const int8_t* wr = tile_mat.q + i * hdr_.embed_dim;
        int32_t acc = 0;
        for (size_t c = 0; c < hdr_.embed_dim; ++c) acc += wr[c] * u_q[c];
        tile_scores[i] =
            static_cast<float>(acc) * (u_s * Fp16ToFp32(tile_mat.scale_fp16[i]));
      }
    }

    for (size_t i = 0; i < tile_n; ++i) {
      const uint32_t vid = static_cast<uint32_t>(v0 + i);
      if (vid == hdr_.pad_id || vid == hdr_.bos_id || vid == hdr_.eos_id ||
          vid == hdr_.unk_id || vid == hdr_.comma_id) {
        continue;
      }
      const float sc = tile_scores[i] + Fp16ToFp32(vocab_bias_fp16_[vid]);
      if (heap_sz < kTopPoolCap) {
        top_heap[heap_sz++] = {vid, sc};
        if (heap_sz == kTopPoolCap) {
          std::make_heap(top_heap, top_heap + heap_sz, min_heap_cmp);
        }
      } else if (sc > top_heap[0].logp) {
        std::pop_heap(top_heap, top_heap + heap_sz, min_heap_cmp);
        top_heap[heap_sz - 1] = {vid, sc};
        std::push_heap(top_heap, top_heap + heap_sz, min_heap_cmp);
      }
    }
  }

  std::vector<ScoredVid> ranked(top_heap, top_heap + heap_sz);

  // Marginalize probability mass absorbed by merged compound tokens `T = W_last + S`
  // in the Marisa vocabulary trie (e.g. "谢谢" -> "谢谢你"/"谢谢大家", "希望" -> "希望能"/"希望大家")!
  const uint32_t last_tid = slot->last_token_id;
  const bool has_last_tok = !cleaned_simplified_ctx.empty();
  if (has_last_tok && last_tid < hdr_.vocab_size &&
      last_tid != hdr_.pad_id && last_tid != hdr_.bos_id &&
      last_tid != hdr_.eos_id && last_tid != hdr_.unk_id &&
      last_tid != hdr_.comma_id) {
    const std::string last_tok = GetTokenString(last_tid);
    // Never re-splice committed standalone words ("你好"+"意思", "不好"+"意思") across commit boundary!
    if (CountUtf8Codepoints(last_tok) >= 2u &&
        last_tok != "你好" && last_tok != "您好" && last_tok != "不好") {
      struct CompHit {
        uint32_t tid;
        float ulogp;
        std::string tok;
      };
      std::vector<CompHit> comps;
      marisa::Agent ag;
      ag.set_query(last_tok.data(), last_tok.size());
      while (comps.size() < 128u && vocab_trie_.predictive_search(ag)) {
        const uint32_t c_id = static_cast<uint32_t>(ag.key().id());
        if (c_id == last_tid || c_id >= hdr_.vocab_size ||
            ag.key().length() <= last_tok.size()) {
          continue;
        }
        comps.push_back({c_id, UnigramById(c_id),
                         std::string(ag.key().ptr(), ag.key().length())});
      }
      if (!comps.empty()) {
        const float u_base = UnigramById(last_tid);
        float max_u = u_base;
        for (const auto& ch : comps) max_u = std::max(max_u, ch.ulogp);
        double sum_exp = std::exp(static_cast<double>(u_base - max_u));
        for (const auto& ch : comps) {
          sum_exp += std::exp(static_cast<double>(ch.ulogp - max_u));
        }
        const float log_z =
            max_u + static_cast<float>(std::log(std::max(sum_exp, 1e-12)));

        for (const auto& ch : comps) {
          const std::string_view suf(ch.tok.data() + last_tok.size(),
                                     ch.tok.size() - last_tok.size());
          const size_t suf_cps = CountUtf8Codepoints(suf);
          if (suf_cps == 0u || suf_cps > 4u) continue;
          uint32_t sid = 0;
          if (!LookupTokenId(suf, &sid) || sid >= hdr_.vocab_size ||
              sid == hdr_.pad_id || sid == hdr_.bos_id ||
              sid == hdr_.eos_id || sid == hdr_.unk_id ||
              sid == hdr_.comma_id) {
            continue;
          }
          if (suf_cps == 1u) {
            if (suf == "为" || UnigramById(sid) < -8.0f) continue;
            bool dominated = false;
            for (const auto& ch2 : comps) {
              if (ch2.tok.size() > ch.tok.size() &&
                  std::string_view(ch2.tok).substr(0, ch.tok.size()) == ch.tok &&
                  ch2.ulogp > ch.ulogp - 1.1f) {
                dominated = true;
                break;
              }
            }
            if (dominated) continue;
          }
          const float cond_lp = ch.ulogp - log_z;
          if (cond_lp < -5.2f) continue;
          auto it = std::find_if(
              ranked.begin(), ranked.end(),
              [sid](const ScoredVid& x) { return x.vid == sid; });
          if (it != ranked.end()) {
            it->logp = std::max(it->logp, cond_lp);
          } else {
            ranked.push_back({sid, cond_lp});
          }
        }
      }
    }
  }

  std::sort(ranked.begin(), ranked.end(),
            [](const ScoredVid& a, const ScoredVid& b) { return a.logp > b.logp; });

  const size_t keep = std::min(top_k, ranked.size());
  if (out_min_logp && !ranked.empty()) {
    *out_min_logp = ranked[std::min<size_t>(23u, ranked.size() - 1)].logp;
  }

  out_candidates->reserve(keep);
  for (size_t i = 0; i < keep; ++i) {
    const uint32_t vid = ranked[i].vid;
    NeuralCandidate nc;
    nc.text = GetTokenString(vid);
    nc.token_id = vid;
    nc.logp = ranked[i].logp;
    nc.unigram_logp = UnigramById(vid);
    nc.assoc_utility = AssocUtilityById(vid);
    nc.assoc_flags = AssocFlagsById(vid);
    nc.has_assoc_utility = (hdr_.flags & kLm3FlagHasAssocUtility) != 0;
    out_candidates->push_back(std::move(nc));
  }
  return !out_candidates->empty();
}

bool Lm3Model::RolloutTwoStepPhrases(std::string_view cleaned_simplified_ctx,
                                     const std::vector<NeuralCandidate>& base_cands,
                                     size_t max_seeds,
                                     size_t max_out,
                                     bool use_tier2,
                                     std::vector<NeuralCandidate>* out_phrases) {
  if (!loaded_ || !out_phrases || base_cands.empty() || max_seeds == 0 || max_out == 0)
    return false;
  out_phrases->clear();

  if (!EnsureContextKv(cleaned_simplified_ctx, use_tier2))
    return false;

  // Pure neural 2-step rollout: extend cached KV by 1 token for top high-certainty
  // content seeds and emit `w1 + w2` only when neural conditional P(w2 | ctx, w1) is high!
  auto is_modal_particle = [](std::string_view s) -> bool {
    return s == "啦" || s == "啊" || s == "呀" || s == "哦" ||
           s == "吧" || s == "呢" || s == "嘛" || s == "哈" ||
           s == "呐" || s == "噢" || s == "喔" || s == "呗" ||
           s == "吗" || s == "了" || s == "的";
  };
  std::vector<const NeuralCandidate*> seeds;
  for (const auto& c : base_cands) {
    if (seeds.size() >= std::min<size_t>(max_seeds, 3u)) break;
    const size_t cps = CountUtf8Codepoints(c.text);
    if (cps >= 1 && cps <= 2 && c.logp >= -2.5f &&
        !(c.assoc_flags & kLmAssocFlagStopword) &&
        !is_modal_particle(c.text) &&
        (!c.has_assoc_utility || c.assoc_utility >= -0.15f)) {
      seeds.push_back(&c);
    }
  }
  if (seeds.empty())
    return false;

  const size_t scan_r = std::min<size_t>(hdr_.vocab_size, 65536u);
  constexpr size_t kRollTileRows = 4096u;
  constexpr size_t kRollCandCap = 24u;

  struct RollCand {
    uint32_t vid;
    float raw_logit;
  };
  auto roll_min_cmp = [](const RollCand& a, const RollCand& b) {
    return a.raw_logit > b.raw_logit;
  };
#if defined(__aarch64__) && defined(__ARM_NEON)
  static const bool kHasDot =
      (Lm3Model::DetectBestKernelBackend() == KernelBackend::kNeonDotProd);
#endif

  for (const NeuralCandidate* seed : seeds) {
    std::string ext_ctx(cleaned_simplified_ctx);
    ext_ctx += seed->text;
    ContextKvSlot* s1 = EnsureContextKv(ext_ctx, use_tier2);
    if (!s1) continue;
    const int8_t* u_q = use_tier2 ? s1->u2_q : s1->u1_q;
    const float u_s = use_tier2 ? s1->u2_scale : s1->u1_scale;
    float* tile_scores = reinterpret_cast<float*>(scratch_base_);

    float max_logit = -1e9f;
    double sum_exp = 0.0;
    RollCand top_cands[kRollCandCap];
    size_t n_cands = 0;

    for (size_t r0 = 0; r0 < scan_r; r0 += kRollTileRows) {
      const size_t tile_n = std::min<size_t>(kRollTileRows, scan_r - r0);
      Lm3QuantMatrix tile_mat{
          vocab_mat_.q + r0 * hdr_.embed_dim,
          vocab_mat_.scale_fp16 + r0,
          static_cast<uint32_t>(tile_n),
          hdr_.embed_dim,
      };
#if defined(__aarch64__) && defined(__ARM_NEON)
      if (kHasDot) {
        QLinearBatchDotProd(tile_mat, u_q, &u_s, 1, tile_scores);
      } else
#endif
      {
        for (size_t i = 0; i < tile_n; ++i) {
          const int8_t* wr = tile_mat.q + i * hdr_.embed_dim;
          int32_t acc = 0;
          for (size_t c = 0; c < hdr_.embed_dim; ++c) acc += wr[c] * u_q[c];
          tile_scores[i] =
              static_cast<float>(acc) * (u_s * Fp16ToFp32(tile_mat.scale_fp16[i]));
        }
      }

      for (size_t i = 0; i < tile_n; ++i) {
        const uint32_t w2 = static_cast<uint32_t>(r0 + i);
        if (w2 == hdr_.pad_id || w2 == hdr_.bos_id || w2 == hdr_.eos_id ||
            w2 == hdr_.unk_id || w2 == hdr_.comma_id) {
          continue;
        }
        const float raw_l = tile_scores[i] + Fp16ToFp32(vocab_bias_fp16_[w2]);
        if (raw_l > max_logit) {
          sum_exp = (max_logit <= -1e8f)
                        ? 1.0
                        : (sum_exp * std::exp(static_cast<double>(max_logit - raw_l)) + 1.0);
          max_logit = raw_l;
        } else if (raw_l > max_logit - 25.0f) {
          sum_exp += std::exp(static_cast<double>(raw_l - max_logit));
        }

        if (w2 == seed->token_id || (AssocFlagsById(w2) & kLmAssocFlagStopword)) {
          continue;
        }
        if (n_cands < kRollCandCap) {
          top_cands[n_cands++] = {w2, raw_l};
          if (n_cands == kRollCandCap) {
            std::make_heap(top_cands, top_cands + n_cands, roll_min_cmp);
          }
        } else if (raw_l > top_cands[0].raw_logit) {
          std::pop_heap(top_cands, top_cands + n_cands, roll_min_cmp);
          top_cands[n_cands - 1] = {w2, raw_l};
          std::push_heap(top_cands, top_cands + n_cands, roll_min_cmp);
        }
      }
    }

    const float log_z_guard =
        (max_logit > 0.35f)
            ? (max_logit + static_cast<float>(std::log(std::max(sum_exp, 1e-12))))
            : 0.0f;
    std::sort(top_cands, top_cands + n_cands, roll_min_cmp);

    uint32_t best_w2 = hdr_.unk_id;
    float best_lp = -1.65f;
    for (size_t i = 0; i < n_cands; ++i) {
      const float lp = top_cands[i].raw_logit - log_z_guard;
      if (lp <= best_lp) break;
      const std::string w2_s = GetTokenString(top_cands[i].vid);
      const size_t cps2 = CountUtf8Codepoints(w2_s);
      if (cps2 < 2 || cps2 > 3 || is_modal_particle(w2_s)) {
        continue;
      }
      best_lp = lp;
      best_w2 = top_cands[i].vid;
      break;
    }
    if (best_w2 == hdr_.unk_id) continue;

    const std::string w2_str = GetTokenString(best_w2);
    const std::string full = seed->text + w2_str;
    if (CountUtf8Codepoints(full) > 5) continue;
    NeuralCandidate pc;
    pc.text = full;
    pc.token_id = best_w2;
    pc.prefix_token_id = seed->token_id;
    pc.logp = seed->logp + 0.85f * std::min(-0.45f, best_lp);
    pc.unigram_logp = seed->unigram_logp + UnigramById(best_w2);
    pc.assoc_utility =
        0.5f * (seed->assoc_utility + AssocUtilityById(best_w2));
    pc.assoc_flags = kLmAssocFlagConversationalPhrase;
    pc.has_assoc_utility = seed->has_assoc_utility;
    out_phrases->push_back(std::move(pc));
  }

  std::sort(out_phrases->begin(), out_phrases->end(),
            [](const NeuralCandidate& a, const NeuralCandidate& b) { return a.logp > b.logp; });
  if (out_phrases->size() > max_out) out_phrases->resize(max_out);
  return !out_phrases->empty();
}

bool Lm3Model::ScoreVocabSubsetForContext(std::string_view cleaned_simplified_ctx,
                                          const uint32_t* vocab_ids,
                                          size_t count,
                                          bool use_tier2,
                                          float* out_logps) {
  if (!loaded_ || !vocab_ids || !out_logps || count == 0)
    return false;
  ContextKvSlot* slot = EnsureContextKv(cleaned_simplified_ctx, use_tier2);
  if (!slot)
    return false;
  const int8_t* u_q = use_tier2 ? slot->u2_q : slot->u1_q;
  const float u_s = use_tier2 ? slot->u2_scale : slot->u1_scale;
  for (size_t i = 0; i < count; ++i) {
    out_logps[i] = ScoreTokenIdWithU(u_q, u_s, vocab_ids[i]);
  }
  return true;
}

}  // namespace rime::lm
