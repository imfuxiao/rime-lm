// Copyright RIME Developers. Distributed under the BSD License.

#include "gru_model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <utility>
#include "lm_text_utils.h"

#if defined(_WIN32)
#include <malloc.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#endif

#if defined(__APPLE__) && defined(__aarch64__)
#include <sys/sysctl.h>
#elif defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace rime::lm {

namespace {

int32_t DotI8Scalar(const int8_t* a, const int8_t* b, size_t n) {
  int32_t acc = 0;
  for (size_t i = 0; i < n; ++i) {
    acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  }
  return acc;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
int32_t DotI8NeonBaseline(const int8_t* a, const int8_t* b, size_t n) {
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    int8x16_t va = vld1q_s8(a + i);
    int8x16_t vb = vld1q_s8(b + i);
    int16x8_t p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
    int16x8_t p_hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
    acc0 = vpadalq_s16(acc0, p_lo);
    acc1 = vpadalq_s16(acc1, p_hi);
  }
  int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
  for (; i < n; ++i) {
    sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  }
  return sum;
}

__attribute__((target("dotprod"))) int32_t DotI8NeonDotProd(const int8_t* a,
                                                            const int8_t* b,
                                                            size_t n) {
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    int8x16_t va0 = vld1q_s8(a + i);
    int8x16_t vb0 = vld1q_s8(b + i);
    int8x16_t va1 = vld1q_s8(a + i + 16);
    int8x16_t vb1 = vld1q_s8(b + i + 16);
    acc0 = vdotq_s32(acc0, va0, vb0);
    acc1 = vdotq_s32(acc1, va1, vb1);
  }
  for (; i + 16 <= n; i += 16) {
    int8x16_t va = vld1q_s8(a + i);
    int8x16_t vb = vld1q_s8(b + i);
    acc0 = vdotq_s32(acc0, va, vb);
  }
  int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
  for (; i < n; ++i) {
    sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  }
  return sum;
}

__attribute__((target("dotprod"))) void GemvI8RowsDotProd(
    const int8_t* w_q,
    const uint16_t* w_scale_fp16,
    const uint16_t* bias_fp16,
    const float* bias_fp32,
    const int8_t* x_q,
    float x_scale,
    size_t rows,
    size_t cols,
    float* out) {
  for (size_t r = 0; r < rows; ++r) {
    const int8_t* row = w_q + r * cols;
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    size_t i = 0;
    for (; i + 32 <= cols; i += 32) {
      int8x16_t va0 = vld1q_s8(row + i);
      int8x16_t vb0 = vld1q_s8(x_q + i);
      int8x16_t va1 = vld1q_s8(row + i + 16);
      int8x16_t vb1 = vld1q_s8(x_q + i + 16);
      acc0 = vdotq_s32(acc0, va0, vb0);
      acc1 = vdotq_s32(acc1, va1, vb1);
    }
    for (; i + 16 <= cols; i += 16) {
      int8x16_t va = vld1q_s8(row + i);
      int8x16_t vb = vld1q_s8(x_q + i);
      acc0 = vdotq_s32(acc0, va, vb);
    }
    int32_t dot = vaddvq_s32(vaddq_s32(acc0, acc1));
    for (; i < cols; ++i) {
      dot += static_cast<int32_t>(row[i]) * static_cast<int32_t>(x_q[i]);
    }
    const float b = bias_fp32 ? bias_fp32[r]
                              : (bias_fp16 ? Fp16ToFp32(bias_fp16[r]) : 0.0f);
    out[r] =
        static_cast<float>(dot) * (Fp16ToFp32(w_scale_fp16[r]) * x_scale) + b;
  }
}

void GemvI8RowsNeonBaseline(const int8_t* w_q,
                            const uint16_t* w_scale_fp16,
                            const uint16_t* bias_fp16,
                            const float* bias_fp32,
                            const int8_t* x_q,
                            float x_scale,
                            size_t rows,
                            size_t cols,
                            float* out) {
  for (size_t r = 0; r < rows; ++r) {
    const int8_t* row = w_q + r * cols;
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    size_t i = 0;
    for (; i + 16 <= cols; i += 16) {
      int8x16_t va = vld1q_s8(row + i);
      int8x16_t vb = vld1q_s8(x_q + i);
      int16x8_t p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
      int16x8_t p_hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
      acc0 = vpadalq_s16(acc0, p_lo);
      acc1 = vpadalq_s16(acc1, p_hi);
    }
    int32_t dot = vaddvq_s32(vaddq_s32(acc0, acc1));
    for (; i < cols; ++i) {
      dot += static_cast<int32_t>(row[i]) * static_cast<int32_t>(x_q[i]);
    }
    const float b = bias_fp32 ? bias_fp32[r]
                              : (bias_fp16 ? Fp16ToFp32(bias_fp16[r]) : 0.0f);
    out[r] =
        static_cast<float>(dot) * (Fp16ToFp32(w_scale_fp16[r]) * x_scale) + b;
  }
}
#endif

void GemvI8RowsDispatch(KernelBackend backend,
                        const int8_t* w_q,
                        const uint16_t* w_scale_fp16,
                        const uint16_t* bias_fp16,
                        const float* bias_fp32,
                        const int8_t* x_q,
                        float x_scale,
                        size_t rows,
                        size_t cols,
                        float* out) {
#if defined(__aarch64__) && defined(__ARM_NEON)
  if (backend == KernelBackend::kNeonDotProd) {
    GemvI8RowsDotProd(w_q, w_scale_fp16, bias_fp16, bias_fp32, x_q, x_scale,
                      rows, cols, out);
    return;
  }
  if (backend == KernelBackend::kNeonBaseline) {
    GemvI8RowsNeonBaseline(w_q, w_scale_fp16, bias_fp16, bias_fp32, x_q,
                           x_scale, rows, cols, out);
    return;
  }
#else
  (void)backend;
#endif
  for (size_t r = 0; r < rows; ++r) {
    const int32_t dot = DotI8Scalar(w_q + r * cols, x_q, cols);
    const float b = bias_fp32 ? bias_fp32[r]
                              : (bias_fp16 ? Fp16ToFp32(bias_fp16[r]) : 0.0f);
    out[r] =
        static_cast<float>(dot) * (Fp16ToFp32(w_scale_fp16[r]) * x_scale) + b;
  }
}

float QuantizeSymmetricInt8(const float* x, size_t n, int8_t* out_q) {
  float max_abs = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    float a = std::fabs(x[i]);
    if (a > max_abs)
      max_abs = a;
  }
  if (max_abs < 1e-12f || !std::isfinite(max_abs)) {
    std::memset(out_q, 0, n);
    return 0.0f;
  }
  const float scale = max_abs / 127.0f;
  const float inv_scale = 127.0f / max_abs;
  for (size_t i = 0; i < n; ++i) {
    // nearbyintf uses round-to-nearest-even matching NumPy np.rint /
    // torch.round.
    int q = static_cast<int>(std::nearbyintf(x[i] * inv_scale));
    if (q > 127)
      q = 127;
    if (q < -127)
      q = -127;
    out_q[i] = static_cast<int8_t>(q);
  }
  return scale;
}

inline float Sigmoid(float x) {
  if (x >= 0.0f) {
    float e = std::exp(-x);
    return 1.0f / (1.0f + e);
  }
  float e = std::exp(x);
  return e / (1.0f + e);
}

bool CheckRange(uint64_t offset,
                uint64_t bytes,
                uint64_t file_size,
                bool need_align64) {
  if (need_align64 && (offset & 63u) != 0)
    return false;
  if (offset < sizeof(LmModelHeader))
    return false;
  if (bytes > file_size || offset > file_size - bytes)
    return false;
  return true;
}

struct CrcCacheEntry {
  uint64_t file_size = 0;
  int64_t mtime_ns = 0;
  uint32_t crc32 = 0;
};

std::mutex& CrcCacheMutex() {
  static std::mutex m;
  return m;
}

std::unordered_map<std::string, CrcCacheEntry>& CrcCacheMap() {
  static std::unordered_map<std::string, CrcCacheEntry> cache;
  return cache;
}

int64_t QueryMtimeNs(const rime::path& p) {
#if defined(_WIN32)
  std::error_code ec;
  auto ft = std::filesystem::last_write_time(p, ec);
  if (ec)
    return 0;
  return static_cast<int64_t>(ft.time_since_epoch().count());
#else
  struct stat st{};
  if (::stat(p.c_str(), &st) != 0)
    return 0;
#if defined(__APPLE__)
  return static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
         static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
  return static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
         static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
#endif
}

bool LookupCharMap(const LmCharMapPair* pairs,
                   uint16_t count,
                   uint16_t src,
                   uint16_t* dst) {
  if (!pairs || count == 0)
    return false;
  size_t lo = 0;
  size_t hi = count;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1);
    if (pairs[mid].src_bmp < src) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo < count && pairs[lo].src_bmp == src) {
    *dst = pairs[lo].dst_bmp;
    return true;
  }
  return false;
}

int ComparePhraseKey(const uint16_t a[4], const uint16_t b[4]) {
  for (int i = 0; i < 4; ++i) {
    if (a[i] < b[i])
      return -1;
    if (a[i] > b[i])
      return 1;
  }
  return 0;
}

const LmS2tPhraseEntry* LookupS2tPhrase(const LmS2tPhraseEntry* entries,
                                        uint16_t count,
                                        const uint16_t key[4]) {
  if (!entries || count == 0)
    return nullptr;
  size_t lo = 0;
  size_t hi = count;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1);
    if (ComparePhraseKey(entries[mid].src_bmp, key) < 0) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo < count && ComparePhraseKey(entries[lo].src_bmp, key) == 0) {
    return &entries[lo];
  }
  return nullptr;
}

bool IsCharMapStrictlySorted(const LmCharMapPair* pairs, uint16_t count) {
  for (uint16_t i = 1; i < count; ++i) {
    if (pairs[i - 1].src_bmp >= pairs[i].src_bmp)
      return false;
  }
  return true;
}

bool IsPhraseTableStrictlySorted(const LmS2tPhraseEntry* entries,
                                 uint16_t count) {
  for (uint16_t i = 1; i < count; ++i) {
    if (ComparePhraseKey(entries[i - 1].src_bmp, entries[i].src_bmp) >= 0) {
      return false;
    }
  }
  return true;
}

}  // namespace

GruModel::~GruModel() {
  Unload();
}

KernelBackend GruModel::DetectBestKernelBackend() {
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

bool GruModel::SetKernelBackendForTesting(KernelBackend backend) {
  switch (backend) {
    case KernelBackend::kScalar:
      backend_ = KernelBackend::kScalar;
      dot_fn_ = &DotI8Scalar;
      return true;
    case KernelBackend::kNeonBaseline:
#if defined(__aarch64__) && defined(__ARM_NEON)
      backend_ = KernelBackend::kNeonBaseline;
      dot_fn_ = &DotI8NeonBaseline;
      return true;
#else
      return false;
#endif
    case KernelBackend::kNeonDotProd:
#if defined(__aarch64__) && defined(__ARM_NEON)
      if (DetectBestKernelBackend() == KernelBackend::kNeonDotProd) {
        backend_ = KernelBackend::kNeonDotProd;
        dot_fn_ = &DotI8NeonDotProd;
        return true;
      }
      return false;
#else
      return false;
#endif
  }
  return false;
}

size_t GruModel::cached_context_count_for_testing() const {
  if (!arena_)
    return 0;
  size_t n = 0;
  for (size_t i = 0; i < kContextCacheSlots; ++i) {
    if (arena_->slots[i].valid)
      ++n;
  }
  return n;
}

bool GruModel::VerifyAndCheckCrc(const rime::path& path,
                                 const uint8_t* base,
                                 size_t file_size,
                                 uint32_t expected_crc32) {
  std::error_code ec;
  std::string canonical = std::filesystem::weakly_canonical(path, ec).string();
  if (canonical.empty())
    canonical = path.to_utf8_string();
  const int64_t mtime_ns = QueryMtimeNs(path);

  {
    std::lock_guard<std::mutex> lock(CrcCacheMutex());
    auto it = CrcCacheMap().find(canonical);
    if (it != CrcCacheMap().end() && it->second.file_size == file_size &&
        it->second.mtime_ns == mtime_ns && it->second.crc32 == expected_crc32) {
      return true;
    }
  }

  const uint32_t computed = Crc32Ieee(base + sizeof(LmModelHeader),
                                      file_size - sizeof(LmModelHeader));
  if (computed != expected_crc32) {
    return false;
  }

  {
    std::lock_guard<std::mutex> lock(CrcCacheMutex());
    CrcCacheMap()[canonical] = CrcCacheEntry{static_cast<uint64_t>(file_size),
                                             mtime_ns, expected_crc32};
  }
  return true;
}

bool GruModel::EnsureArenaAllocated() {
  if (arena_)
    return true;
#if defined(_WIN32)
  void* ptr = _aligned_malloc(sizeof(LmArena), 64);
  if (!ptr)
    return false;
  std::memset(ptr, 0, sizeof(LmArena));
  arena_ = static_cast<LmArena*>(ptr);
#else
  void* ptr = ::mmap(nullptr, sizeof(LmArena), PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (ptr == MAP_FAILED)
    return false;
  arena_ = static_cast<LmArena*>(ptr);
#endif
  return true;
}

void GruModel::FreeArena() {
  if (!arena_)
    return;
#if defined(_WIN32)
  _aligned_free(arena_);
#else
  ::munmap(arena_, sizeof(LmArena));
#endif
  arena_ = nullptr;
}

bool GruModel::Load(const rime::path& model_path) {
  if (model_path.empty())
    return false;
  if (loaded_ && model_path_ == model_path) {
    return true;
  }
  Unload();

  std::error_code ec;
  if (!std::filesystem::is_regular_file(model_path, ec)) {
    return false;
  }

  auto mapped = std::make_unique<ReadOnlyModelFile>(model_path);
  if (!mapped->Open()) {
    return false;
  }
  const uint8_t* base = mapped->data();
  const size_t file_size = mapped->size();
  if (!base || file_size < sizeof(LmModelHeader)) {
    return false;
  }

  LmModelHeader hdr{};
  std::memcpy(&hdr, base, sizeof(LmModelHeader));
  if (std::memcmp(hdr.magic, kLmModelMagic, sizeof(kLmModelMagic)) != 0 ||
      hdr.version != kLmModelVersion || hdr.endian != kLmModelEndian ||
      hdr.total_file_size != file_size) {
    return false;
  }
  if ((hdr.flags & kLmFlagPerChannelInt8) == 0 ||
      (hdr.flags & kLmFlagWeightTied) == 0) {
    return false;
  }
  if (hdr.vocab_size < 8u || hdr.vocab_size > kLmDefaultVocabSize ||
      hdr.embed_dim != kLmEmbedDim || hdr.hidden_dim != kLmHiddenDim ||
      hdr.num_layers != kLmNumLayers) {
    return false;
  }

  // Validate all section bounds (64B aligned, no integer overflow, pairwise
  // non-overlapping).
  const uint64_t V = hdr.vocab_size;
  const uint64_t E = hdr.embed_dim;
  const uint64_t H = hdr.hidden_dim;
  std::array<std::pair<uint64_t, uint64_t>, 8> sections{};
  size_t section_count = 0;
  auto record_section = [&](uint64_t begin, uint64_t bytes) {
    if (bytes > 0 && section_count < sections.size()) {
      sections[section_count++] = {begin, begin + bytes};
    }
  };

  if (hdr.trie_size == 0 ||
      !CheckRange(hdr.trie_offset, hdr.trie_size, file_size, true)) {
    return false;
  }
  record_section(hdr.trie_offset, hdr.trie_size);

  const uint64_t stats_bias_bytes = AlignUp64(V * sizeof(uint16_t));
  const uint64_t stats_total = stats_bias_bytes + V * sizeof(uint16_t);
  if (!CheckRange(hdr.vocab_stats_offset, stats_total, file_size, true)) {
    return false;
  }
  record_section(hdr.vocab_stats_offset, stats_total);

  const uint64_t vocab_q_bytes = AlignUp64(V * E * sizeof(int8_t));
  const uint64_t vocab_mat_total = vocab_q_bytes + V * sizeof(uint16_t);
  if (!CheckRange(hdr.vocab_matrix_offset, vocab_mat_total, file_size, true)) {
    return false;
  }
  record_section(hdr.vocab_matrix_offset, vocab_mat_total);

  uint64_t gru_cur = hdr.gru_layers_offset;
  if ((gru_cur & 63u) != 0)
    return false;
  GruLayerPtrs parsed_layers[kLmNumLayers]{};
  for (uint32_t l = 0; l < kLmNumLayers; ++l) {
    const uint64_t in_dim = (l == 0) ? E : H;
    const uint64_t out_dim = 3u * H;
    const uint64_t wih_q_bytes = AlignUp64(out_dim * in_dim);
    const uint64_t wih_s_bytes = AlignUp64(out_dim * sizeof(uint16_t));
    const uint64_t bih_bytes = AlignUp64(out_dim * sizeof(float));
    const uint64_t whh_q_bytes = AlignUp64(out_dim * H);
    const uint64_t whh_s_bytes = AlignUp64(out_dim * sizeof(uint16_t));
    const uint64_t bhh_bytes = AlignUp64(out_dim * sizeof(float));
    const uint64_t layer_bytes = wih_q_bytes + wih_s_bytes + bih_bytes +
                                 whh_q_bytes + whh_s_bytes + bhh_bytes;
    if (!CheckRange(gru_cur, layer_bytes, file_size, true)) {
      return false;
    }
    uint64_t p = gru_cur;
    parsed_layers[l].in_dim = static_cast<uint32_t>(in_dim);
    parsed_layers[l].w_ih_q = reinterpret_cast<const int8_t*>(base + p);
    p += wih_q_bytes;
    parsed_layers[l].w_ih_scale = reinterpret_cast<const uint16_t*>(base + p);
    p += wih_s_bytes;
    parsed_layers[l].b_ih = reinterpret_cast<const float*>(base + p);
    p += bih_bytes;
    parsed_layers[l].w_hh_q = reinterpret_cast<const int8_t*>(base + p);
    p += whh_q_bytes;
    parsed_layers[l].w_hh_scale = reinterpret_cast<const uint16_t*>(base + p);
    p += whh_s_bytes;
    parsed_layers[l].b_hh = reinterpret_cast<const float*>(base + p);
    p += bhh_bytes;
    gru_cur = p;
  }
  record_section(hdr.gru_layers_offset, gru_cur - hdr.gru_layers_offset);

  const uint64_t proj_q_bytes = AlignUp64(E * H);
  const uint64_t proj_total = proj_q_bytes + E * sizeof(uint16_t);
  if (!CheckRange(hdr.proj_out_offset, proj_total, file_size, true)) {
    return false;
  }
  record_section(hdr.proj_out_offset, proj_total);

  const uint64_t norm_bytes = E * sizeof(float);
  if (!CheckRange(hdr.norm_offset, norm_bytes, file_size, true)) {
    return false;
  }
  record_section(hdr.norm_offset, norm_bytes);

  const LmCharMapPair* s2t_pairs = nullptr;
  const LmCharMapPair* t2s_pairs = nullptr;
  uint16_t s2t_count = 0;
  uint16_t t2s_count = 0;
  if ((hdr.flags & kLmFlagHasS2tTable) != 0 && hdr.s2t_table_offset != 0 &&
      (hdr.s2t_pair_count > 0 || hdr.t2s_pair_count > 0)) {
    const uint64_t s2t_bytes = AlignUp64(
        static_cast<uint64_t>(hdr.s2t_pair_count) * sizeof(LmCharMapPair));
    const uint64_t t2s_bytes =
        static_cast<uint64_t>(hdr.t2s_pair_count) * sizeof(LmCharMapPair);
    if (!CheckRange(hdr.s2t_table_offset, s2t_bytes + t2s_bytes, file_size,
                    true)) {
      return false;
    }
    record_section(hdr.s2t_table_offset, s2t_bytes + t2s_bytes);
    if (hdr.s2t_pair_count > 0) {
      s2t_pairs =
          reinterpret_cast<const LmCharMapPair*>(base + hdr.s2t_table_offset);
      s2t_count = hdr.s2t_pair_count;
      if (!IsCharMapStrictlySorted(s2t_pairs, s2t_count)) {
        return false;
      }
    }
    if (hdr.t2s_pair_count > 0) {
      t2s_pairs = reinterpret_cast<const LmCharMapPair*>(
          base + hdr.s2t_table_offset + s2t_bytes);
      t2s_count = hdr.t2s_pair_count;
      if (!IsCharMapStrictlySorted(t2s_pairs, t2s_count)) {
        return false;
      }
    }
  }

  const LmS2tPhraseEntry* s2t_phrases = nullptr;
  uint16_t phrase_count = 0;
  if (hdr.s2t_phrase_offset != 0 && hdr.s2t_phrase_count > 0) {
    const uint64_t phrase_bytes =
        static_cast<uint64_t>(hdr.s2t_phrase_count) * sizeof(LmS2tPhraseEntry);
    if (!CheckRange(hdr.s2t_phrase_offset, phrase_bytes, file_size, true)) {
      return false;
    }
    record_section(hdr.s2t_phrase_offset, phrase_bytes);
    s2t_phrases =
        reinterpret_cast<const LmS2tPhraseEntry*>(base + hdr.s2t_phrase_offset);
    phrase_count = hdr.s2t_phrase_count;
    if (!IsPhraseTableStrictlySorted(s2t_phrases, phrase_count)) {
      return false;
    }
  }

  // Verify all active section intervals are pairwise non-overlapping.
  std::sort(sections.begin(),
            sections.begin() + static_cast<ptrdiff_t>(section_count));
  for (size_t i = 1; i < section_count; ++i) {
    if (sections[i - 1].second > sections[i].first) {
      return false;
    }
  }

  if (!VerifyAndCheckCrc(model_path, base, file_size, hdr.file_crc32)) {
    return false;
  }

  // Map embedded marisa::Trie and resolve special token IDs once.
  marisa::Trie trie;
  try {
    trie.map(base + hdr.trie_offset, static_cast<size_t>(hdr.trie_size));
  } catch (const std::exception&) {
    return false;
  }
  if (trie.size() != hdr.vocab_size) {
    return false;
  }

  auto lookup_special = [&](const char* sym, uint16_t* out_id) -> bool {
    model_agent_.set_query(sym, std::strlen(sym));
    if (!trie.lookup(model_agent_))
      return false;
    const size_t id = model_agent_.key().id();
    if (id >= hdr.vocab_size)
      return false;
    *out_id = static_cast<uint16_t>(id);
    return true;
  };

  uint16_t pad_id = 0, bos_id = 0, eos_id = 0, unk_id = 0, comma_id = 0;
  if (!lookup_special("<PAD>", &pad_id) || !lookup_special("<BOS>", &bos_id) ||
      !lookup_special("<EOS>", &eos_id) || !lookup_special("<UNK>", &unk_id) ||
      !lookup_special("\xEF\xBC\x8C", &comma_id)) {
    return false;
  }

  file_ = std::move(mapped);
  vocab_trie_.swap(trie);
  model_path_ = model_path;
  vocab_size_ = hdr.vocab_size;
  embed_dim_ = hdr.embed_dim;
  hidden_dim_ = hdr.hidden_dim;
  num_layers_ = hdr.num_layers;
  pad_id_ = pad_id;
  bos_id_ = bos_id;
  eos_id_ = eos_id;
  unk_id_ = unk_id;
  comma_id_ = comma_id;

  vocab_bias_fp16_ =
      reinterpret_cast<const uint16_t*>(base + hdr.vocab_stats_offset);
  unigram_logp_fp16_ = reinterpret_cast<const uint16_t*>(
      base + hdr.vocab_stats_offset + stats_bias_bytes);
  vocab_q_ = reinterpret_cast<const int8_t*>(base + hdr.vocab_matrix_offset);
  vocab_scale_fp16_ = reinterpret_cast<const uint16_t*>(
      base + hdr.vocab_matrix_offset + vocab_q_bytes);
  for (uint32_t l = 0; l < kLmNumLayers; ++l) {
    gru_layers_[l] = parsed_layers[l];
  }
  proj_out_q_ = reinterpret_cast<const int8_t*>(base + hdr.proj_out_offset);
  proj_out_scale_fp16_ = reinterpret_cast<const uint16_t*>(
      base + hdr.proj_out_offset + proj_q_bytes);
  rms_norm_weight_ = reinterpret_cast<const float*>(base + hdr.norm_offset);

  s2t_pairs_ = s2t_pairs;
  s2t_pair_count_ = s2t_count;
  t2s_pairs_ = t2s_pairs;
  t2s_pair_count_ = t2s_count;
  s2t_phrases_ = s2t_phrases;
  s2t_phrase_count_ = phrase_count;

  ++model_generation_;
  loaded_ = true;

  const KernelBackend best = DetectBestKernelBackend();
  SetKernelBackendForTesting(best);
  return true;
}

void GruModel::Unload() {
  loaded_ = false;
  FreeArena();
  model_agent_.clear();
  vocab_trie_.clear();
  file_.reset();
  model_path_.clear();
  vocab_size_ = 0;
  vocab_bias_fp16_ = nullptr;
  unigram_logp_fp16_ = nullptr;
  vocab_q_ = nullptr;
  vocab_scale_fp16_ = nullptr;
  for (auto& layer : gru_layers_)
    layer = GruLayerPtrs{};
  proj_out_q_ = nullptr;
  proj_out_scale_fp16_ = nullptr;
  rms_norm_weight_ = nullptr;
  s2t_pairs_ = nullptr;
  s2t_pair_count_ = 0;
  t2s_pairs_ = nullptr;
  t2s_pair_count_ = 0;
  s2t_phrases_ = nullptr;
  s2t_phrase_count_ = 0;
}

std::string_view GruModel::ConvertT2SToBuffer(std::string_view input,
                                              char* out_buf,
                                              size_t out_cap) const {
  if (input.empty() || !t2s_pairs_ || t2s_pair_count_ == 0) {
    return input;
  }
  if (!out_buf || out_cap == 0)
    return {};
  size_t pos = 0;
  size_t out_len = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(input, &pos, &cp)) {
    uint32_t emit = cp;
    if (cp <= 0xFFFFu) {
      uint16_t mapped = 0;
      if (LookupCharMap(t2s_pairs_, t2s_pair_count_, static_cast<uint16_t>(cp),
                        &mapped)) {
        emit = mapped;
      }
    }
    const size_t n =
        EncodeUtf8ToBuffer(emit, out_buf + out_len, out_cap - out_len);
    if (n == 0)
      break;
    out_len += n;
  }
  return std::string_view(out_buf, out_len);
}

std::string_view GruModel::ConvertS2TToBuffer(std::string_view input,
                                              char* out_buf,
                                              size_t out_cap) const {
  if (input.empty() || (!s2t_pairs_ && !s2t_phrases_)) {
    return input;
  }
  if (!out_buf || out_cap == 0)
    return {};

  std::array<uint32_t, 64> cps{};
  size_t n_cps = 0;
  size_t pos = 0;
  uint32_t cp = 0;
  while (n_cps < cps.size() && DecodeNextUtf8(input, &pos, &cp)) {
    cps[n_cps++] = cp;
  }

  size_t out_len = 0;
  size_t i = 0;
  while (i < n_cps) {
    bool matched_phrase = false;
    if (s2t_phrases_ && s2t_phrase_count_ > 0 && i + 1 < n_cps) {
      const size_t max_len = std::min<size_t>(4u, n_cps - i);
      for (size_t len = max_len; len >= 2; --len) {
        uint16_t key[4] = {0, 0, 0, 0};
        bool all_bmp = true;
        for (size_t k = 0; k < len; ++k) {
          if (cps[i + k] > 0xFFFFu) {
            all_bmp = false;
            break;
          }
          key[k] = static_cast<uint16_t>(cps[i + k]);
        }
        if (!all_bmp)
          continue;
        if (const auto* entry =
                LookupS2tPhrase(s2t_phrases_, s2t_phrase_count_, key)) {
          bool fit = true;
          for (size_t k = 0; k < len; ++k) {
            const size_t n = EncodeUtf8ToBuffer(
                entry->dst_bmp[k], out_buf + out_len, out_cap - out_len);
            if (n == 0) {
              fit = false;
              break;
            }
            out_len += n;
          }
          if (!fit)
            return std::string_view(out_buf, out_len);
          i += len;
          matched_phrase = true;
          break;
        }
      }
    }
    if (matched_phrase)
      continue;

    uint32_t emit = cps[i];
    if (emit <= 0xFFFFu && s2t_pairs_ && s2t_pair_count_ > 0) {
      uint16_t mapped = 0;
      if (LookupCharMap(s2t_pairs_, s2t_pair_count_,
                        static_cast<uint16_t>(emit), &mapped)) {
        emit = mapped;
      }
    }
    const size_t n =
        EncodeUtf8ToBuffer(emit, out_buf + out_len, out_cap - out_len);
    if (n == 0)
      break;
    out_len += n;
    ++i;
  }
  return std::string_view(out_buf, out_len);
}

std::string GruModel::ConvertT2S(std::string_view input) const {
  if (input.empty() || !t2s_pairs_ || t2s_pair_count_ == 0) {
    return std::string(input);
  }
  std::string out;
  out.reserve(input.size());
  size_t pos = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(input, &pos, &cp)) {
    if (cp <= 0xFFFFu) {
      uint16_t mapped = 0;
      if (LookupCharMap(t2s_pairs_, t2s_pair_count_, static_cast<uint16_t>(cp),
                        &mapped)) {
        EncodeUtf8(mapped, &out);
        continue;
      }
    }
    EncodeUtf8(cp, &out);
  }
  return out;
}

std::string GruModel::ConvertS2T(std::string_view input) const {
  if (input.empty() || (!s2t_pairs_ && !s2t_phrases_)) {
    return std::string(input);
  }
  // Stack fast path for inputs <= 64 codepoints (0 heap temp vector).
  std::array<uint32_t, 64> stack_cps{};
  std::vector<uint32_t> heap_cps;
  size_t n_cps = 0;
  bool use_heap = false;
  size_t pos = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(input, &pos, &cp)) {
    if (!use_heap) {
      if (n_cps < stack_cps.size()) {
        stack_cps[n_cps++] = cp;
      } else {
        heap_cps.reserve(input.size() / 2 + 8);
        heap_cps.assign(stack_cps.begin(), stack_cps.end());
        heap_cps.push_back(cp);
        use_heap = true;
      }
    } else {
      heap_cps.push_back(cp);
    }
  }
  const uint32_t* cps = use_heap ? heap_cps.data() : stack_cps.data();
  const size_t total = use_heap ? heap_cps.size() : n_cps;

  std::string out;
  out.reserve(input.size() + 8);
  size_t i = 0;
  while (i < total) {
    bool matched_phrase = false;
    if (s2t_phrases_ && s2t_phrase_count_ > 0 && i + 1 < total) {
      const size_t max_len = std::min<size_t>(4u, total - i);
      for (size_t len = max_len; len >= 2; --len) {
        uint16_t key[4] = {0, 0, 0, 0};
        bool all_bmp = true;
        for (size_t k = 0; k < len; ++k) {
          if (cps[i + k] > 0xFFFFu) {
            all_bmp = false;
            break;
          }
          key[k] = static_cast<uint16_t>(cps[i + k]);
        }
        if (!all_bmp)
          continue;
        if (const auto* entry =
                LookupS2tPhrase(s2t_phrases_, s2t_phrase_count_, key)) {
          for (size_t k = 0; k < len; ++k) {
            EncodeUtf8(entry->dst_bmp[k], &out);
          }
          i += len;
          matched_phrase = true;
          break;
        }
      }
    }
    if (matched_phrase)
      continue;

    const uint32_t cur = cps[i];
    if (cur <= 0xFFFFu && s2t_pairs_ && s2t_pair_count_ > 0) {
      uint16_t mapped = 0;
      if (LookupCharMap(s2t_pairs_, s2t_pair_count_, static_cast<uint16_t>(cur),
                        &mapped)) {
        EncodeUtf8(mapped, &out);
        ++i;
        continue;
      }
    }
    EncodeUtf8(cur, &out);
    ++i;
  }
  return out;
}

bool GruModel::LooksTraditional(std::string_view input) const {
  if (input.empty() || !t2s_pairs_ || t2s_pair_count_ == 0)
    return false;
  size_t pos = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(input, &pos, &cp)) {
    if (cp <= 0xFFFFu) {
      uint16_t mapped = 0;
      if (LookupCharMap(t2s_pairs_, t2s_pair_count_, static_cast<uint16_t>(cp),
                        &mapped) &&
          mapped != static_cast<uint16_t>(cp)) {
        return true;
      }
    }
  }
  return false;
}

bool GruModel::LookupTokenId(std::string_view token, uint16_t* out_id) {
  if (!loaded_ || token.empty() || !out_id)
    return false;
  model_agent_.set_query(token.data(), token.size());
  if (!vocab_trie_.lookup(model_agent_))
    return false;
  const size_t id = model_agent_.key().id();
  if (id >= vocab_size_)
    return false;
  *out_id = static_cast<uint16_t>(id);
  return true;
}

bool GruModel::LookupTokenView(uint16_t token_id, std::string_view* out_view) {
  if (!loaded_ || token_id >= vocab_size_ || !out_view)
    return false;
  model_agent_.set_query(static_cast<size_t>(token_id));
  try {
    vocab_trie_.reverse_lookup(model_agent_);
    *out_view =
        std::string_view(model_agent_.key().ptr(), model_agent_.key().length());
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

std::string GruModel::GetTokenString(uint16_t token_id) {
  std::string_view view;
  if (!LookupTokenView(token_id, &view))
    return {};
  return std::string(view);
}

size_t GruModel::TokenizeFmm(std::string_view text,
                             uint16_t* out_ids,
                             size_t max_tokens) {
  if (!loaded_ || !out_ids || max_tokens == 0)
    return 0;
  size_t count = 0;
  size_t pos = 0;
  while (pos < text.size() && count < max_tokens) {
    std::string_view rem = text.substr(pos);
    model_agent_.set_query(rem.data(), rem.size());
    size_t best_len = 0;
    uint16_t best_id = unk_id_;
    while (vocab_trie_.common_prefix_search(model_agent_)) {
      const size_t len = model_agent_.key().length();
      const size_t id = model_agent_.key().id();
      if (len > best_len && id < vocab_size_) {
        best_len = len;
        best_id = static_cast<uint16_t>(id);
      }
    }
    if (best_len > 0) {
      out_ids[count++] = best_id;
      pos += best_len;
    } else {
      size_t next = pos;
      uint32_t cp = 0;
      DecodeNextUtf8(text, &next, &cp);
      if (IsCjkCodepoint(cp) || cp == 0xFF0Cu) {
        out_ids[count++] = unk_id_;
      }
      pos = next;
    }
  }
  return count;
}

std::vector<std::string> GruModel::SegmentWordsFmm(std::string_view text) {
  std::vector<std::string> words;
  if (!loaded_ || text.empty())
    return words;
  size_t pos = 0;
  while (pos < text.size()) {
    std::string_view rem = text.substr(pos);
    model_agent_.set_query(rem.data(), rem.size());
    size_t best_len = 0;
    while (vocab_trie_.common_prefix_search(model_agent_)) {
      const size_t len = model_agent_.key().length();
      if (len > best_len) {
        std::string_view cand = rem.substr(0, len);
        if (IsValidChineseTargetWord(cand, 1, 7, 23)) {
          best_len = len;
        }
      }
    }
    if (best_len > 0) {
      words.emplace_back(text.substr(pos, best_len));
      pos += best_len;
    } else {
      size_t next = pos;
      uint32_t cp = 0;
      DecodeNextUtf8(text, &next, &cp);
      if (IsCjkCodepoint(cp)) {
        words.emplace_back(text.substr(pos, next - pos));
      }
      pos = next;
    }
  }
  return words;
}

void GruModel::StepToken(uint16_t token_id,
                         uint16_t h_fp16[kLmNumLayers][kLmHiddenDim]) {
  auto& sc = arena_->scratch;
  const uint16_t safe_id = token_id < vocab_size_ ? token_id : unk_id_;

  for (uint32_t l = 0; l < kLmNumLayers; ++l) {
    const auto& layer = gru_layers_[l];
    const int8_t* x_q = nullptr;
    float x_scale = 0.0f;
    const size_t in_dim = layer.in_dim;

    if (l == 0) {
      x_q = vocab_q_ + static_cast<size_t>(safe_id) * kLmEmbedDim;
      x_scale = Fp16ToFp32(vocab_scale_fp16_[safe_id]);
    } else {
      // Layer 1 receives FP16-rounded h^(0)_t so cached incremental states
      // match bit-for-bit.
      for (uint32_t i = 0; i < kLmHiddenDim; ++i) {
        sc.h_curr[0][i] = Fp16ToFp32(h_fp16[0][i]);
      }
      x_scale = QuantizeSymmetricInt8(sc.h_curr[0], kLmHiddenDim, sc.act_q);
      x_q = sc.act_q;
    }

    // Compute g_x = W_ih * x + b_ih (3*H = 768 rows).
    constexpr size_t kGates = 3u * kLmHiddenDim;
    GemvI8RowsDispatch(backend_, layer.w_ih_q, layer.w_ih_scale, nullptr,
                       layer.b_ih, x_q, x_scale, kGates, in_dim, sc.gates_x);

    // Convert previous hidden h^(l)_{t-1} from FP16 and quantize dynamically.
    for (uint32_t i = 0; i < kLmHiddenDim; ++i) {
      sc.h_curr[l][i] = Fp16ToFp32(h_fp16[l][i]);
    }
    const float h_scale =
        QuantizeSymmetricInt8(sc.h_curr[l], kLmHiddenDim, sc.act_q);

    // Compute g_h = W_hh * h_prev + b_hh (768 rows).
    GemvI8RowsDispatch(backend_, layer.w_hh_q, layer.w_hh_scale, nullptr,
                       layer.b_hh, sc.act_q, h_scale, kGates, kLmHiddenDim,
                       sc.gates_h);

    // PyTorch GRU gate order: [0..H)=r, [H..2H)=z, [2H..3H)=n.
    for (uint32_t i = 0; i < kLmHiddenDim; ++i) {
      const float r_gate = Sigmoid(sc.gates_x[i] + sc.gates_h[i]);
      const float z_gate =
          Sigmoid(sc.gates_x[kLmHiddenDim + i] + sc.gates_h[kLmHiddenDim + i]);
      const float n_gate =
          std::tanh(sc.gates_x[2u * kLmHiddenDim + i] +
                    r_gate * sc.gates_h[2u * kLmHiddenDim + i]);
      const float h_new = (1.0f - z_gate) * n_gate + z_gate * sc.h_curr[l][i];
      h_fp16[l][i] = Fp32ToFp16(h_new);
    }
  }
}

void GruModel::ComputeProjectedU(const uint16_t h_top_fp16[kLmHiddenDim],
                                 int8_t out_u_q[kLmEmbedDim],
                                 float* out_u_scale) {
  auto& sc = arena_->scratch;
  for (uint32_t i = 0; i < kLmHiddenDim; ++i) {
    sc.h_curr[1][i] = Fp16ToFp32(h_top_fp16[i]);
  }
  const float h_scale =
      QuantizeSymmetricInt8(sc.h_curr[1], kLmHiddenDim, sc.act_q);

  GemvI8RowsDispatch(backend_, proj_out_q_, proj_out_scale_fp16_, nullptr,
                     nullptr, sc.act_q, h_scale, kLmEmbedDim, kLmHiddenDim,
                     sc.u_fp32);
  float sum_sq = 0.0f;
  for (uint32_t e = 0; e < kLmEmbedDim; ++e) {
    sum_sq += sc.u_fp32[e] * sc.u_fp32[e];
  }

  const float inv_rms =
      1.0f / std::sqrt(sum_sq / static_cast<float>(kLmEmbedDim) + 1e-5f);
  for (uint32_t e = 0; e < kLmEmbedDim; ++e) {
    sc.u_fp32[e] = sc.u_fp32[e] * inv_rms * rms_norm_weight_[e];
  }
  *out_u_scale = QuantizeSymmetricInt8(sc.u_fp32, kLmEmbedDim, out_u_q);
}

ContextCacheSlot* GruModel::FindCacheSlot(uint64_t key_hash) {
  for (size_t i = 0; i < kContextCacheSlots; ++i) {
    if (arena_->slots[i].valid && arena_->slots[i].key_hash == key_hash) {
      arena_->slots[i].lru_tick = ++arena_->scratch.lru_clock;
      return &arena_->slots[i];
    }
  }
  return nullptr;
}

ContextCacheSlot* GruModel::AllocateCacheSlot(uint64_t key_hash) {
  size_t victim = 0;
  uint32_t min_lru = UINT32_MAX;
  for (size_t i = 0; i < kContextCacheSlots; ++i) {
    if (!arena_->slots[i].valid) {
      victim = i;
      break;
    }
    if (arena_->slots[i].lru_tick < min_lru) {
      min_lru = arena_->slots[i].lru_tick;
      victim = i;
    }
  }
  auto* slot = &arena_->slots[victim];
  slot->key_hash = key_hash;
  slot->lru_tick = ++arena_->scratch.lru_clock;
  slot->valid = 1;
  return slot;
}

const ContextCacheSlot* GruModel::EnsureContextCached(
    std::string_view cleaned_simplified_ctx,
    bool allow_new_compute,
    bool* created_new) {
  if (created_new)
    *created_new = false;
  if (!loaded_ || !EnsureArenaAllocated())
    return nullptr;

  const uint64_t gen_seed =
      Fnv1a64(&model_generation_, sizeof(model_generation_));
  const uint64_t full_hash = Fnv1a64Str(cleaned_simplified_ctx, gen_seed);
  if (auto* hit = FindCacheSlot(full_hash)) {
    return hit;
  }
  if (!allow_new_compute) {
    return nullptr;
  }

  auto& sc = arena_->scratch;
  size_t n_tok = TokenizeFmm(cleaned_simplified_ctx, sc.token_ids, 128u);
  const size_t start_tok = n_tok > 32u ? (n_tok - 32u) : 0u;

  // Incremental prefix reuse: check if <BOS> or a shorter prefix state is
  // already cached (zero heap allocation via model_agent_ string_view).
  uint16_t h_state[kLmNumLayers][kLmHiddenDim];
  std::memset(h_state, 0, sizeof(h_state));

  size_t step_from = start_tok;
  bool seeded = false;

  if (n_tok > start_tok && start_tok == 0) {
    std::string_view last_tok;
    if (LookupTokenView(sc.token_ids[n_tok - 1], &last_tok) &&
        !last_tok.empty() && last_tok.size() <= cleaned_simplified_ctx.size() &&
        cleaned_simplified_ctx.substr(cleaned_simplified_ctx.size() -
                                      last_tok.size()) == last_tok) {
      std::string_view prev_ctx = cleaned_simplified_ctx.substr(
          0, cleaned_simplified_ctx.size() - last_tok.size());
      const uint64_t prev_hash = Fnv1a64Str(prev_ctx, gen_seed);
      if (auto* prev_slot = FindCacheSlot(prev_hash)) {
        std::memcpy(h_state, prev_slot->h_fp16, sizeof(h_state));
        step_from = n_tok - 1;
        seeded = true;
      }
    }
  }

  if (!seeded) {
    const uint64_t bos_hash = Fnv1a64Str("", gen_seed);
    if (!cleaned_simplified_ctx.empty()) {
      if (auto* bos_slot = FindCacheSlot(bos_hash)) {
        std::memcpy(h_state, bos_slot->h_fp16, sizeof(h_state));
        seeded = true;
      }
    }
    if (!seeded) {
      StepToken(bos_id_, h_state);
    }
  }

  for (size_t i = step_from; i < n_tok; ++i) {
    StepToken(sc.token_ids[i], h_state);
  }

  auto* slot = AllocateCacheSlot(full_hash);
  std::memcpy(slot->h_fp16, h_state, sizeof(h_state));
  ComputeProjectedU(slot->h_fp16[kLmNumLayers - 1], slot->u_q, &slot->u_scale);
  if (created_new)
    *created_new = true;
  return slot;
}

bool GruModel::ComputePredictionState(std::string_view cleaned_simplified_ctx,
                                      int8_t out_u_q[kLmEmbedDim],
                                      float* out_u_scale) {
  if (!loaded_ || !EnsureArenaAllocated())
    return false;

  auto& sc = arena_->scratch;
  const uint64_t gen_seed =
      Fnv1a64(&model_generation_, sizeof(model_generation_));
  const uint64_t full_hash = Fnv1a64Str(cleaned_simplified_ctx, gen_seed);

  // 1. Exact hit on dedicated prediction anchor.
  if (sc.last_pred_valid && sc.last_pred_ctx_hash == full_hash) {
    ComputeProjectedU(sc.h_pred_fp16[kLmNumLayers - 1], out_u_q, out_u_scale);
    return true;
  }

  // 2. Read-only hit in NeuralGrammar's 96-slot ContextStateCache (no
  // eviction).
  if (auto* hit = FindCacheSlot(full_hash)) {
    std::memcpy(sc.h_pred_fp16, hit->h_fp16, sizeof(sc.h_pred_fp16));
    sc.last_pred_ctx_hash = full_hash;
    sc.last_pred_valid = 1;
    std::memcpy(out_u_q, hit->u_q, kLmEmbedDim);
    *out_u_scale = hit->u_scale;
    return true;
  }

  // 3. Incremental 1-token stepping from h_pred_fp16 or cached prefix, never
  // allocating/evicting ContextStateCache slots.
  const size_t n_tok = TokenizeFmm(cleaned_simplified_ctx, sc.token_ids, 128u);
  const size_t start_tok = n_tok > 32u ? (n_tok - 32u) : 0u;

  uint16_t h_state[kLmNumLayers][kLmHiddenDim];
  std::memset(h_state, 0, sizeof(h_state));
  size_t step_from = start_tok;
  bool seeded = false;

  if (n_tok > start_tok && start_tok == 0) {
    std::string_view last_tok;
    if (LookupTokenView(sc.token_ids[n_tok - 1], &last_tok) &&
        !last_tok.empty() && last_tok.size() <= cleaned_simplified_ctx.size() &&
        cleaned_simplified_ctx.substr(cleaned_simplified_ctx.size() -
                                      last_tok.size()) == last_tok) {
      std::string_view prev_ctx = cleaned_simplified_ctx.substr(
          0, cleaned_simplified_ctx.size() - last_tok.size());
      const uint64_t prev_hash = Fnv1a64Str(prev_ctx, gen_seed);
      if (sc.last_pred_valid && sc.last_pred_ctx_hash == prev_hash) {
        std::memcpy(h_state, sc.h_pred_fp16, sizeof(h_state));
        step_from = n_tok - 1;
        seeded = true;
      } else if (auto* prev_slot = FindCacheSlot(prev_hash)) {
        std::memcpy(h_state, prev_slot->h_fp16, sizeof(h_state));
        step_from = n_tok - 1;
        seeded = true;
      }
    }
  }

  if (!seeded) {
    const uint64_t bos_hash = Fnv1a64Str("", gen_seed);
    if (!cleaned_simplified_ctx.empty()) {
      if (sc.last_pred_valid && sc.last_pred_ctx_hash == bos_hash) {
        std::memcpy(h_state, sc.h_pred_fp16, sizeof(h_state));
        seeded = true;
      } else if (auto* bos_slot = FindCacheSlot(bos_hash)) {
        std::memcpy(h_state, bos_slot->h_fp16, sizeof(h_state));
        seeded = true;
      }
    }
    if (!seeded) {
      StepToken(bos_id_, h_state);
    }
  }

  for (size_t i = step_from; i < n_tok; ++i) {
    StepToken(sc.token_ids[i], h_state);
  }

  std::memcpy(sc.h_pred_fp16, h_state, sizeof(sc.h_pred_fp16));
  sc.last_pred_ctx_hash = full_hash;
  sc.last_pred_valid = 1;
  ComputeProjectedU(sc.h_pred_fp16[kLmNumLayers - 1], out_u_q, out_u_scale);
  return true;
}

float GruModel::ScoreSingleTokenId(const ContextCacheSlot* slot,
                                   uint16_t vid) const {
  const uint16_t safe_id = vid < vocab_size_ ? vid : unk_id_;
  const int32_t dot =
      dot_fn_(vocab_q_ + static_cast<size_t>(safe_id) * kLmEmbedDim, slot->u_q,
              kLmEmbedDim);
  const float scale = Fp16ToFp32(vocab_scale_fp16_[safe_id]) * slot->u_scale;
  return static_cast<float>(dot) * scale +
         Fp16ToFp32(vocab_bias_fp16_[safe_id]);
}

float GruModel::UnigramById(uint16_t vid) const {
  if (vid >= vocab_size_)
    return kLmUnkMaxUnigramLogp;
  float v = Fp16ToFp32(unigram_logp_fp16_[vid]);
  if (vid == unk_id_) {
    return std::min(v, kLmUnkMaxUnigramLogp);
  }
  return v;
}

WordScoreResult GruModel::ScoreWord(const ContextCacheSlot* slot,
                                    std::string_view simplified_word,
                                    float kappa_cohesion) {
  WordScoreResult res;
  if (!loaded_ || simplified_word.empty()) {
    res.cond_logp = kLmUnkMaxUnigramLogp;
    res.unigram_logp = kLmUnkMaxUnigramLogp;
    return res;
  }

  uint16_t vid = 0;
  if (LookupTokenId(simplified_word, &vid)) {
    res.in_vocab = true;
    res.unigram_logp = UnigramById(vid);
    res.cond_logp = slot ? ScoreSingleTokenId(slot, vid) : res.unigram_logp;
    return res;
  }

  // OOV word: O(1) first-char conditional dot product + cohesion-calibrated
  // tail unigrams. When slot == nullptr (post-fuse fallback), use the real
  // unigram_logp for the first char (<= -12.5 when cid == unk_id_).
  res.in_vocab = false;
  size_t pos = 0;
  uint32_t cp = 0;
  size_t idx = 0;
  float cond_sum = 0.0f;
  float uni_sum = 0.0f;
  while (pos < simplified_word.size()) {
    const size_t start = pos;
    DecodeNextUtf8(simplified_word, &pos, &cp);
    std::string_view ch = simplified_word.substr(start, pos - start);
    uint16_t cid = unk_id_;
    const bool found_char = LookupTokenId(ch, &cid);
    const float u = UnigramById(cid);
    if (idx == 0) {
      uni_sum += u;
      if (slot && found_char) {
        cond_sum += ScoreSingleTokenId(slot, cid);
      } else if (!slot) {
        cond_sum += u;
      } else {
        cond_sum += kLmUnkMaxUnigramLogp;
      }
    } else {
      const float tail = std::min(kLmOovTailCap, u + kappa_cohesion);
      uni_sum += tail;
      cond_sum += tail;
    }
    ++idx;
  }
  res.cond_logp = idx > 0 ? cond_sum : kLmUnkMaxUnigramLogp;
  res.unigram_logp = idx > 0 ? uni_sum : kLmUnkMaxUnigramLogp;
  return res;
}

float GruModel::ScoreEosFromContext(std::string_view cleaned_simplified_ctx) {
  if (!loaded_)
    return 0.0f;
  const auto* slot = EnsureContextCached(cleaned_simplified_ctx, true, nullptr);
  if (!slot)
    return UnigramById(eos_id_);
  return ScoreSingleTokenId(slot, eos_id_);
}

bool GruModel::ComputeLogitsForContext(std::string_view cleaned_simplified_ctx,
                                       const float** out_logits,
                                       size_t* out_vocab_size) {
  if (!loaded_ || !out_logits || !out_vocab_size)
    return false;
  const auto* slot = EnsureContextCached(cleaned_simplified_ctx, true, nullptr);
  if (!slot)
    return false;

  float* logits = arena_->logits;
  GemvI8RowsDispatch(backend_, vocab_q_, vocab_scale_fp16_, vocab_bias_fp16_,
                     nullptr, slot->u_q, slot->u_scale, vocab_size_,
                     kLmEmbedDim, logits);
  *out_logits = logits;
  *out_vocab_size = vocab_size_;
  return true;
}

bool GruModel::PredictTopK(std::string_view cleaned_simplified_ctx,
                           size_t top_k,
                           std::vector<NeuralCandidate>* out_candidates,
                           float* out_min_logp) {
  if (!loaded_ || !out_candidates || top_k == 0)
    return false;
  out_candidates->clear();
  alignas(16) int8_t u_q[kLmEmbedDim];
  float u_scale = 0.0f;
  if (!ComputePredictionState(cleaned_simplified_ctx, u_q, &u_scale)) {
    return false;
  }

  float* logits = arena_->logits;
  GemvI8RowsDispatch(backend_, vocab_q_, vocab_scale_fp16_, vocab_bias_fp16_,
                     nullptr, u_q, u_scale, vocab_size_, kLmEmbedDim, logits);
  const size_t v_size = vocab_size_;

  // Zero-allocation stack Top-K selection (supports up to 64 without heap).
  constexpr size_t kStackMaxTopK = 64u;
  const size_t k = std::min(top_k, std::min(kStackMaxTopK, v_size));
  std::array<std::pair<float, uint16_t>, kStackMaxTopK> heap{};
  size_t heap_size = 0;
  auto min_heap_cmp = [](const std::pair<float, uint16_t>& a,
                         const std::pair<float, uint16_t>& b) {
    if (a.first != b.first)
      return a.first > b.first;  // min-heap on score
    return a.second < b.second;
  };

  for (uint32_t v = 0; v < v_size; ++v) {
    if (v == pad_id_ || v == bos_id_ || v == eos_id_ || v == unk_id_ ||
        v == comma_id_) {
      continue;
    }
    const float score = logits[v];
    if (heap_size < k) {
      heap[heap_size++] = {score, static_cast<uint16_t>(v)};
      if (heap_size == k) {
        std::make_heap(heap.begin(), heap.begin() + static_cast<ptrdiff_t>(k),
                       min_heap_cmp);
      }
    } else if (score > heap[0].first) {
      std::pop_heap(heap.begin(), heap.begin() + static_cast<ptrdiff_t>(k),
                    min_heap_cmp);
      heap[k - 1] = {score, static_cast<uint16_t>(v)};
      std::push_heap(heap.begin(), heap.begin() + static_cast<ptrdiff_t>(k),
                     min_heap_cmp);
    }
  }
  if (heap_size == 0)
    return false;

  std::sort(heap.begin(), heap.begin() + static_cast<ptrdiff_t>(heap_size),
            [](const std::pair<float, uint16_t>& a,
               const std::pair<float, uint16_t>& b) {
              if (a.first != b.first)
                return a.first > b.first;
              return a.second < b.second;
            });

  out_candidates->reserve(heap_size);
  float min_val = std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < heap_size; ++i) {
    const uint16_t id = heap[i].second;
    std::string tok = GetTokenString(id);
    if (tok.empty())
      continue;
    const float lp = heap[i].first;
    if (lp < min_val)
      min_val = lp;
    out_candidates->push_back(NeuralCandidate{std::move(tok), id, lp});
  }
  if (out_min_logp) {
    *out_min_logp = std::isfinite(min_val) ? min_val : -6.0f;
  }
  return !out_candidates->empty();
}

void GruModel::ClearContextCache() {
  if (!arena_)
    return;
  for (size_t i = 0; i < kContextCacheSlots; ++i) {
    arena_->slots[i].valid = 0;
  }
  arena_->scratch.last_pred_valid = 0;
  arena_->scratch.lru_clock = 0;
}

}  // namespace rime::lm
