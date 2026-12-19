// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_FORMAT_H_
#define RIME_LM_FORMAT_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace rime::lm {

// ============================================================================
// Binary Format: Static Micro-GRU Model (lm.bin)
// ============================================================================

constexpr char kLmModelMagic[8] = {'R', 'I', 'M', 'E', 'L', 'M', '0', '1'};
constexpr uint32_t kLmModelVersion = 1;
constexpr uint32_t kLmModelEndian = 0x01020304u;
constexpr uint32_t kLmDefaultVocabSize = 16384u;
constexpr uint32_t kLmEmbedDim = 128u;
constexpr uint32_t kLmHiddenDim = 256u;
constexpr uint32_t kLmNumLayers = 2u;
constexpr size_t kLmAlign64 = 64u;
constexpr float kLmUnkMaxUnigramLogp = -12.5f;
constexpr float kLmDefaultKappaCohesion = 2.82f;
constexpr float kLmOovTailCap = -0.6f;

enum LmModelFlags : uint32_t {
  kLmFlagSelfNormalized = 1u << 0,
  kLmFlagWeightTied = 1u << 1,
  kLmFlagPerChannelInt8 = 1u << 2,
  kLmFlagHasS2tTable = 1u << 3,
};

struct LmModelHeader {
  char magic[8];         // offset 0..8
  uint32_t version;      // offset 8..12
  uint32_t endian;       // offset 12..16
  uint32_t flags;        // offset 16..20
  uint32_t file_crc32;   // offset 20..24: IEEE CRC32 of [128..total_file_size)
  uint32_t vocab_size;   // offset 24..28: default 16384
  uint32_t embed_dim;    // offset 28..32: default 128
  uint32_t hidden_dim;   // offset 32..36: default 256
  uint32_t num_layers;   // offset 36..40: default 2
  uint64_t trie_offset;  // offset 40..48: 64B aligned embedded marisa::Trie
  uint64_t trie_size;    // offset 48..56: bytes of embedded marisa::Trie
  uint64_t vocab_stats_offset;   // offset 56..64: vocab_bias_fp16[V] +
                                 // unigram_logp_fp16[V]
  uint64_t vocab_matrix_offset;  // offset 64..72: int8 Q_vocab[V][E] + 64B
                                 // aligned scale_fp16[V]
  uint64_t gru_layers_offset;    // offset 72..80: Layer0..L-1 (W_ih + W_hh)
  uint64_t
      proj_out_offset;   // offset 80..88: int8 W_proj_out[E][H] + scale_fp16[E]
  uint64_t norm_offset;  // offset 88..96: float rms_norm_weight[E]
  uint64_t s2t_table_offset;  // offset 96..104: s2t_pairs + t2s_pairs
  uint64_t
      s2t_phrase_offset;  // offset 104..112: LmS2tPhraseEntry[s2t_phrase_count]
  uint64_t total_file_size;   // offset 112..120: expected exact file size
  uint16_t s2t_pair_count;    // offset 120..122
  uint16_t t2s_pair_count;    // offset 122..124
  uint16_t s2t_phrase_count;  // offset 124..126
  uint16_t reserved_u16;      // offset 126..128
};
static_assert(sizeof(LmModelHeader) == 128, "LmModelHeader size mismatch");

struct LmCharMapPair {
  uint16_t src_bmp;  // offset 0..2: sorted ascending by src_bmp
  uint16_t dst_bmp;  // offset 2..4
};
static_assert(sizeof(LmCharMapPair) == 4, "LmCharMapPair size mismatch");

struct LmS2tPhraseEntry {
  uint16_t src_bmp[4];  // offset 0..8: 2..4 BMP chars zero-padded,
                        // lexicographically sorted
  uint16_t dst_bmp[4];  // offset 8..16: same-length traditional BMP chars
                        // zero-padded
};
static_assert(sizeof(LmS2tPhraseEntry) == 16, "LmS2tPhraseEntry size mismatch");

// ============================================================================
// Binary Format: Fixed-Size 256KB Dynamic User N-gram Store (user_lm.bin)
// ============================================================================

constexpr char kUserLmMagic[8] = {'R', 'I', 'M', 'E', 'U', 'L', 'M', '1'};
constexpr uint32_t kUserLmVersion = 1;
constexpr uint32_t kUserLmBuckets = 256u;
constexpr uint32_t kUserLmWays = 4u;
constexpr uint32_t kUserLmMaxTargets = 5u;
constexpr uint8_t kMaxProtectedPerSlot = 3u;

enum UserTargetFlags : uint8_t {
  kTargetFlagPinned = 1u << 0,
  kTargetFlagBlocked = 1u << 1,
  kTargetFlagBoosted = 1u << 2,
};

struct UserLmHeader {
  char magic[8];              // offset 0..8
  uint32_t version;           // offset 8..12
  uint32_t endian;            // offset 12..16
  uint32_t bucket_count;      // offset 16..20: 256
  uint32_t ways_per_bucket;   // offset 20..24: 4
  uint32_t global_tick;       // offset 24..28: monotonic logical clock
  uint32_t active_slots;      // offset 28..32
  uint64_t updated_epoch_ms;  // offset 32..40
  uint8_t reserved[216];  // offset 40..256: aligns to 256B so no slot straddles
                          // 4K/16K page
};
static_assert(sizeof(UserLmHeader) == 256, "UserLmHeader size mismatch");

struct UserNgramTarget {
  char text[24];       // offset 0..24: UTF-8 NUL-terminated (1..23 bytes)
  float dee;           // offset 24..28: rime::algo::formula_d dynamic weight
  uint32_t last_tick;  // offset 28..32: global_tick at last update
  int16_t commits;   // offset 32..34: saturating commit counter [0..INT16_MAX]
  uint8_t flags;     // offset 34..35: UserTargetFlags bitmask
  uint8_t text_len;  // offset 35..36: UTF-8 byte length (1..23)
  int8_t manual_delta_q;  // offset 36..37: quantized bias in 0.25 units [-127,
                          // +127]
  uint8_t reserved[3];    // offset 37..40
};
static_assert(sizeof(UserNgramTarget) == 40, "UserNgramTarget size mismatch");

struct UserNgramSlot {
  uint64_t ctx_hash;  // offset 0..8: FNV-1a 64-bit(order + "\t" + ctx_text)
  uint32_t last_used_tick;  // offset 8..12: LRU tick
  uint32_t write_seq;       // offset 12..16: Seqlock (even=stable, odd=writing)
  uint8_t order;    // offset 16..17: 0=global block/empty, 1..3=suffix chars
  uint8_t count;    // offset 17..18: 0..5 valid targets
  uint8_t ctx_len;  // offset 18..19: UTF-8 byte length of ctx_text (0..35)
  uint8_t reserved_u8;  // offset 19..20
  char ctx_text[36];    // offset 20..56: NUL-terminated context (or word if
                        // order==0)
  UserNgramTarget targets[kUserLmMaxTargets];  // offset 56..256: 5 * 40B = 200B
};
static_assert(sizeof(UserNgramSlot) == 256, "UserNgramSlot size mismatch");

struct UserNgramBucket {
  UserNgramSlot ways[kUserLmWays];
};
static_assert(sizeof(UserNgramBucket) == 1024, "UserNgramBucket size mismatch");

constexpr size_t kUserLmFileSize =
    sizeof(UserLmHeader) + kUserLmBuckets * sizeof(UserNgramBucket);
static_assert(kUserLmFileSize == 262400u,
              "kUserLmFileSize must be 262,400 bytes");
static_assert(sizeof(UserLmHeader) % sizeof(UserNgramSlot) == 0,
              "UserLmHeader must be a multiple of UserNgramSlot size");
static_assert(4096u % sizeof(UserNgramSlot) == 0 &&
                  16384u % sizeof(UserNgramSlot) == 0,
              "UserNgramSlot must divide 4KB and 16KB OS pages evenly");

// ============================================================================
// Runtime Static Arena (Exact 192.0 KB = 12 * 16 KB pages, 0 page tail waste)
// ============================================================================

constexpr size_t kContextCacheSlots = 96u;
constexpr size_t kMaxNewContextsPerTurn = 48u;

struct alignas(64) ContextCacheSlot {
  uint64_t key_hash;                            // offset 0..8
  uint32_t lru_tick;                            // offset 8..12
  float u_scale;                                // offset 12..16
  uint16_t h_fp16[kLmNumLayers][kLmHiddenDim];  // offset 16..1040 (1024 B)
  int8_t u_q[kLmEmbedDim];  // offset 1040..1168 (128 B, 16B aligned)
  uint8_t valid;            // offset 1168..1169
  uint8_t reserved[47];     // offset 1169..1216
};
static_assert(sizeof(ContextCacheSlot) == 1216u,
              "ContextCacheSlot must be 1216 B");
static_assert(sizeof(ContextCacheSlot) % 64u == 0,
              "ContextCacheSlot must be 64B aligned");
static_assert(offsetof(ContextCacheSlot, u_q) == 1040u, "u_q offset mismatch");
static_assert(offsetof(ContextCacheSlot, u_q) % 16u == 0,
              "u_q must be 16B aligned");

struct alignas(64) LmScratchBuffer {
  alignas(64) float gates_x[3 * kLmHiddenDim];           // 3072 B
  alignas(64) float gates_h[3 * kLmHiddenDim];           // 3072 B
  alignas(64) float h_curr[kLmNumLayers][kLmHiddenDim];  // 2048 B
  alignas(64) float u_fp32[kLmEmbedDim];                 // 512 B
  alignas(64) int8_t act_q[kLmHiddenDim];                // 256 B
  uint64_t last_pred_ctx_hash;                           // 8 B
  uint32_t last_pred_valid;                              // 4 B
  uint32_t lru_clock;                                    // 4 B
  uint16_t h_pred_fp16[kLmNumLayers][kLmHiddenDim];      // 1024 B
  uint16_t token_ids[128];                               // 256 B
  uint8_t pad[14336u - 10256u];                          // 4080 B
};
static_assert(sizeof(LmScratchBuffer) == 14336u,
              "LmScratchBuffer must be 14.0 KB");

struct alignas(64) LmArena {
  ContextCacheSlot
      slots[kContextCacheSlots];  // 96 * 1216 = 116,736 B (114.0 KB)
  alignas(
      64) float logits[kLmDefaultVocabSize];  // 16384 * 4 = 65,536 B (64.0 KB)
  LmScratchBuffer scratch;                    // 14,336 B (14.0 KB)
};
static_assert(sizeof(LmArena) == 196608u,
              "LmArena must be exactly 192.0 KB (12 * 16KB)");

// ============================================================================
// Portable Alignment, Hashing, CRC32 & IEEE-754 FP16 Utilities
// ============================================================================

inline constexpr uint64_t AlignUp64(uint64_t v) {
  return (v + 63u) & ~uint64_t{63u};
}

inline uint64_t Fnv1a64(const void* data,
                        size_t len,
                        uint64_t seed = 14695981039346656037ULL) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = seed;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

inline uint64_t Fnv1a64Str(std::string_view s,
                           uint64_t seed = 14695981039346656037ULL) {
  return Fnv1a64(s.data(), s.size(), seed);
}

inline uint64_t HashOrderAndContext(uint8_t order, std::string_view ctx_text) {
  char prefix[2] = {static_cast<char>('0' + (order & 0x07u)), '\t'};
  uint64_t h = Fnv1a64(prefix, 2);
  return Fnv1a64(ctx_text.data(), ctx_text.size(), h);
}

inline uint32_t Crc32Ieee(const uint8_t* data, size_t len) {
  static const std::array<uint32_t, 256> kTable = []() {
    std::array<uint32_t, 256> tbl{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      tbl[i] = c;
    }
    return tbl;
  }();
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc = kTable[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  }
  return crc ^ 0xFFFFFFFFu;
}

inline float Fp16ToFp32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_NEON)
  uint16x4_t v = vdup_n_u16(h);
  float32x4_t f = vcvt_f32_f16(vreinterpret_f16_u16(v));
  return vgetq_lane_f32(f, 0);
#else
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 14u;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 0x1Fu) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float res = 0.0f;
  std::memcpy(&res, &out, sizeof(res));
  return res;
#endif
}

inline uint16_t Fp32ToFp16(float f) {
#if defined(__aarch64__) && defined(__ARM_NEON)
  float32x4_t vf = vdupq_n_f32(f);
  float16x4_t vh = vcvt_f16_f32(vf);
  return vget_lane_u16(vreinterpret_u16_f16(vh), 0);
#else
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10)
      return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t round_bit = (mant >> (shift - 1)) & 1u;
    uint32_t sticky = (mant & ((1u << (shift - 1)) - 1u)) != 0 ? 1u : 0u;
    uint32_t half_mant = mant >> shift;
    if (round_bit && (sticky || (half_mant & 1u))) {
      ++half_mant;
    }
    return static_cast<uint16_t>(sign | half_mant);
  }
  if (exp >= 31) {
    if (exp == (255 - 127 + 15) && mant != 0) {
      return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  uint32_t half_mant = mant >> 13;
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
    ++half_mant;
    if (half_mant == 0x0400u) {
      half_mant = 0;
      ++exp;
      if (exp >= 31)
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               half_mant);
#endif
}

}  // namespace rime::lm

#endif  // RIME_LM_FORMAT_H_
