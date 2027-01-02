// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_FORMAT_H_
#define RIME_LM_FORMAT_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#if defined(__aarch64__) && !defined(_MSC_VER)
#include <arm_acle.h>
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_CRC32
#define HWCAP_CRC32 (1UL << 7)
#endif
#endif
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace rime::lm {

// ============================================================================
// Common Constants & Shared Table Entries for RIMELM03 (lm.bin) & user_lm.bin
// ============================================================================

constexpr uint32_t kLmModelEndian = 0x01020304u;
constexpr size_t kLmAlign64 = 64u;

enum LmAssocTokenFlags : uint8_t {
  kLmAssocFlagStopword = 1u << 0,
  kLmAssocFlagConversationalPhrase = 1u << 1,
  kLmAssocFlagProperOrIdiom = 1u << 2,
};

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
  char magic[8];               // offset 0..8
  uint32_t version;            // offset 8..12
  uint32_t endian;             // offset 12..16
  uint32_t bucket_count;       // offset 16..20: 256
  uint32_t ways_per_bucket;    // offset 20..24: 4
  uint32_t global_tick;        // offset 24..28: monotonic logical clock
  uint32_t active_slots;       // offset 28..32
  uint64_t updated_epoch_ms;   // offset 32..40
  uint32_t global_block_epoch; // offset 40..44: cross-process global block epoch
  uint32_t reserved_pad;       // offset 44..48
  uint64_t global_bloom[4];    // offset 48..80: MAP_SHARED 256-bit global block bloom
  uint8_t reserved[176];       // offset 80..256: aligns to 256B so no slot straddles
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
// Per-Turn Poet Fallback Context Budgets (used when touch rescue invokes Poet)
// ============================================================================

constexpr size_t kMaxNewContextsPerTurn = 224u;
constexpr size_t kMaxSpeculativeNewContextsPerTurn = 48u;

// ============================================================================
// Deterministic Token-Sequence Hashing (SplitMix64)
// ============================================================================

inline constexpr uint64_t SplitMix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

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

inline uint32_t Crc32IeeeScalar(const uint8_t* data, size_t len) {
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

#if defined(__aarch64__) && !defined(_MSC_VER)
__attribute__((target("crc"))) inline uint32_t Crc32IeeeArm64Hw(
    const uint8_t* data,
    size_t len) {
  uint32_t crc = 0xFFFFFFFFu;
  size_t i = 0;
  for (; i + 32 <= len; i += 32) {
    uint64_t v0, v1, v2, v3;
    std::memcpy(&v0, data + i, 8);
    std::memcpy(&v1, data + i + 8, 8);
    std::memcpy(&v2, data + i + 16, 8);
    std::memcpy(&v3, data + i + 24, 8);
    crc = __crc32d(crc, v0);
    crc = __crc32d(crc, v1);
    crc = __crc32d(crc, v2);
    crc = __crc32d(crc, v3);
  }
  for (; i + 8 <= len; i += 8) {
    uint64_t v = 0;
    std::memcpy(&v, data + i, 8);
    crc = __crc32d(crc, v);
  }
  for (; i < len; ++i) {
    crc = __crc32b(crc, data[i]);
  }
  return crc ^ 0xFFFFFFFFu;
}
#endif

inline uint32_t Crc32Ieee(const uint8_t* data, size_t len) {
#if defined(__aarch64__) && !defined(_MSC_VER)
#if defined(__APPLE__)
  return Crc32IeeeArm64Hw(data, len);
#elif defined(__linux__)
  static const bool kHasHwCrc32 =
      (::getauxval(AT_HWCAP) & HWCAP_CRC32) != 0;
  if (kHasHwCrc32) {
    return Crc32IeeeArm64Hw(data, len);
  }
  return Crc32IeeeScalar(data, len);
#else
  return Crc32IeeeScalar(data, len);
#endif
#else
  return Crc32IeeeScalar(data, len);
#endif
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
