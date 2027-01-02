// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM3_FORMAT_H_
#define RIME_LM3_FORMAT_H_

#include <cstddef>
#include <cstdint>
#include "lm_format.h"

namespace rime::lm {

// ============================================================================
// Binary Format: RIMELM03 Universal MatFormer + GQA + MoE + PLE + SpanLookahead
// ============================================================================

constexpr char kLmModelMagicV3[8] = {'R', 'I', 'M', 'E', 'L', 'M', '0', '3'};
constexpr uint32_t kLmModelVersionV3 = 3;
constexpr uint32_t kLm3MaxVocabSize = 524288u;
constexpr size_t kLm3MaxLayers = 16;
constexpr size_t kLm3MaxExperts = 8;
constexpr size_t kLm3MaxSpanLayers = 4;
constexpr size_t kLm3MaxTreeNodes = 64;
constexpr size_t kLm3MaxCtxTokens = 192;

enum Lm3ModelFlags : uint32_t {
  kLm3FlagSelfNormalized = 1u << 0,
  kLm3FlagHasS2tTable = 1u << 1,
  kLm3FlagHasAssocUtility = 1u << 2,
  kLm3FlagHasSpanLookahead = 1u << 5,
  kLm3FlagHasMatFormerTier1 = 1u << 6,
  kLm3FlagHasPleTable = 1u << 7,
};

// Binary ranker metadata block stored in lm.bin (RIMELM03, fixed 64B ABI).
// Runtime lattice decoding actively consumes `lookahead_scale` and `user_habit_scale`;
// remaining scalar slots are preserved for binary format compatibility and future calibration.
struct Lm3RankerWeights {
  float lm_scale;           // [0] Causal Tree-Attention LM logp weight
  float lookahead_scale;    // [1] Bidirectional Span-Pool lookahead alignment weight
  float eos_scale;          // [2] Clause-end (<EOS> / comma) logp weight
  float dict_prior_scale;   // [3] De-biased dictionary unigram prior weight
  float word_count_bias;    // [4] Per-word split compensation (+nats per extra word to cancel dict split bias)
  float user_habit_scale;   // [5] Contextual user N-gram memory gain
  float touch_penalty_scale;// [6] Touch/typo observation logp scale
  float exact_match_bonus;  // [7] Exact untoned/uncorrected code match margin
  float prefix_1key_scale;  // [8] 1~2 key contextual prefix boost scale
  float assoc_gate_tau;     // [9] 0-key utility gate threshold
  float reserved[6];        // [10..15]
};
static_assert(sizeof(Lm3RankerWeights) == 64, "Lm3RankerWeights must be 64B");

struct Lm3ModelHeader {
  char magic[8];           // 0..8: "RIMELM03"
  uint32_t version;        // 8..12: 3
  uint32_t endian;         // 12..16: 0x01020304
  uint32_t flags;          // 16..20: Lm3ModelFlags bitmask
  uint32_t file_crc32;     // 20..24: IEEE CRC32 of [256 .. file_size)

  // Model architecture dimensions (24..72: 12 x uint32_t = 48B)
  uint32_t vocab_size;     // 24..28: e.g. 131072
  uint32_t embed_dim;      // 28..32: e.g. 256 (tied bottleneck output dim E)
  uint32_t ple_dim;        // 32..36: e.g. 128 (Per-Layer Lexical Embedding dim)
  uint32_t d_model;        // 36..40: e.g. 512 (Transformer hidden dim D)
  uint32_t num_layers;     // 40..44: e.g. 8 or 10 (full Tier-2 depth L)
  uint32_t tier1_layers;   // 44..48: e.g. 4 or 5 (fast Tier-1 MatFormer exit L1)
  uint32_t n_heads;        // 48..52: e.g. 8 (GQA query heads)
  uint32_t n_kv_heads;     // 52..56: e.g. 2 (GQA key/value heads)
  uint32_t d_ff_shared;    // 56..60: e.g. 1024 (always-on shared SwiGLU expert)
  uint32_t num_experts;    // 60..64: e.g. 4 (routed domain SwiGLU experts)
  uint32_t d_ff_expert;    // 64..68: e.g. 512 (each routed SwiGLU expert dim)
  uint32_t d_span;         // 68..72: e.g. 256 (bidirectional span lookahead dim)

  // Special IDs, counts & scalar hyperparams (72..128: 10 x uint32 + 4 x float = 56B)
  uint32_t pad_id;
  uint32_t bos_id;
  uint32_t eos_id;
  uint32_t unk_id;
  uint32_t comma_id;
  uint32_t assoc_scan_vocab_size;
  uint32_t reserved_u32[3]; // zeroed (pure neural architecture, no static N-gram tables)
  uint32_t span_layers;     // e.g. 2 (with span_heads = 4, span_ff = 2 * d_span)
  float split_penalty;      // e.g. 0.35f for Viterbi tokenizer
  float kappa_cohesion;     // OOV multi-char cohesion offset
  float rope_theta;         // 10000.0f
  float rms_eps;            // 1e-5f

  // 64B-aligned section offsets (128..232: 13 x uint64_t = 104B)
  uint64_t trie_offset;
  uint64_t trie_size;
  uint64_t hot_backbone_offset;   // W_in + Layers[0..L1-1] + Exit1 + SpanEncoder
  uint64_t hot_backbone_bytes;    // Prefetched via MADV_WILLNEED
  uint64_t tier2_backbone_offset; // Layers[L1..L-1] + Exit2
  uint64_t vocab_stats_offset;    // bias_fp16[V] + unigram_fp16[V] + assoc_util_fp16[V] + assoc_flags[V]
  uint64_t vocab_matrix_offset;   // QuantMatrix(V, E)
  uint64_t ple_matrix_offset;     // QuantMatrix(V, D_ple)
  uint64_t reserved_off[2];       // zeroed (pure neural architecture, no static N-gram tables)
  uint64_t s2t_offset;            // uint16 counts[4] + s2t_pairs + t2s_pairs + s2t_phrases
  uint64_t ranker_weights_offset; // Lm3RankerWeights (64B)
  uint64_t total_file_size;       // 224..232: exact file byte count for O(1) download truncation check

  uint8_t reserved[24];           // 232..256: zeroed
};
static_assert(sizeof(Lm3ModelHeader) == 256, "Lm3ModelHeader must be 256 bytes");

}  // namespace rime::lm

#endif  // RIME_LM3_FORMAT_H_
