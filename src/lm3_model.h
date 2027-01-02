// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM3_MODEL_H_
#define RIME_LM3_MODEL_H_

#include <marisa.h>
#include <rime/common.h>
#include <rime/dict/mapped_file.h>
#include <rime_api.h>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "lm3_format.h"

namespace rime::lm {

enum class KernelBackend {
  kScalar = 0,
  kNeonBaseline = 1,
  kNeonDotProd = 2,
};

constexpr uint32_t kLm3NoPrefixTokenId = 0xFFFFFFFFu;

struct NeuralCandidate {
  std::string text;
  uint32_t token_id = 0;
  float logp = 0.0f;
  float unigram_logp = -6.0f;
  float assoc_utility = 0.0f;
  uint8_t assoc_flags = 0;
  bool has_assoc_utility = false;
  uint32_t prefix_token_id = kLm3NoPrefixTokenId;
};

struct Lm3QuantMatrix {
  const int8_t* q = nullptr;
  const uint16_t* scale_fp16 = nullptr;
  uint32_t rows = 0;
  uint32_t cols = 0;
};

struct Lm3TreeNode {
  uint32_t token_id = 0;
  int16_t parent_idx = -1;   // -1 => attaches directly to preceding context KV
  uint16_t depth = 0;        // 0-based depth inside tree
  uint8_t want_boundary = 0; // 1 => also compute max(logP(<EOS>), logP('，')) AFTER this node
};

struct Lm3TreeScoreOut {
  float node_logp = 0.0f;      // Calibrated conditional log P(token_id | context + ancestors)
  float boundary_logp = 0.0f;  // Clause-end logp if want_boundary != 0
};

struct Lm3SpanCandidate {
  uint32_t token_id = 0;
  float prior_weight = 0.0f;   // Softmax normalized dictionary/unigram weight on this span
};

struct Lm3SpanPool {
  std::array<Lm3SpanCandidate, 8> cands{};
  size_t count = 0;
};

struct Lm3GrammarScore {
  float cond_logp = -10.5f;
  float unigram_logp = -10.5f;
  float oov_split_credit = 0.0f;
};

class RIME_DLL Lm3Model {
 public:
  Lm3Model() = default;
  ~Lm3Model();

  Lm3Model(const Lm3Model&) = delete;
  Lm3Model& operator=(const Lm3Model&) = delete;

  static bool HasLm3Magic(const rime::path& model_path);

  bool Load(const rime::path& model_path);
  void Unload();
  bool IsLoaded() const { return loaded_; }
  const rime::path& model_path() const { return model_path_; }

  uint32_t vocab_size() const { return hdr_.vocab_size; }
  uint32_t embed_dim() const { return hdr_.embed_dim; }
  uint32_t ple_dim() const { return hdr_.ple_dim; }
  uint32_t d_model() const { return hdr_.d_model; }
  uint32_t num_layers() const { return hdr_.num_layers; }
  uint32_t tier1_layers() const { return hdr_.tier1_layers; }
  uint32_t pad_id() const { return hdr_.pad_id; }
  uint32_t bos_id() const { return hdr_.bos_id; }
  uint32_t eos_id() const { return hdr_.eos_id; }
  uint32_t unk_id() const { return hdr_.unk_id; }
  uint32_t comma_id() const { return hdr_.comma_id; }
  const Lm3RankerWeights& ranker_weights() const { return ranker_weights_; }

  size_t arena_bytes() const { return arena_bytes_; }
  void TrimArena();

  // Hybrid runtime tier policy:
  // - Compose (keystroke-by-keystroke lattice & sentence decoding): Tier-1 on iOS, Tier-2 on macOS/Android.
  // - Predict (post-commit 0-key association & 1-key prefix collapse): Tier-2 on ALL platforms (0 extra dirty RAM, ~1.8ms on iOS).
  void set_prefer_tier2(bool prefer_tier2) {
    prefer_tier2_compose_ = prefer_tier2;
    prefer_tier2_predict_ = prefer_tier2;
  }
  void set_hybrid_tier_policy(bool compose_tier2, bool predict_tier2) {
    prefer_tier2_compose_ = compose_tier2;
    prefer_tier2_predict_ = predict_tier2;
  }
  bool prefer_tier2() const { return prefer_tier2_compose_; }
  bool prefer_tier2_compose() const { return prefer_tier2_compose_; }
  bool prefer_tier2_predict() const { return prefer_tier2_predict_; }

  // Embedded S2T / T2S conversion
  bool HasS2tTable() const {
    return s2t_pair_count_ > 0 || t2s_pair_count_ > 0 || s2t_phrase_count_ > 0;
  }
  std::string_view ConvertT2SToBuffer(std::string_view input,
                                      char* out_buf,
                                      size_t out_cap) const;
  std::string_view ConvertS2TToBuffer(std::string_view input,
                                      char* out_buf,
                                      size_t out_cap) const;
  std::string ConvertT2S(std::string_view input) const;
  std::string ConvertS2T(std::string_view input) const;
  bool LooksTraditional(std::string_view input) const;
  bool LooksSimplifiedOnly(std::string_view input) const;
  size_t CountTraditionalChars(std::string_view input) const;

  // Viterbi Max-Likelihood Boundary-Clean Tokenization
  bool LookupTokenId(std::string_view token, uint32_t* out_id) const;
  std::string GetTokenString(uint32_t token_id);
  size_t TokenizeViterbi(std::string_view text,
                         uint32_t* out_ids,
                         size_t max_tokens,
                         bool keep_tail = false) const;
  std::vector<std::string> SegmentWordsViterbi(std::string_view text);

  float UnigramById(uint32_t vid) const;
  float AssocUtilityById(uint32_t vid) const;
  uint8_t AssocFlagsById(uint32_t vid) const;

  Lm3GrammarScore ScoreWordForGrammar(std::string_view cleaned_simplified_ctx,
                                      std::string_view simplified_word,
                                      bool allow_new_ctx,
                                      bool* out_created_new = nullptr,
                                      size_t* out_steps = nullptr,
                                      bool speculative = false);

  // 1. Bidirectional Span-Pool Lookahead Encoder (< 80 us for whole sentence!)
  // Produces `out_span_vectors[num_spans * embed_dim]` in E-space for fast dot-product scoring.
  bool EncodeBidirectionalSpans(const Lm3SpanPool* spans,
                                size_t num_spans,
                                float* out_span_vectors);

  float ScoreCandidateLookahead(const float* span_vec_e, uint32_t token_id) const;
  float ScoreWordLookahead(const float* span_vec_e,
                           std::string_view simplified_word) const;

  // 2. Single-Pass Tree-Attention Batch Candidate Scoring (replaces Poet + Grammar!)
  // Evaluates an entire shared-prefix tree of M <= 64 token nodes conditioned on
  // cached preceding context KV state in ONE forward pass.
  bool ScoreTokenTree(std::string_view cleaned_simplified_ctx,
                      const Lm3TreeNode* nodes,
                      size_t num_nodes,
                      bool use_tier2,
                      Lm3TreeScoreOut* out_scores);

  // Convenience multi-word sentence scorer built on top of ScoreTokenTree / KV cache
  float ScoreSentenceWords(std::string_view cleaned_simplified_ctx,
                           const std::vector<std::string>& simplified_words,
                           bool include_clause_end,
                           bool use_tier2);

  // Shared 2-char OOV lexical cohesion credit (excludes ultra-high-frequency
  // demonstrative/function-char prefixes/particles such as "这孩").
  float ComputeTwoCharOovCohesion(std::string_view simplified_word,
                                  bool dict_weighted = false,
                                  double entry_weight = 0.0) const;

  // 3. 0-Key Next-Word & Multi-Word Phrase Prediction (Utility-Gated)
  bool PredictTopK(std::string_view cleaned_simplified_ctx,
                   size_t top_k,
                   bool use_tier2,
                   std::vector<NeuralCandidate>* out_candidates,
                   float* out_min_logp = nullptr);

  bool RolloutTwoStepPhrases(std::string_view cleaned_simplified_ctx,
                             const std::vector<NeuralCandidate>& base_cands,
                             size_t max_seeds,
                             size_t max_out,
                             bool use_tier2,
                             std::vector<NeuralCandidate>* out_phrases);

  // 4. < 0.15ms 1~2 Key Contextual Prefix Neural Collapse (works across Pinyin, Double-Pinyin, T9, Wubi, YinXing!)
  // Scores an arbitrary list of vocabulary token IDs recalled by the active schema's Prism
  // directly against the cached preceding context projection `u_ctx` with ZERO layer steps!
  bool ScoreVocabSubsetForContext(std::string_view cleaned_simplified_ctx,
                                  const uint32_t* vocab_ids,
                                  size_t count,
                                  bool use_tier2,
                                  float* out_logps);

  struct HotPrefetchHandle {
    std::shared_ptr<const void> file_pin;
    const uint8_t* base = nullptr;
    size_t file_size = 0;
    std::array<std::pair<size_t, size_t>, 8> ranges{};
    size_t range_count = 0;

    bool valid() const {
      return file_pin != nullptr && base != nullptr && range_count > 0;
    }
  };

  HotPrefetchHandle MakeHotPrefetchHandle() const;
  static void ExecuteHotPrefetch(
      const HotPrefetchHandle& handle,
      const std::atomic<uint64_t>* cancel_epoch = nullptr,
      uint64_t expected_epoch = 0);
  static KernelBackend DetectBestKernelBackend();

 private:
  class ReadOnlyModelFile : public rime::MappedFile {
   public:
    explicit ReadOnlyModelFile(const rime::path& p) : rime::MappedFile(p) {}
    bool Open() { return OpenReadOnly(); }
    const uint8_t* data() const {
      return reinterpret_cast<const uint8_t*>(address());
    }
    size_t size() const { return file_size(); }
  };

  struct LayerWeights {
    const float* norm1_w = nullptr;
    Lm3QuantMatrix wq;
    Lm3QuantMatrix wk;
    Lm3QuantMatrix wv;
    Lm3QuantMatrix wo;
    const float* norm2_w = nullptr;
    Lm3QuantMatrix w_gate_shared;
    Lm3QuantMatrix w_up_shared;
    Lm3QuantMatrix w_down_shared;
    const float* router_w = nullptr;
    Lm3QuantMatrix w_gate_exp[kLm3MaxExperts];
    Lm3QuantMatrix w_up_exp[kLm3MaxExperts];
    Lm3QuantMatrix w_down_exp[kLm3MaxExperts];
  };

  struct SpanLayerWeights {
    const float* norm1_w = nullptr;
    Lm3QuantMatrix wq;
    Lm3QuantMatrix wk;
    Lm3QuantMatrix wv;
    Lm3QuantMatrix wo;
    const float* norm2_w = nullptr;
    Lm3QuantMatrix w_gate;
    Lm3QuantMatrix w_up;
    Lm3QuantMatrix w_down;
  };

  struct ContextKvSlot {
    uint64_t ctx_hash = 0;
    uint16_t seq_len = 0;      // number of tokens stored in KV (including <BOS>)
    uint8_t tier2_ready = 0;   // 1 if layers [L1..L-1] are also populated
    uint8_t valid = 0;
    uint32_t lru_clock = 0;
    uint32_t last_token_id = 0;
    uint32_t seq_ids[64]{};    // exact token sequence for O(1) incremental prefix KV reuse!
    float u1_scale = 0.0f;
    float u2_scale = 0.0f;
    int8_t u1_q[256]{};        // Cached quantized final output vector u1 for O(1) logit dot product!
    int8_t u2_q[256]{};        // Cached quantized final output vector u2
    // Followed in arena by FP16 K[L, seq_cap, kv_dim] and V[L, seq_cap, kv_dim]
  };

  bool EnsureArenaAllocated();
  ContextKvSlot* EnsureContextKv(std::string_view cleaned_simplified_ctx,
                                 bool need_tier2,
                                 bool allow_new_slot = true,
                                 bool* out_created_new = nullptr,
                                 size_t* out_steps = nullptr,
                                 bool speculative = false);
  uint16_t* SlotK(ContextKvSlot* slot, size_t layer) const;
  uint16_t* SlotV(ContextKvSlot* slot, size_t layer) const;
  const uint16_t* SlotK(const ContextKvSlot* slot, size_t layer) const;
  const uint16_t* SlotV(const ContextKvSlot* slot, size_t layer) const;

  void PrecomputeRopeTables();
  void ApplyRopeInPlace(float* x, size_t n_heads, size_t pos) const;
  void RunLayerBatch(size_t layer_idx,
                     float* x_batch,           // [M, D] in-place residual update
                     const uint16_t* ctx_k,    // [ctx_len, kv_dim] FP16
                     const uint16_t* ctx_v,    // [ctx_len, kv_dim] FP16
                     size_t ctx_len,
                     uint16_t* tree_k_out,     // [M, kv_dim] FP16
                     uint16_t* tree_v_out,     // [M, kv_dim] FP16
                     const uint16_t* node_pos, // [M] absolute sequence positions
                     const uint64_t* anc_mask, // [M] bitmask of visible tree nodes (m' <= m)
                     size_t M,
                     int topk_experts);

  float ScoreTokenIdWithU(const int8_t* u_q,
                          float u_scale,
                          uint32_t vid) const;

  rime::path model_path_;
  rime::an<ReadOnlyModelFile> file_;
  bool loaded_ = false;
  bool prefer_tier2_compose_ = false;
  bool prefer_tier2_predict_ = true;

  Lm3ModelHeader hdr_{};
  Lm3RankerWeights ranker_weights_{};

  Lm3QuantMatrix w_in_;
  LayerWeights layers_[kLm3MaxLayers]{};
  const float* norm_exit1_w_ = nullptr;
  Lm3QuantMatrix w_out1_;
  const float* u_norm1_w_ = nullptr;

  const float* norm_exit2_w_ = nullptr;
  Lm3QuantMatrix w_out2_;
  const float* u_norm2_w_ = nullptr;

  Lm3QuantMatrix w_span_in_;
  SpanLayerWeights span_layers_[kLm3MaxSpanLayers]{};
  const float* span_norm_out_w_ = nullptr;
  Lm3QuantMatrix w_span_out_;
  const float* u_span_norm_w_ = nullptr;

  const uint16_t* vocab_bias_fp16_ = nullptr;
  const uint16_t* unigram_logp_fp16_ = nullptr;
  const uint16_t* assoc_utility_fp16_ = nullptr;
  const uint8_t* assoc_flags_ = nullptr;
  Lm3QuantMatrix vocab_mat_;
  Lm3QuantMatrix ple_mat_;

  const LmCharMapPair* s2t_pairs_ = nullptr;
  uint16_t s2t_pair_count_ = 0;
  const LmCharMapPair* t2s_pairs_ = nullptr;
  uint16_t t2s_pair_count_ = 0;
  const LmS2tPhraseEntry* s2t_phrases_ = nullptr;
  uint16_t s2t_phrase_count_ = 0;
  std::array<uint64_t, 1024> trad_bmp_bits_{};

  mutable marisa::Trie vocab_trie_;

  std::vector<float> rope_cos_;      // [256 * (head_dim/2)]
  std::vector<float> rope_sin_;
  std::vector<float> span_rope_cos_; // [128 * (span_head_dim/2)]
  std::vector<float> span_rope_sin_;

  // Bounded Ping-Pong + Context KV Ring Arena (<= 7.5 MB Dirty RAM, munmapped on TrimArena)
  uint8_t* arena_base_ = nullptr;
  size_t arena_bytes_ = 0;
  size_t kv_slot_count_ = 24;
  size_t kv_seq_cap_ = 64;
  size_t kv_layer_bytes_ = 0;
  size_t kv_slot_stride_ = 0;
  uint8_t* scratch_base_ = nullptr;
  size_t scratch_bytes_ = 0;
  uint8_t* caller_scratch_base_ = nullptr;
  size_t caller_scratch_bytes_ = 0;
  uint32_t lru_tick_ = 1;
};

}  // namespace rime::lm

#endif  // RIME_LM3_MODEL_H_
