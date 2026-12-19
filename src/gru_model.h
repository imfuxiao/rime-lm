// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_GRU_MODEL_H_
#define RIME_LM_GRU_MODEL_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include <marisa.h>
#include <rime_api.h>
#include <rime/common.h>
#include <rime/dict/mapped_file.h>
#include "lm_format.h"

namespace rime::lm {

enum class KernelBackend {
  kScalar = 0,
  kNeonBaseline = 1,
  kNeonDotProd = 2,
};

struct NeuralCandidate {
  std::string text;
  uint16_t token_id = 0;
  float logp = 0.0f;
};

struct WordScoreResult {
  float cond_logp = 0.0f;
  float unigram_logp = 0.0f;
  bool in_vocab = false;
};

class RIME_DLL GruModel {
 public:
  GruModel() = default;
  ~GruModel();

  GruModel(const GruModel&) = delete;
  GruModel& operator=(const GruModel&) = delete;

  bool Load(const rime::path& model_path);
  void Unload();
  bool IsLoaded() const { return loaded_; }
  const rime::path& model_path() const { return model_path_; }
  uint32_t vocab_size() const { return vocab_size_; }
  bool has_arena() const { return arena_ != nullptr; }

  // Special token IDs resolved via post-build marisa::Trie::lookup.
  uint16_t pad_id() const { return pad_id_; }
  uint16_t bos_id() const { return bos_id_; }
  uint16_t eos_id() const { return eos_id_; }
  uint16_t unk_id() const { return unk_id_; }
  uint16_t comma_id() const { return comma_id_; }

  // Embedded zero-heap S2T / T2S conversion (BMP guarded, SMP pass-through).
  bool HasS2tTable() const {
    return s2t_pair_count_ > 0 || t2s_pair_count_ > 0;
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

  // Embedded Marisa FMM tokenization & segmentation.
  bool LookupTokenId(std::string_view token, uint16_t* out_id);
  std::string GetTokenString(uint16_t token_id);
  size_t TokenizeFmm(std::string_view text,
                     uint16_t* out_ids,
                     size_t max_tokens);
  std::vector<std::string> SegmentWordsFmm(std::string_view text);

  // Context state cache & O(1) word scoring (used by NeuralGrammar &
  // LmRerankerFilter).
  const ContextCacheSlot* EnsureContextCached(
      std::string_view cleaned_simplified_ctx,
      bool allow_new_compute,
      bool* created_new = nullptr);

  WordScoreResult ScoreWord(const ContextCacheSlot* slot,
                            std::string_view simplified_word,
                            float kappa_cohesion = kLmDefaultKappaCohesion);

  float ScoreEosFromContext(std::string_view cleaned_simplified_ctx);

  // Full vocabulary Top-K prediction (used by PredictionService).
  // Uses LmScratchBuffer's h_pred_fp16 incremental anchor without evicting
  // NeuralGrammar's 96-slot ContextStateCache.
  bool PredictTopK(std::string_view cleaned_simplified_ctx,
                   size_t top_k,
                   std::vector<NeuralCandidate>* out_candidates,
                   float* out_min_logp = nullptr);

  // Score full token sequence logit sum (used by golden-vector tests &
  // diagnostics).
  bool ComputeLogitsForContext(std::string_view cleaned_simplified_ctx,
                               const float** out_logits,
                               size_t* out_vocab_size);

  void ClearContextCache();

  // Backend selection (auto-detected on Load, overridable for cross-backend
  // tests).
  KernelBackend kernel_backend() const { return backend_; }
  bool SetKernelBackendForTesting(KernelBackend backend);
  static KernelBackend DetectBestKernelBackend();

  bool has_pred_state_for_testing() const {
    return arena_ != nullptr && arena_->scratch.last_pred_valid != 0;
  }
  size_t cached_context_count_for_testing() const;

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

  struct GruLayerPtrs {
    const int8_t* w_ih_q = nullptr;
    const uint16_t* w_ih_scale = nullptr;
    const float* b_ih = nullptr;
    const int8_t* w_hh_q = nullptr;
    const uint16_t* w_hh_scale = nullptr;
    const float* b_hh = nullptr;
    uint32_t in_dim = 0;
  };

  using DotFn = int32_t (*)(const int8_t*, const int8_t*, size_t);

  bool EnsureArenaAllocated();
  void FreeArena();
  void StepToken(uint16_t token_id,
                 uint16_t h_fp16[kLmNumLayers][kLmHiddenDim]);
  void ComputeProjectedU(const uint16_t h_top_fp16[kLmHiddenDim],
                         int8_t out_u_q[kLmEmbedDim],
                         float* out_u_scale);
  bool ComputePredictionState(std::string_view cleaned_simplified_ctx,
                              int8_t out_u_q[kLmEmbedDim],
                              float* out_u_scale);
  bool LookupTokenView(uint16_t token_id, std::string_view* out_view);
  float ScoreSingleTokenId(const ContextCacheSlot* slot, uint16_t vid) const;
  float UnigramById(uint16_t vid) const;
  ContextCacheSlot* FindCacheSlot(uint64_t key_hash);
  ContextCacheSlot* AllocateCacheSlot(uint64_t key_hash);

  bool VerifyAndCheckCrc(const rime::path& path,
                         const uint8_t* base,
                         size_t file_size,
                         uint32_t expected_crc32);

  rime::path model_path_;
  rime::the<ReadOnlyModelFile> file_;
  bool loaded_ = false;
  uint64_t model_generation_ = 1;

  uint32_t vocab_size_ = 0;
  uint32_t embed_dim_ = 0;
  uint32_t hidden_dim_ = 0;
  uint32_t num_layers_ = 0;

  uint16_t pad_id_ = 0;
  uint16_t bos_id_ = 1;
  uint16_t eos_id_ = 2;
  uint16_t unk_id_ = 3;
  uint16_t comma_id_ = 4;

  // Read-only pointers into mmapped lm.bin (0 B dirty RAM).
  const uint16_t* vocab_bias_fp16_ = nullptr;
  const uint16_t* unigram_logp_fp16_ = nullptr;
  const int8_t* vocab_q_ = nullptr;
  const uint16_t* vocab_scale_fp16_ = nullptr;
  GruLayerPtrs gru_layers_[kLmNumLayers]{};
  const int8_t* proj_out_q_ = nullptr;
  const uint16_t* proj_out_scale_fp16_ = nullptr;
  const float* rms_norm_weight_ = nullptr;

  const LmCharMapPair* s2t_pairs_ = nullptr;
  uint16_t s2t_pair_count_ = 0;
  const LmCharMapPair* t2s_pairs_ = nullptr;
  uint16_t t2s_pair_count_ = 0;
  const LmS2tPhraseEntry* s2t_phrases_ = nullptr;
  uint16_t s2t_phrase_count_ = 0;

  marisa::Trie vocab_trie_;
  marisa::Agent model_agent_;

  // Exact 192.0 KB (12 * 16KB pages) lazily mmapped & munmapped on
  // TrimMemory().
  LmArena* arena_ = nullptr;

  KernelBackend backend_ = KernelBackend::kScalar;
  DotFn dot_fn_ = nullptr;
};

}  // namespace rime::lm

#endif  // RIME_LM_GRU_MODEL_H_
