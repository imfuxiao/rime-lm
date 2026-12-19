// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_PREDICTION_SERVICE_H_
#define RIME_LM_PREDICTION_SERVICE_H_

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>
#include <rime_api.h>
#include <rime/common.h>
#include <rime/config.h>
#include <rime/context.h>
#include <rime/schema.h>
#include "dict_prefix_recall.h"
#include "gru_model.h"
#include "lm_config.h"
#include "lm_predict_api.h"
#include "user_ngram_store.h"

namespace rime::lm {

class RIME_DLL PredictionService {
 public:
  static PredictionService& instance();

  static bool IsTraditionalMode(rime::Context* ctx,
                                const GruModel* model,
                                std::string_view text);
  bool DetectTraditional(rime::Context* ctx, std::string_view text) const;

  uint64_t turn_epoch() const {
    return turn_epoch_.load(std::memory_order_acquire);
  }
  void BumpTurnEpoch() { turn_epoch_.fetch_add(1, std::memory_order_acq_rel); }

  size_t PredictNextWords(RimeSessionId session_id,
                          const char* context_utf8,
                          RimeLmPredictCandidate* out_candidates,
                          size_t max_candidates);

  bool LearnPredictedWord(RimeSessionId session_id,
                          const char* context_utf8,
                          const char* committed_utf8,
                          bool selected_from_prediction);

  // Called by CommitObserver with pre-segmented surface words and rolling
  // context.
  void LearnCommitSequence(const EffectiveLmConfig& cfg,
                           std::string_view initial_context,
                           const std::vector<std::string>& words,
                           std::string_view full_surface_text);

  bool AdjustPredictedWord(RimeSessionId session_id,
                           const char* context_utf8,
                           const char* candidate_utf8,
                           RimeLmPredictAction action);

  // Shared Stage-1 Grammar scoring (zero-heap hot path, mutex-protected against
  // TrimMemory).
  double ScoreGrammarTransition(const EffectiveLmConfig& cfg,
                                bool dict_weighted,
                                std::string_view context_utf8,
                                std::string_view word_utf8,
                                bool allow_new_ctx,
                                bool* created_new_ctx);

  // Shared Stage-2 LmReranker scoring (full sentence & single word).
  double ScoreRerankSentence(const EffectiveLmConfig& cfg,
                             rime::Schema* schema,
                             rime::Config* config,
                             std::string_view preceding_cleaned_utf8,
                             const std::vector<std::string>& words,
                             bool traditional_mode,
                             bool has_explicit_eos = false);

  double ScoreRerankWord(const EffectiveLmConfig& cfg,
                         rime::Schema* schema,
                         rime::Config* config,
                         std::string_view preceding_cleaned_utf8,
                         std::string_view word_utf8,
                         bool traditional_mode);

  bool ProbeDictionaryWeighted(rime::Schema* schema,
                               rime::Config* config,
                               const EffectiveLmConfig& cfg);

  std::vector<std::string> SegmentForLearning(rime::Schema* schema,
                                              const EffectiveLmConfig& cfg,
                                              std::string_view text);

  void FlushUserDb();
  bool ExportUserTsv(const char* tsv_path);
  bool ImportUserTsv(const char* tsv_path);
  void TrimMemory();
  void OnHostConfigured();

  // Diagnostics / testing visibility.
  bool HasLoadedModelForTesting() const;
  bool HasOpenUserDbForTesting() const;
  bool HasArenaForTesting() const;

 private:
  PredictionService() = default;

  void EnsureResourcesLocked(const EffectiveLmConfig& cfg,
                             bool need_model,
                             bool need_user_db);
  std::vector<std::string> SegmentTextLocked(rime::Schema* schema,
                                             const EffectiveLmConfig& cfg,
                                             std::string_view text,
                                             bool traditional);
  bool ShouldDedupRegularCommitLocked(std::string_view committed_text);
  void RecordRegularCommitLocked(std::string_view committed_text);

  mutable std::mutex mutex_;
  std::atomic<uint64_t> turn_epoch_{1};
  GruModel gru_model_;
  UserNgramStore user_store_;
  DictPrefixRecall dict_recall_;
  rime::path last_failed_model_path_;

  // 150 ms deduplication guard for regular commits (CommitObserver vs host
  // learn API).
  std::string last_regular_commit_text_;
  std::chrono::steady_clock::time_point last_regular_commit_time_{};
  bool has_last_regular_commit_ = false;
};

}  // namespace rime::lm

#endif  // RIME_LM_PREDICTION_SERVICE_H_
