// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_PREDICTION_SERVICE_H_
#define RIME_LM_PREDICTION_SERVICE_H_

#include <rime/commit_history.h>
#include <rime/common.h>
#include <rime/config.h>
#include <rime/context.h>
#include <rime/schema.h>
#include <rime_api.h>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include "dict_prefix_recall.h"
#include "lm3_model.h"
#include "lm_config.h"
#include "lm_predict_api.h"
#include "user_ngram_store.h"

namespace rime {
class Dictionary;
}

namespace rime::lm {

struct Lm3GraphEdge {
  rime::an<rime::DictEntry> entry;
  double spell_cred = 0.0;  // <= 0.0 exact SyllableGraph spelling credibility
};

struct Lm3SeedHypothesis {
  std::vector<rime::an<rime::DictEntry>> entries;
  std::vector<size_t> end_positions;
  double spell_cred_sum = 0.0;
};

struct Lm3LatticeHypothesis {
  std::vector<rime::an<rime::DictEntry>> entries;
  std::vector<size_t> end_positions;
  double total_score = 0.0;
  bool is_single_word = false;
};

class RIME_DLL PredictionService {
 public:
  static PredictionService& instance();

  static bool IsTraditionalMode(rime::Context* ctx,
                                const Lm3Model* model,
                                std::string_view text);
  static std::string BuildCommitHistoryTail(const rime::CommitHistory& history,
                                            size_t max_chars = 32u);
  static void SetThreadComposePrefix(std::string prefix);
  static const std::string& ThreadComposePrefix();
  static void MarkThreadComposeStart();
  static void MarkThreadComposeStartAtForTesting(
      std::chrono::steady_clock::time_point t0);
  static uint64_t CurrentThreadComposeSeq();
  static bool TryGetThreadComposeStart(
      uint64_t expected_epoch,
      std::chrono::steady_clock::time_point* out_start);
  static void ClearThreadComposeStart();
  static void ClearThreadComposePrefix();
  static void SetThreadInLm3PreSeedPass(bool active);
  static bool IsThreadInLm3PreSeedPass();
  bool DetectTraditional(rime::Context* ctx, std::string_view text) const;
  void BeginGrammarTurn();
  void RecordGrammarBudgetOverrun(bool is_secondary_pass);
  bool GetRuntimeStats(RimeLmRuntimeStats* out_stats) const;
  void ResetRuntimeStats();

  uint64_t turn_epoch() const {
    return turn_epoch_.load(std::memory_order_acquire);
  }
  void BumpTurnEpoch() { turn_epoch_.fetch_add(1, std::memory_order_acq_rel); }

  uint64_t host_config_epoch() const {
    return host_config_epoch_.load(std::memory_order_acquire);
  }

  size_t PredictNextWords(RimeSessionId session_id,
                          const char* context_utf8,
                          RimeLmPredictCandidate* out_candidates,
                          size_t max_candidates);

  bool LearnPredictedWord(RimeSessionId session_id,
                          const char* context_utf8,
                          const char* committed_utf8,
                          bool selected_from_prediction);

  bool RecordBypassCommit(RimeSessionId session_id, const char* committed_utf8);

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
                                bool* created_new_ctx,
                                bool speculative = false,
                                bool context_already_clean = false,
                                bool schema_prefers_simplified = false,
                                size_t* out_inference_steps = nullptr);

  bool HasOovMultiCharWords(const EffectiveLmConfig& cfg,
                            const std::vector<std::string>& words,
                            bool traditional_mode);
  bool HasStrayTraditionalChars(const EffectiveLmConfig& cfg,
                                std::string_view text);

  size_t CountUntonedSyllableDiffs(rime::Schema* schema,
                                   const EffectiveLmConfig& cfg,
                                   const rime::Code& a,
                                   const rime::Code& b);

  // Shared Stage-2 LmReranker scoring (full sentence & single word).
  double ScoreRerankSentence(const EffectiveLmConfig& cfg,
                             rime::Schema* schema,
                             rime::Config* config,
                             std::string_view preceding_cleaned_utf8,
                             const std::vector<std::string>& words,
                             bool traditional_mode,
                             bool has_explicit_eos = false);

  // Stage-2 Poet-component sequential sentence scoring: preserves Rime
  // dictionary word boundaries (avoiding greedy FMM traps such as 讨论下|一步
  // or 回电|话), shares Stage-1 unified cache read-only in O(1), adds user
  // habit gain over `user_words`, applies clause-end boundary probability
  // (explicit <EOS> or implicit max(<EOS>, '，') for >= 6-char clauses), and
  // penalizes stray traditional variants in genuine text when in simplified
  // mode.
  double ScoreRerankSentencePoet(const EffectiveLmConfig& cfg,
                                 std::string_view preceding_cleaned_utf8,
                                 const std::vector<std::string>& genuine_words,
                                 std::string_view genuine_sentence_utf8,
                                 const std::vector<std::string>& user_words,
                                 bool traditional_mode,
                                 bool has_explicit_eos = false,
                                 bool enable_implicit_clause_end = true);

  // Stage-2 FMM-normalized sentence scoring for standalone phrases (no
  // Sentence::components() boundaries).
  double ScoreRerankSentenceFmm(const EffectiveLmConfig& cfg,
                                std::string_view preceding_cleaned_utf8,
                                std::string_view genuine_sentence_utf8,
                                const std::vector<std::string>& user_words,
                                bool traditional_mode,
                                bool has_explicit_eos = false,
                                bool enable_implicit_clause_end = true);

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
  void RememberSchemaConfig(const PartialYamlLmConfig& schema_yaml,
                            bool has_schema_yaml);
  void PreloadForConfig(const EffectiveLmConfig& cfg,
                        bool open_existing_user_db = false);
  bool Prewarm();
  void TrimMemory();
  void Shutdown();
  void OnHostConfigured();

  // Diagnostics / testing visibility.
  bool HasLoadedModelForTesting() const;
  bool HasOpenUserDbForTesting() const;
  bool HasArenaForTesting() const;
  bool IsLm3Active(const EffectiveLmConfig& cfg);

  // Editor surrounding context memory (populated automatically via PredictNextWords / Learn)
  void RememberContextExternalPrefix(rime::Context* ctx, std::string_view cleaned_ctx);
  void ForgetContextExternalPrefix(const rime::Context* ctx);
  std::string ResolvePrecedingContextForCompose(rime::Context* ctx, size_t span_start) const;

  // RIMELM03 Non-Markov Diversity Beam + Native Seed Fusion + Single-Pass Tree-Attention
  std::vector<Lm3LatticeHypothesis> DecodeLm3WordGraph(
      const EffectiveLmConfig& cfg,
      const std::map<int, std::map<int, std::vector<Lm3GraphEdge>>>& graph,
      size_t total_length,
      std::string_view preceding_cleaned_utf8,
      bool dict_weighted,
      bool traditional_mode,
      const std::vector<Lm3SeedHypothesis>& seed_hypotheses = {},
      size_t max_hypotheses = 6);

  std::vector<Lm3LatticeHypothesis> DecodeLm3WordGraph(
      const EffectiveLmConfig& cfg,
      const std::map<int, std::map<int, rime::DictEntryList>>& graph,
      size_t total_length,
      std::string_view preceding_cleaned_utf8,
      bool dict_weighted,
      bool traditional_mode,
      size_t max_hypotheses = 6);

 private:
  PredictionService() = default;
  ~PredictionService();

  void StartAsyncPrefetch(Lm3Model::HotPrefetchHandle handle);
  void CancelAndJoinPrefetch();
  void EnsureResourcesLocked(const EffectiveLmConfig& cfg,
                             bool need_model,
                             bool need_user_db,
                             bool skip_stat_if_open = false);
  void RememberContextExternalPrefixLocked(rime::Context* ctx,
                                           std::string_view cleaned_ctx);
  std::vector<std::string> SegmentTextLocked(rime::Schema* schema,
                                             const EffectiveLmConfig& cfg,
                                             std::string_view text,
                                             bool traditional);
  bool EnsureUserDbOpenForTsvLocked(const EffectiveLmConfig& cfg);
  bool ShouldDedupRegularCommitLocked(std::string_view committed_text);
  void RecordRegularCommitLocked(std::string_view committed_text,
                                 bool had_preceding_ctx);

  mutable std::mutex mutex_;
  std::atomic<uint64_t> turn_epoch_{1};
  std::atomic<uint64_t> host_config_epoch_{1};
  std::atomic<uint64_t> grammar_turns_{0};
  std::atomic<uint64_t> budget_overrun_turns_{0};
  std::atomic<uint64_t> secondary_overrun_turns_{0};
  struct ExternalCtxState {
    std::string cleaned_ctx;
    std::string commit_history_snapshot;
    rime::connection life_conn;
  };

  Lm3Model lm3_model_;
  UserNgramStore user_store_;
  DictPrefixRecall dict_recall_;
  mutable std::unordered_map<const rime::Context*, ExternalCtxState>
      external_ctx_by_context_;
  uint64_t loaded_model_fingerprint_ = 0;
  std::chrono::steady_clock::time_point last_model_stat_time_{};
  uint64_t last_failed_model_fingerprint_ = 0;
  rime::path last_failed_model_path_;
  rime::path last_prefetched_model_path_;
  rime::path last_failed_user_db_path_;
  std::chrono::steady_clock::time_point last_failed_user_db_time_{};
  PartialYamlLmConfig last_schema_yaml_{};
  uint64_t last_schema_reset_epoch_ = 0;
  bool has_last_schema_yaml_ = false;

  std::mutex prefetch_lifecycle_mutex_;
  std::thread prefetch_thread_;
  std::atomic<uint64_t> prefetch_epoch_{1};

  // 150 ms deduplication guard for regular commits (CommitObserver vs host
  // learn API).
  std::string last_regular_commit_text_;
  std::chrono::steady_clock::time_point last_regular_commit_time_{};
  bool has_last_regular_commit_ = false;
  bool last_regular_commit_had_ctx_ = false;
};

}  // namespace rime::lm

#endif  // RIME_LM_PREDICTION_SERVICE_H_
