// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_NEURAL_GRAMMAR_H_
#define RIME_LM_NEURAL_GRAMMAR_H_

#include <rime/common.h>
#include <rime/config.h>
#include <rime/gear/grammar.h>
#include <rime_api.h>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include "lm_config.h"

namespace rime::lm {

class LmGrammarComponent;

RIME_DLL bool LmModuleOwnsGrammar();
RIME_DLL bool HasLiveOctagramForConfig(rime::Config* config);

class RIME_DLL NeuralGrammar : public rime::Grammar {
 public:
  NeuralGrammar(EffectiveLmConfig eff_cfg,
                bool dict_weighted,
                std::unique_ptr<rime::Grammar> octagram_delegate = nullptr,
                PartialYamlLmConfig schema_yaml = {},
                bool has_schema_yaml = false,
                uint64_t initial_config_epoch = 0,
                LmGrammarComponent* owner_component = nullptr,
                std::string grammar_language = {},
                double octagram_floor = -12.0,
                bool schema_prefers_simplified = false,
                bool schema_contextual_suggestions = false);
  ~NeuralGrammar() override = default;

  double Query(const rime::string& context,
               const rime::string& word,
               bool is_rear) override;

  // -1: follow RIME_LM_DISABLE_WALLCLOCK_BUDGET env var (default);
  //  0: force wall-clock soft budget enabled;
  //  1: force wall-clock soft budget disabled (deterministic step-only mode).
  static void SetDisableWallclockBudgetForTesting(int mode);

  size_t new_contexts_this_turn_for_testing() const {
    std::lock_guard<std::mutex> lock(turn_mutex_);
    return new_contexts_this_turn_;
  }
  uint64_t budget_overrun_turns_for_testing() const {
    std::lock_guard<std::mutex> lock(turn_mutex_);
    return budget_overrun_turns_;
  }
  void reset_budget_overrun_turns_for_testing() {
    std::lock_guard<std::mutex> lock(turn_mutex_);
    budget_overrun_turns_ = 0;
  }
  bool dict_weighted_for_testing() const { return dict_weighted_; }
  bool has_octagram_delegate_for_testing() const {
    std::lock_guard<std::mutex> lock(turn_mutex_);
    return octagram_delegate_ != nullptr;
  }

 private:
  struct PrefixChainEntry {
    std::string full_prefix;
    double best_cum_score = -1e18;
    std::string primary_last_word;
    std::string alt_last_word;
  };

  double ScoreNeuralTransitionLocked(const rime::string& context,
                                     const rime::string& word,
                                     bool is_rear);

  EffectiveLmConfig cfg_;
  PartialYamlLmConfig schema_yaml_;
  bool has_schema_yaml_ = false;
  uint64_t last_config_epoch_ = 0;
  bool dict_weighted_ = false;
  bool schema_prefers_simplified_ = false;
  bool schema_contextual_suggestions_ = false;
  LmGrammarComponent* owner_component_ = nullptr;
  std::string grammar_language_;
  double octagram_floor_ = -12.0;
  bool delegate_probed_ = false;
  std::unique_ptr<rime::Grammar> octagram_delegate_;
  mutable std::mutex turn_mutex_;
  size_t new_contexts_this_turn_ = 0;
  size_t step_events_this_turn_ = 0;
  size_t next_time_check_steps_ = 32u;
  bool has_turn_root_ = false;
  std::string turn_root_context_;
  std::string turn_root_cleaned_;
  bool in_beam_ = false;
  bool is_secondary_pass_ = false;
  bool wallclock_budget_disabled_ = false;
  bool time_budget_exceeded_ = false;
  int64_t turn_soft_budget_us_ = 18000;
  uint64_t budget_overrun_turns_ = 0;
  std::chrono::steady_clock::time_point turn_start_{};
  uint64_t last_turn_epoch_ = 0;
  uint64_t last_compose_seq_ = 0;
  std::unordered_map<std::string, PrefixChainEntry> prefix_chain_;
  bool prefix_chain_reserved_ = false;
  bool mru_ctx_valid_ = false;
  bool mru_is_chained_ = false;
  bool mru_from_root_ = false;
  double mru_parent_cum_ = 0.0;
  std::string mru_raw_context_;
  std::string mru_effective_ctx_;
  std::string mru_p_last_;
  std::string mru_a_last_;
  std::string scratch_next_key_;
};

class RIME_DLL LmGrammarComponent : public rime::Grammar::Component {
 public:
  explicit LmGrammarComponent(
      std::unique_ptr<rime::Grammar::Component> delegate = nullptr);
  ~LmGrammarComponent() override = default;

  rime::Grammar* Create(rime::Config* config) override;
  bool HasLiveDelegateForConfig(rime::Config* config) const;
  std::unique_ptr<rime::Grammar> CreateLazyDelegateForLanguage(
      const std::string& lang,
      double octagram_floor) const;
  void SetDelegateForTesting(
      std::unique_ptr<rime::Grammar::Component> delegate);

 private:
  bool IsDelegateLiveLocked(rime::Config* config,
                            const std::string& lang,
                            bool has_lang) const;

  mutable std::mutex delegate_mutex_;
  std::unique_ptr<rime::Grammar::Component> delegate_;
  mutable std::unordered_set<std::string> missing_gram_keys_;
};

}  // namespace rime::lm

#endif  // RIME_LM_NEURAL_GRAMMAR_H_
