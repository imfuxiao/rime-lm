// Copyright RIME Developers. Distributed under the BSD License.

#include "neural_grammar.h"

#include "lm_format.h"
#include "lm_text_utils.h"
#include "prediction_service.h"

namespace rime::lm {

NeuralGrammar::NeuralGrammar(EffectiveLmConfig eff_cfg, bool dict_weighted)
    : cfg_(std::move(eff_cfg)), dict_weighted_(dict_weighted) {}

double NeuralGrammar::Query(const rime::string& context,
                            const rime::string& word,
                            bool /*is_rear*/) {
  // Explicitly ignore is_rear: composition tail does not mean end-of-sentence.
  if (cfg_.grammar_scale <= 0.0f || !HasCjkCharacter(word)) {
    return -13.815510557964274;  // Native Grammar::Evaluate kPenalty
  }

  std::lock_guard<std::mutex> lock(turn_mutex_);
  const uint64_t service_epoch = PredictionService::instance().turn_epoch();
  bool reset_turn = false;
  if (!has_turn_root_ || service_epoch != last_turn_epoch_) {
    reset_turn = true;
  } else if (in_beam_ && (context.empty() || context == turn_root_context_)) {
    reset_turn = true;
  }
  if (reset_turn) {
    new_contexts_this_turn_ = 0;
    turn_root_context_ = context;
    last_turn_epoch_ = service_epoch;
    has_turn_root_ = true;
    in_beam_ = false;
  } else if (context != turn_root_context_) {
    in_beam_ = true;
  }

  const bool allow_new_ctx = (new_contexts_this_turn_ < kMaxNewContextsPerTurn);
  bool created_new = false;
  const double score = PredictionService::instance().ScoreGrammarTransition(
      cfg_, dict_weighted_, context, word, allow_new_ctx, &created_new);
  if (created_new) {
    ++new_contexts_this_turn_;
  }
  return score;
}

rime::Grammar* LmGrammarComponent::Create(rime::Config* config) {
  const EffectiveLmConfig cfg = LmConfigManager::instance().Resolve(config);
  if (!cfg.enabled || !cfg.enable_grammar) {
    // True Zero-Overhead Default OFF: return nullptr so Poet stays on native
    // single-path DynamicProgramming with 0 files opened and 0 Arena allocated.
    return nullptr;
  }
  // Probe dict_weighted once while config is alive so NeuralGrammar never
  // retains a non-owning rime::Config* pointer.
  const bool dict_weighted =
      PredictionService::instance().ProbeDictionaryWeighted(nullptr, config,
                                                            cfg);
  return new NeuralGrammar(cfg, dict_weighted);
}

}  // namespace rime::lm
