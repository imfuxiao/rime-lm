// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_NEURAL_GRAMMAR_H_
#define RIME_LM_NEURAL_GRAMMAR_H_

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <rime_api.h>
#include <rime/common.h>
#include <rime/config.h>
#include <rime/gear/grammar.h>
#include "lm_config.h"

namespace rime::lm {

RIME_DLL bool LmModuleOwnsGrammar();

class RIME_DLL NeuralGrammar : public rime::Grammar {
 public:
  NeuralGrammar(EffectiveLmConfig eff_cfg, bool dict_weighted);
  ~NeuralGrammar() override = default;

  double Query(const rime::string& context,
               const rime::string& word,
               bool is_rear) override;

  size_t new_contexts_this_turn_for_testing() const {
    std::lock_guard<std::mutex> lock(turn_mutex_);
    return new_contexts_this_turn_;
  }
  bool dict_weighted_for_testing() const { return dict_weighted_; }

 private:
  EffectiveLmConfig cfg_;
  bool dict_weighted_ = false;
  mutable std::mutex turn_mutex_;
  size_t new_contexts_this_turn_ = 0;
  bool has_turn_root_ = false;
  std::string turn_root_context_;
  bool in_beam_ = false;
  uint64_t last_turn_epoch_ = 0;
};

class RIME_DLL LmGrammarComponent : public rime::Grammar::Component {
 public:
  rime::Grammar* Create(rime::Config* config) override;
};

}  // namespace rime::lm

#endif  // RIME_LM_NEURAL_GRAMMAR_H_
