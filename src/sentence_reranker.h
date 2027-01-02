// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_SENTENCE_RERANKER_H_
#define RIME_LM_SENTENCE_RERANKER_H_

#include <cstdint>
#include <rime_api.h>
#include <rime/common.h>
#include <rime/filter.h>
#include <rime/gear/uniquifier.h>
#include "lm_config.h"

namespace rime::lm {

struct LmFilterRuntimeState {
  EffectiveLmConfig cfg;
  PartialYamlLmConfig schema_yaml;
  bool has_schema_yaml = false;
  uint64_t last_config_epoch = 0;

  void Init(rime::Engine* engine);
  void RefreshAndAttach(rime::Engine* engine);
};

class RIME_DLL LmRerankerFilter : public rime::Filter {
 public:
  explicit LmRerankerFilter(const rime::Ticket& ticket);
  ~LmRerankerFilter() override = default;

  rime::an<rime::Translation> Apply(rime::an<rime::Translation> translation,
                                    rime::CandidateList* candidates) override;

 private:
  LmFilterRuntimeState state_;
  bool schema_has_lm3_translator_ = false;
};

// Drop-in transparent wrapper over rime::Uniquifier so standard schemas that
// end `engine/filters` with `uniquifier` (without manually adding
// `lm_reranker`) automatically receive Stage-2 reranking and CommitObserver
// attachment when `lm` is enabled, with zero overhead when OFF.
class RIME_DLL LmAwareUniquifier : public rime::Uniquifier {
 public:
  explicit LmAwareUniquifier(const rime::Ticket& ticket);
  ~LmAwareUniquifier() override = default;

  rime::an<rime::Translation> Apply(rime::an<rime::Translation> translation,
                                    rime::CandidateList* candidates) override;

 private:
  LmFilterRuntimeState state_;
  bool explicit_lm_reranker_ = false;
  bool schema_has_lm3_translator_ = false;
};

}  // namespace rime::lm

#endif  // RIME_LM_SENTENCE_RERANKER_H_
