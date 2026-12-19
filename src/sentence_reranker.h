// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_SENTENCE_RERANKER_H_
#define RIME_LM_SENTENCE_RERANKER_H_

#include <rime/common.h>
#include <rime/filter.h>
#include "lm_config.h"

namespace rime::lm {

class LmRerankerFilter : public rime::Filter {
 public:
  explicit LmRerankerFilter(const rime::Ticket& ticket);
  ~LmRerankerFilter() override = default;

  rime::an<rime::Translation> Apply(rime::an<rime::Translation> translation,
                                    rime::CandidateList* candidates) override;

 private:
  EffectiveLmConfig cfg_;
};

}  // namespace rime::lm

#endif  // RIME_LM_SENTENCE_RERANKER_H_
