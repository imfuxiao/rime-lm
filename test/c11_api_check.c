/* Copyright RIME Developers. Distributed under the BSD License. */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <rime_api.h>
#include "lm_predict_api.h"

_Static_assert(sizeof(RimeLmPredictCandidate) == 72,
               "RimeLmPredictCandidate ABI size check");
_Static_assert(offsetof(RimeLmRuntimeOptions, enabled) == 4,
               "RimeLmRuntimeOptions::enabled offset check");
_Static_assert(offsetof(RimeLmRuntimeOptions, user_weight) == 12,
               "RimeLmRuntimeOptions::user_weight offset check");
_Static_assert(offsetof(RimeLmRuntimeOptions, model_path) == 32,
               "RimeLmRuntimeOptions::model_path offset check");

int main(void) {
  RimeLmRuntimeOptions opts;
  rime_lm_init_runtime_options(&opts);

  if (opts.data_size <= 0 || opts.enabled != 0 || opts.enable_predict != 1 ||
      opts.enable_grammar != 1 || opts.enable_reranker != 1 ||
      opts.auto_learn_commits != 0 || opts.user_weight >= 0.0f ||
      opts.dict_prefix_weight >= 0.0f || opts.grammar_scale >= 0.0f ||
      opts.rerank_scale >= 0.0f || opts.model_path != NULL ||
      opts.user_db_path != NULL) {
    fprintf(stderr, "c11_api_check: runtime options defaults mismatch\n");
    return 1;
  }

  RimeLmPredictAction act = kRimeLmActionBlockGlobal;
  unsigned int src = (unsigned int)(kRimeLmSourceUser | kRimeLmSourceNeural |
                                    kRimeLmSourceDict);
  RimeLmApi api;
  RIME_STRUCT_INIT(RimeLmApi, api);
  if (act != kRimeLmActionBlockGlobal || src != 7u || api.data_size <= 0) {
    fprintf(stderr, "c11_api_check: enum/api layout check failed\n");
    return 1;
  }

  return 0;
}
