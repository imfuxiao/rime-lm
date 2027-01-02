// Copyright RIME Developers. Distributed under the BSD License.

#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <rime/filter.h>
#include <rime/gear/grammar.h>
#include <rime/processor.h>
#include <rime/registry.h>
#include <rime_api.h>
#include "lm_predict_api.h"

int main() {
  RIME_STRUCT(RimeTraits, traits);
  traits.shared_data_dir = ".";
  traits.user_data_dir = ".";
  traits.prebuilt_data_dir = ".";
  traits.staging_dir = ".";
  traits.app_name = "rime.lm.smoke";

  auto* api = rime_get_api();
  api->setup(&traits);
  api->initialize(&traits);

  bool ok = true;
  RimeModule* lm_mod = api->find_module("lm");
  if (!lm_mod || !lm_mod->get_api) {
    std::cerr << "missing lm module or get_api\n";
    return 1;
  }
  const auto* lm_api = reinterpret_cast<const RimeLmApi*>(lm_mod->get_api());
  if (!lm_api || !RIME_API_AVAILABLE(lm_api, configure_lm) ||
      !RIME_API_AVAILABLE(lm_api, predict_next_words) ||
      !RIME_API_AVAILABLE(lm_api, trim_lm_memory) ||
      !RIME_API_AVAILABLE(lm_api, get_runtime_stats) ||
      !RIME_API_AVAILABLE(lm_api, reset_runtime_stats) ||
      !RIME_API_AVAILABLE(lm_api, prewarm_lm)) {
    std::cerr << "RimeLmApi incomplete\n";
    return 1;
  }

  // Default OFF check: Grammar::Create must return nullptr.
  ok &= (!lm_api->is_lm_enabled());
  auto* grammar_comp = rime::Grammar::Require("grammar");
  ok &= (grammar_comp != nullptr);
  if (grammar_comp) {
    rime::Grammar* g = grammar_comp->Create(nullptr);
    ok &= (g == nullptr);
    delete g;
  }
  ok &= (rime::Filter::Require("lm_reranker") != nullptr);
  ok &= (rime::Processor::Require("lm_learner") != nullptr);

  // Configure enabled in sandbox and exercise full C API through RimeLmApi.
  std::string db_path =
      (std::filesystem::current_path() / "smoke_user_lm.bin").string();
  std::error_code ec;
  std::filesystem::remove(db_path, ec);

  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.user_db_path = db_path.c_str();
  ok &= lm_api->configure_lm(&opts);
  ok &= lm_api->is_lm_enabled();

  // Learn and predict with session_id == 0 (no-model graceful mode).
  ok &= lm_api->learn_predicted_word(0, "今天", "天气", true);
  RimeLmPredictCandidate cands[4]{};
  size_t n = lm_api->predict_next_words(0, "今天", cands, 4);
  ok &= (n >= 1 && std::string(cands[0].text) == "天气");

  lm_api->reset_runtime_stats();
  RimeLmRuntimeStats stats{};
  rime_lm_init_runtime_stats(&stats);
  ok &= lm_api->get_runtime_stats(&stats);
  ok &= (stats.grammar_turns == 0 && stats.budget_overrun_turns == 0);

  lm_api->flush_prediction_user_db();
  lm_api->trim_lm_memory();

  // Recovery after trim_lm_memory.
  n = lm_api->predict_next_words(0, "今天", cands, 4);
  ok &= (n >= 1 && std::string(cands[0].text) == "天气");

  api->finalize();
  ok &= (rime::Registry::instance().Find("lm_reranker") == nullptr);
  ok &= (rime::Registry::instance().Find("lm_learner") == nullptr);
  std::filesystem::remove(db_path, ec);

  std::cout << (ok ? "lm module smoke PASS\n" : "lm module smoke FAIL\n");
  return ok ? 0 : 1;
}
