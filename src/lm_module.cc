// Copyright RIME Developers. Distributed under the BSD License.

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#include <atomic>
#include <rime/component.h>
#include <rime/gear/script_translator.h>
#include <rime/gear/table_translator.h>
#include <rime/gear/uniquifier.h>
#include <rime/module.h>
#include <rime/registry.h>
#include <rime_api.h>

#include "commit_observer.h"
#include "lm_predict_api.h"
#include "neural_grammar.h"
#include "neural_lattice_decoder.h"
#include "prediction_service.h"
#include "sentence_reranker.h"

#if defined(RIME_LM_HAS_OCTAGRAM)
#include "octagram.h"
#endif

namespace {

std::atomic<bool> g_owns_grammar{false};
std::atomic<bool> g_owns_uniquifier{false};
std::atomic<bool> g_owns_translators{false};

RimeCustomApi* rime_lm_get_api() {
  static RimeLmApi s_api = []() {
    RimeLmApi api{};
    RIME_STRUCT_INIT(RimeLmApi, api);
    api.configure_lm = &rime_lm_configure;
    api.is_lm_enabled = &rime_lm_is_enabled;
    api.trim_lm_memory = &rime_lm_trim_memory;
    api.predict_next_words = &rime_lm_predict_next_words;
    api.learn_predicted_word = &rime_lm_learn_predicted_word;
    api.adjust_predicted_word = &rime_lm_adjust_predicted_word;
    api.flush_prediction_user_db = &rime_lm_flush_user_db;
    api.export_prediction_user_tsv = &rime_lm_export_user_tsv;
    api.import_prediction_user_tsv = &rime_lm_import_user_tsv;
    api.record_bypass_commit = &rime_lm_record_bypass_commit;
    api.get_runtime_stats = &rime_lm_get_runtime_stats;
    api.reset_runtime_stats = &rime_lm_reset_runtime_stats;
    api.prewarm_lm = &rime_lm_prewarm;
    return api;
  }();
  return reinterpret_cast<RimeCustomApi*>(&s_api);
}

}  // namespace

namespace rime::lm {

bool LmModuleOwnsGrammar() {
  return g_owns_grammar.load(std::memory_order_acquire);
}

}  // namespace rime::lm

static void rime_lm_initialize() {
#if defined(RIME_BUILD_SHARED_LIBS) && !defined(_WIN32)
  // Pin shared library across dlclose() to prevent exit-time UAF from
  // Registry factories or boost::signals2 connection_body vtables.
  Dl_info dl_info{};
  if (dladdr(reinterpret_cast<const void*>(&rime_lm_initialize), &dl_info) !=
          0 &&
      dl_info.dli_fname != nullptr) {
    dlopen(dl_info.dli_fname, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE);
  }
#endif

  auto& mm = rime::ModuleManager::instance();
  if (RimeModule* gears = mm.Find("gears")) {
    mm.LoadModule(gears);
  }
  if (RimeModule* corr = mm.Find("correction")) {
    mm.LoadModule(corr);
  }

  auto& registry = rime::Registry::instance();
#if defined(RIME_LM_HAS_OCTAGRAM)
  // Pre-load octagram/grammar module so ModuleManager marks it loaded and
  // kDefaultModules will not overwrite our HybridGrammar proxy later.
  if (RimeModule* octagram_mod = mm.Find("octagram")) {
    mm.LoadModule(octagram_mod);
  } else if (RimeModule* grammar_mod = mm.Find("grammar")) {
    mm.LoadModule(grammar_mod);
  }
  registry.Register(
      "grammar",
      new rime::lm::LmGrammarComponent(std::make_unique<rime::OctagramComponent>()));
  g_owns_grammar.store(true, std::memory_order_release);
#else
  if (registry.Find("grammar") != nullptr) {
    LOG(WARNING) << "lm: external 'grammar' component already registered "
                    "(e.g. librime-octagram); skipping lm grammar "
                    "registration.";
    g_owns_grammar.store(false, std::memory_order_release);
  } else {
    registry.Register("grammar", new rime::lm::LmGrammarComponent(nullptr));
    g_owns_grammar.store(true, std::memory_order_release);
  }
#endif

  registry.Register("lm_reranker",
                    new rime::Component<rime::lm::LmRerankerFilter>);
  registry.Register("lm_learner",
                    new rime::Component<rime::lm::LmLearnerProcessor>);
  registry.Register("script_translator",
                    new rime::Component<rime::lm::Lm3AwareScriptTranslator>);
  registry.Register("r10n_translator",
                    new rime::Component<rime::lm::Lm3AwareScriptTranslator>);
  registry.Register("table_translator",
                    new rime::Component<rime::lm::Lm3AwareTableTranslator>);
  g_owns_translators.store(true, std::memory_order_release);
  if (registry.Find("uniquifier") != nullptr) {
    registry.Register("uniquifier",
                      new rime::Component<rime::lm::LmAwareUniquifier>);
    g_owns_uniquifier.store(true, std::memory_order_release);
  }
}

static void rime_lm_finalize() {
  rime::lm::CommitObserverRegistry::instance().DetachAll();
  rime::lm::PredictionService::instance().Shutdown();

  auto& registry = rime::Registry::instance();
  registry.Unregister("lm_reranker");
  registry.Unregister("lm_learner");
  const bool gears_alive = (registry.Find("simplifier") != nullptr);
  if (g_owns_translators.exchange(false, std::memory_order_acq_rel)) {
    if (gears_alive) {
      registry.Register("script_translator",
                        new rime::Component<rime::ScriptTranslator>);
      registry.Register("r10n_translator",
                        new rime::Component<rime::ScriptTranslator>);
      registry.Register("table_translator",
                        new rime::Component<rime::TableTranslator>);
    } else {
      registry.Unregister("script_translator");
      registry.Unregister("r10n_translator");
      registry.Unregister("table_translator");
    }
  }
  if (g_owns_uniquifier.exchange(false, std::memory_order_acq_rel)) {
    if (gears_alive) {
      registry.Register("uniquifier", new rime::Component<rime::Uniquifier>);
    } else {
      registry.Unregister("uniquifier");
    }
  }
  if (g_owns_grammar.exchange(false, std::memory_order_acq_rel)) {
    registry.Unregister("grammar");
  }
}

RIME_REGISTER_CUSTOM_MODULE(lm) {
  module->get_api = &rime_lm_get_api;
}
