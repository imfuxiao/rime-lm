// Copyright RIME Developers. Distributed under the BSD License.

#include "lm_predict_api.h"

#include "lm_config.h"
#include "prediction_service.h"

extern "C" {

RIME_DLL bool rime_lm_configure(const RimeLmRuntimeOptions* options) {
  const bool ok =
      rime::lm::LmConfigManager::instance().ConfigureFromHost(options);
  if (ok) {
    rime::lm::PredictionService::instance().OnHostConfigured();
  }
  return ok;
}

RIME_DLL bool rime_lm_is_enabled(void) {
  return rime::lm::LmConfigManager::instance().IsGloballyEnabled();
}

RIME_DLL void rime_lm_trim_memory(void) {
  rime::lm::PredictionService::instance().TrimMemory();
}

RIME_DLL size_t
rime_lm_predict_next_words(RimeSessionId session_id,
                           const char* context_utf8,
                           RimeLmPredictCandidate* out_candidates,
                           size_t max_candidates) {
  return rime::lm::PredictionService::instance().PredictNextWords(
      session_id, context_utf8, out_candidates, max_candidates);
}

RIME_DLL bool rime_lm_learn_predicted_word(RimeSessionId session_id,
                                           const char* context_utf8,
                                           const char* committed_utf8,
                                           bool selected_from_prediction) {
  return rime::lm::PredictionService::instance().LearnPredictedWord(
      session_id, context_utf8, committed_utf8, selected_from_prediction);
}

RIME_DLL bool rime_lm_adjust_predicted_word(RimeSessionId session_id,
                                            const char* context_utf8,
                                            const char* candidate_utf8,
                                            RimeLmPredictAction action) {
  return rime::lm::PredictionService::instance().AdjustPredictedWord(
      session_id, context_utf8, candidate_utf8, action);
}

RIME_DLL void rime_lm_flush_user_db(void) {
  rime::lm::PredictionService::instance().FlushUserDb();
}

RIME_DLL bool rime_lm_export_user_tsv(const char* tsv_path) {
  return rime::lm::PredictionService::instance().ExportUserTsv(tsv_path);
}

RIME_DLL bool rime_lm_import_user_tsv(const char* tsv_path) {
  return rime::lm::PredictionService::instance().ImportUserTsv(tsv_path);
}

}  // extern "C"
