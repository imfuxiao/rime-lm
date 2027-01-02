// Copyright RIME Developers. Distributed under the BSD License.

#include "lm_predict_api.h"

#include "lm_config.h"
#include "prediction_service.h"

extern "C" {

RIME_DLL bool rime_lm_configure(const RimeLmRuntimeOptions* options) {
  try {
    const bool ok =
        rime::lm::LmConfigManager::instance().ConfigureFromHost(options);
    if (ok) {
      rime::lm::PredictionService::instance().OnHostConfigured();
    }
    return ok;
  } catch (...) {
    return false;
  }
}

RIME_DLL bool rime_lm_is_enabled(void) {
  try {
    return rime::lm::LmConfigManager::instance().IsGloballyEnabled();
  } catch (...) {
    return false;
  }
}

RIME_DLL bool rime_lm_prewarm(void) {
  try {
    return rime::lm::PredictionService::instance().Prewarm();
  } catch (...) {
    return false;
  }
}

RIME_DLL void rime_lm_trim_memory(void) {
  try {
    rime::lm::PredictionService::instance().TrimMemory();
  } catch (...) {
  }
}

RIME_DLL size_t
rime_lm_predict_next_words(RimeSessionId session_id,
                           const char* context_utf8,
                           RimeLmPredictCandidate* out_candidates,
                           size_t max_candidates) {
  try {
    return rime::lm::PredictionService::instance().PredictNextWords(
        session_id, context_utf8, out_candidates, max_candidates);
  } catch (...) {
    return 0;
  }
}

RIME_DLL bool rime_lm_learn_predicted_word(RimeSessionId session_id,
                                           const char* context_utf8,
                                           const char* committed_utf8,
                                           bool selected_from_prediction) {
  try {
    return rime::lm::PredictionService::instance().LearnPredictedWord(
        session_id, context_utf8, committed_utf8, selected_from_prediction);
  } catch (...) {
    return false;
  }
}

RIME_DLL bool rime_lm_record_bypass_commit(RimeSessionId session_id,
                                           const char* committed_utf8) {
  try {
    return rime::lm::PredictionService::instance().RecordBypassCommit(
        session_id, committed_utf8);
  } catch (...) {
    return false;
  }
}

RIME_DLL bool rime_lm_adjust_predicted_word(RimeSessionId session_id,
                                            const char* context_utf8,
                                            const char* candidate_utf8,
                                            RimeLmPredictAction action) {
  try {
    return rime::lm::PredictionService::instance().AdjustPredictedWord(
        session_id, context_utf8, candidate_utf8, action);
  } catch (...) {
    return false;
  }
}

RIME_DLL void rime_lm_flush_user_db(void) {
  try {
    rime::lm::PredictionService::instance().FlushUserDb();
  } catch (...) {
  }
}

RIME_DLL bool rime_lm_export_user_tsv(const char* tsv_path) {
  try {
    return rime::lm::PredictionService::instance().ExportUserTsv(tsv_path);
  } catch (...) {
    return false;
  }
}

RIME_DLL bool rime_lm_import_user_tsv(const char* tsv_path) {
  try {
    return rime::lm::PredictionService::instance().ImportUserTsv(tsv_path);
  } catch (...) {
    return false;
  }
}

RIME_DLL bool rime_lm_get_runtime_stats(RimeLmRuntimeStats* out_stats) {
  try {
    return rime::lm::PredictionService::instance().GetRuntimeStats(out_stats);
  } catch (...) {
    return false;
  }
}

RIME_DLL void rime_lm_reset_runtime_stats(void) {
  try {
    rime::lm::PredictionService::instance().ResetRuntimeStats();
  } catch (...) {
  }
}

}  // extern "C"
