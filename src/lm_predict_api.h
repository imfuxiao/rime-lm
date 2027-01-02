/* Copyright RIME Developers. Distributed under the BSD License. */

#ifndef RIME_LM_PREDICT_API_H_
#define RIME_LM_PREDICT_API_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <rime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum rime_lm_predict_action_t {
  kRimeLmActionBoost = 0,
  kRimeLmActionDemote = 1,
  kRimeLmActionPin = 2,
  kRimeLmActionBlock = 3, /* context-local block */
  kRimeLmActionReset = 4,
  kRimeLmActionBlockGlobal = 5, /* global block in sharded order=0 slot */
} RimeLmPredictAction;

typedef enum rime_lm_predict_source_t {
  kRimeLmSourceUser = 1u << 0,
  kRimeLmSourceNeural = 1u << 1,
  kRimeLmSourceDict = 1u << 2,
} RimeLmPredictSource;

typedef struct rime_lm_runtime_options_t {
  int data_size; /* offset 0..4: RIME_STRUCT_INIT(RimeLmRuntimeOptions, opts) */
  uint8_t enabled;        /* offset 4..5: 0 disabled (default), 1 enabled */
  uint8_t enable_predict; /* offset 5..6: enable next-word prediction & user
                             n-gram */
  uint8_t enable_grammar; /* offset 6..7: enable Stage-1 standard Grammar */
  uint8_t
      enable_reranker; /* offset 7..8: enable Stage-2 optional lm_reranker */
  uint8_t auto_learn_commits; /* offset 8..9: 0 recommended when host calls
                                 learn API */
  uint8_t max_predictions; /* offset 9..10: default max predictions (0 => 8) */
  uint8_t rerank_top_k;    /* offset 10..11: Stage-2 top-K cap (0 => 6) */
  uint8_t reserved;        /* offset 11..12 */
  float
      user_weight; /* offset 12..16: < 0.0f => 1.5f; 0.0f disables user boost */
  float dict_prefix_weight; /* offset 16..20: < 0.0f => 0.8f; 0.0f disables dict
                               recall */
  float grammar_scale;      /* offset 20..24: < 0.0f => 1.5f; 0.0f falls back to
                               kPenalty */
  float rerank_scale;    /* offset 24..28: < 0.0f => 1.5f; 0.0f disables rerank
                            delta */
  uint32_t reserved_pad; /* offset 28..32: explicit 8-byte alignment padding */
  const char*
      model_path; /* offset 32..40: deep-copied on configure; NULL => default */
  const char* user_db_path; /* offset 40..48: deep-copied on configure; NULL =>
                               default */
} RimeLmRuntimeOptions;

static inline void rime_lm_init_runtime_options(RimeLmRuntimeOptions* options) {
  if (!options)
    return;
  RIME_STRUCT_INIT(RimeLmRuntimeOptions, *options);
  options->enabled = 0;
  options->enable_predict = 1;
  options->enable_grammar = 1;
  options->enable_reranker = 1;
  options->auto_learn_commits = 0;
  options->max_predictions = 0;
  options->rerank_top_k = 0;
  options->reserved = 0;
  options->user_weight = -1.0f;
  options->dict_prefix_weight = -1.0f;
  options->grammar_scale = -1.0f;
  options->rerank_scale = -1.0f;
  options->reserved_pad = 0;
  options->model_path = NULL;
  options->user_db_path = NULL;
}

typedef struct rime_lm_predict_candidate_t {
  char text[64];     /* offset 0..64: UTF-8 candidate string, NUL-terminated */
  float score;       /* offset 64..68: fused score */
  uint8_t sources;   /* offset 68..69: RimeLmPredictSource bitmask */
  uint8_t is_pinned; /* offset 69..70: 1 if pinned by user */
  uint8_t reserved[2]; /* offset 70..72 */
} RimeLmPredictCandidate;

typedef struct rime_lm_runtime_stats_t {
  int data_size; /* offset 0..4: RIME_STRUCT_INIT(RimeLmRuntimeStats, stats) */
  uint32_t reserved_pad;            /* offset 4..8: explicit 8-byte alignment */
  uint64_t grammar_turns;           /* offset 8..16: primary grammar turns */
  uint64_t budget_overrun_turns;    /* offset 16..24: primary turns hitting soft time budget */
  uint64_t secondary_overrun_turns; /* offset 24..32: secondary passes hitting soft time budget */
  uint64_t arena_bytes;             /* offset 32..40: currently mapped LmArena bytes (0 after trim) */
} RimeLmRuntimeStats;

static inline void rime_lm_init_runtime_stats(RimeLmRuntimeStats* stats) {
  if (!stats)
    return;
  RIME_STRUCT_INIT(RimeLmRuntimeStats, *stats);
  stats->reserved_pad = 0;
  stats->grammar_turns = 0;
  stats->budget_overrun_turns = 0;
  stats->secondary_overrun_turns = 0;
  stats->arena_bytes = 0;
}

RIME_DLL bool rime_lm_configure(const RimeLmRuntimeOptions* options);
RIME_DLL bool rime_lm_is_enabled(void);
RIME_DLL bool rime_lm_prewarm(void);
RIME_DLL void rime_lm_trim_memory(void);

RIME_DLL size_t
rime_lm_predict_next_words(RimeSessionId session_id,
                           const char* context_utf8,
                           RimeLmPredictCandidate* out_candidates,
                           size_t max_candidates);

RIME_DLL bool rime_lm_learn_predicted_word(RimeSessionId session_id,
                                           const char* context_utf8,
                                           const char* committed_utf8,
                                           bool selected_from_prediction);

/* Record a bypass association commit into the session's in-memory
 * commit_history without writing to user_lm.bin (used when auto_learn is off).
 */
RIME_DLL bool rime_lm_record_bypass_commit(RimeSessionId session_id,
                                           const char* committed_utf8);

RIME_DLL bool rime_lm_adjust_predicted_word(RimeSessionId session_id,
                                            const char* context_utf8,
                                            const char* candidate_utf8,
                                            RimeLmPredictAction action);

RIME_DLL void rime_lm_flush_user_db(void);
RIME_DLL bool rime_lm_export_user_tsv(const char* tsv_path);
RIME_DLL bool rime_lm_import_user_tsv(const char* tsv_path);
RIME_DLL bool rime_lm_get_runtime_stats(RimeLmRuntimeStats* out_stats);
RIME_DLL void rime_lm_reset_runtime_stats(void);

typedef struct rime_lm_api_t {
  int data_size;
  bool (*configure_lm)(const RimeLmRuntimeOptions* options);
  bool (*is_lm_enabled)(void);
  void (*trim_lm_memory)(void);
  size_t (*predict_next_words)(RimeSessionId session_id,
                               const char* context_utf8,
                               RimeLmPredictCandidate* out_candidates,
                               size_t max_candidates);
  bool (*learn_predicted_word)(RimeSessionId session_id,
                               const char* context_utf8,
                               const char* committed_utf8,
                               bool selected_from_prediction);
  bool (*adjust_predicted_word)(RimeSessionId session_id,
                                const char* context_utf8,
                                const char* candidate_utf8,
                                RimeLmPredictAction action);
  void (*flush_prediction_user_db)(void);
  bool (*export_prediction_user_tsv)(const char* tsv_path);
  bool (*import_prediction_user_tsv)(const char* tsv_path);
  bool (*record_bypass_commit)(RimeSessionId session_id,
                               const char* committed_utf8);
  bool (*get_runtime_stats)(RimeLmRuntimeStats* out_stats);
  void (*reset_runtime_stats)(void);
  bool (*prewarm_lm)(void);
} RimeLmApi;

#ifdef __cplusplus
} /* extern "C" */

namespace hamster {

using LmPredictAction = RimeLmPredictAction;
using LmPredictSource = RimeLmPredictSource;
using LmRuntimeOptionsC = RimeLmRuntimeOptions;
using LmPredictCandidateC = RimeLmPredictCandidate;
using LmRuntimeStatsC = RimeLmRuntimeStats;

constexpr LmPredictAction kLmActionBoost = kRimeLmActionBoost;
constexpr LmPredictAction kLmActionDemote = kRimeLmActionDemote;
constexpr LmPredictAction kLmActionPin = kRimeLmActionPin;
constexpr LmPredictAction kLmActionBlock = kRimeLmActionBlock;
constexpr LmPredictAction kLmActionReset = kRimeLmActionReset;
constexpr LmPredictAction kLmActionBlockGlobal = kRimeLmActionBlockGlobal;

constexpr uint8_t kLmSourceUser = kRimeLmSourceUser;
constexpr uint8_t kLmSourceNeural = kRimeLmSourceNeural;
constexpr uint8_t kLmSourceDict = kRimeLmSourceDict;

inline void init_lm_runtime_options(LmRuntimeOptionsC* options) {
  rime_lm_init_runtime_options(options);
}
inline bool configure_lm(const LmRuntimeOptionsC* options) {
  return rime_lm_configure(options);
}
inline bool is_lm_enabled() {
  return rime_lm_is_enabled();
}
inline bool prewarm_lm() {
  return rime_lm_prewarm();
}
inline void trim_lm_memory() {
  rime_lm_trim_memory();
}
inline size_t predict_next_words(RimeSessionId session_id,
                                 const char* context_utf8,
                                 LmPredictCandidateC* out_candidates,
                                 size_t max_candidates) {
  return rime_lm_predict_next_words(session_id, context_utf8, out_candidates,
                                    max_candidates);
}
inline bool learn_predicted_word(RimeSessionId session_id,
                                 const char* context_utf8,
                                 const char* committed_utf8,
                                 bool selected_from_prediction) {
  return rime_lm_learn_predicted_word(session_id, context_utf8, committed_utf8,
                                      selected_from_prediction);
}
inline bool record_bypass_commit(RimeSessionId session_id,
                                 const char* committed_utf8) {
  return rime_lm_record_bypass_commit(session_id, committed_utf8);
}
inline bool adjust_predicted_word(RimeSessionId session_id,
                                  const char* context_utf8,
                                  const char* candidate_utf8,
                                  LmPredictAction action) {
  return rime_lm_adjust_predicted_word(session_id, context_utf8, candidate_utf8,
                                       action);
}
inline void flush_prediction_user_db() {
  rime_lm_flush_user_db();
}
inline bool export_prediction_user_tsv(const char* tsv_path) {
  return rime_lm_export_user_tsv(tsv_path);
}
inline bool import_prediction_user_tsv(const char* tsv_path) {
  return rime_lm_import_user_tsv(tsv_path);
}
inline void init_lm_runtime_stats(LmRuntimeStatsC* stats) {
  rime_lm_init_runtime_stats(stats);
}
inline bool get_lm_runtime_stats(LmRuntimeStatsC* out_stats) {
  return rime_lm_get_runtime_stats(out_stats);
}
inline void reset_lm_runtime_stats() {
  rime_lm_reset_runtime_stats();
}

} /* namespace hamster */
#endif /* __cplusplus */

#endif /* RIME_LM_PREDICT_API_H_ */
