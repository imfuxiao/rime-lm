// Copyright RIME Developers. Distributed under the BSD License.

#include "prediction_service.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <rime/commit_history.h>
#include <rime/service.h>
#include "commit_observer.h"
#include "lm_format.h"
#include "lm_text_utils.h"

namespace rime::lm {

namespace {

constexpr double kNativeGrammarPenalty = -13.815510557964274;
constexpr size_t kNeuralTopK = 24u;
constexpr size_t kMaxLearnTotalChars = 32u;

bool ContextOptionsWantTraditional(rime::Context* ctx) {
  if (!ctx)
    return false;
  return ctx->get_option("traditional") ||
         ctx->get_option("traditionalization") || ctx->get_option("zh_hant") ||
         ctx->get_option("zh_tw") || ctx->get_option("zh_hk");
}

bool ContextOptionsForceSimplified(rime::Context* ctx) {
  if (!ctx)
    return false;
  return ctx->get_option("simplification") || ctx->get_option("zh_simp") ||
         ctx->get_option("zh_hans");
}

void ResolveSessionContext(RimeSessionId session_id,
                           const char* explicit_context_utf8,
                           rime::an<rime::Session>* out_session,
                           rime::Context** out_ctx,
                           rime::Schema** out_schema,
                           std::string* out_raw_ctx) {
  *out_ctx = nullptr;
  *out_schema = nullptr;
  if (session_id != 0) {
    *out_session = rime::Service::instance().GetSession(session_id);
    if (*out_session) {
      *out_ctx = (*out_session)->context();
      *out_schema = (*out_session)->schema();
    }
  }
  if (out_raw_ctx) {
    if (explicit_context_utf8 && explicit_context_utf8[0] != '\0') {
      out_raw_ctx->assign(explicit_context_utf8);
    } else if (*out_ctx && !(*out_ctx)->commit_history().empty()) {
      *out_raw_ctx = (*out_ctx)->commit_history().latest_text();
    } else {
      out_raw_ctx->clear();
    }
  }
}

}  // namespace

PredictionService& PredictionService::instance() {
  static PredictionService s_instance;
  return s_instance;
}

bool PredictionService::IsTraditionalMode(rime::Context* ctx,
                                          const GruModel* model,
                                          std::string_view text) {
  if (ContextOptionsWantTraditional(ctx))
    return true;
  if (ContextOptionsForceSimplified(ctx))
    return false;
  if (model && model->IsLoaded() && model->LooksTraditional(text)) {
    return true;
  }
  return false;
}

bool PredictionService::DetectTraditional(rime::Context* ctx,
                                          std::string_view text) const {
  if (ContextOptionsWantTraditional(ctx))
    return true;
  if (ContextOptionsForceSimplified(ctx))
    return false;
  std::lock_guard<std::mutex> lock(mutex_);
  return gru_model_.IsLoaded() && gru_model_.LooksTraditional(text);
}

void PredictionService::EnsureResourcesLocked(const EffectiveLmConfig& cfg,
                                              bool need_model,
                                              bool need_user_db) {
  if (need_user_db && !cfg.resolved_user_db_path.empty()) {
    if (!user_store_.IsOpen() ||
        user_store_.db_path() != cfg.resolved_user_db_path) {
      user_store_.Open(cfg.resolved_user_db_path);
    }
  }
  if (need_model && !cfg.resolved_model_path.empty()) {
    if (gru_model_.IsLoaded() &&
        gru_model_.model_path() == cfg.resolved_model_path) {
      return;
    }
    if (last_failed_model_path_ == cfg.resolved_model_path) {
      return;
    }
    if (!gru_model_.Load(cfg.resolved_model_path)) {
      gru_model_.Unload();
      last_failed_model_path_ = cfg.resolved_model_path;
    } else {
      last_failed_model_path_.clear();
    }
  }
}

std::vector<std::string> PredictionService::SegmentTextLocked(
    rime::Schema* schema,
    const EffectiveLmConfig& cfg,
    std::string_view text,
    bool traditional) {
  std::vector<std::string> words;
  if (text.empty())
    return words;

  if (gru_model_.IsLoaded()) {
    if (traditional) {
      std::string simp = gru_model_.ConvertT2S(text);
      if (CountUtf8Codepoints(simp) == CountUtf8Codepoints(text)) {
        auto simp_words = gru_model_.SegmentWordsFmm(simp);
        size_t cp_offset = 0;
        for (const auto& sw : simp_words) {
          const size_t len = CountUtf8Codepoints(sw);
          std::string piece = SliceUtf8ByCodepoints(text, cp_offset, len);
          cp_offset += len;
          if (IsValidChineseTargetWord(piece, 1, 7, 23)) {
            words.push_back(std::move(piece));
          }
        }
      }
    }
    if (words.empty()) {
      words = gru_model_.SegmentWordsFmm(text);
    }
  }
  if (words.empty() && schema) {
    words = dict_recall_.SegmentByFmm(schema, cfg, text);
  }
  if (words.empty()) {
    size_t pos = 0;
    uint32_t cp = 0;
    while (pos < text.size()) {
      const size_t start = pos;
      DecodeNextUtf8(text, &pos, &cp);
      if (IsCjkCodepoint(cp)) {
        words.emplace_back(text.substr(start, pos - start));
      }
    }
  }
  return words;
}

bool PredictionService::ShouldDedupRegularCommitLocked(
    std::string_view committed_text) {
  if (!has_last_regular_commit_ || committed_text.empty())
    return false;
  if (last_regular_commit_text_ != committed_text)
    return false;
  const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - last_regular_commit_time_);
  return elapsed.count() >= 0 && elapsed.count() <= 150;
}

void PredictionService::RecordRegularCommitLocked(
    std::string_view committed_text) {
  last_regular_commit_text_.assign(committed_text);
  last_regular_commit_time_ = std::chrono::steady_clock::now();
  has_last_regular_commit_ = true;
}

size_t PredictionService::PredictNextWords(
    RimeSessionId session_id,
    const char* context_utf8,
    RimeLmPredictCandidate* out_candidates,
    size_t max_candidates) {
  if (!out_candidates || max_candidates == 0)
    return 0;

  rime::an<rime::Session> session;
  rime::Context* ctx = nullptr;
  rime::Schema* schema = nullptr;
  std::string raw_ctx;
  ResolveSessionContext(session_id, context_utf8, &session, &ctx, &schema,
                        &raw_ctx);

  const EffectiveLmConfig cfg =
      LmConfigManager::instance().Resolve(schema ? schema->config() : nullptr);
  if (!cfg.enabled || !cfg.enable_predict) {
    return 0;
  }

  if (ctx && cfg.auto_learn_commits) {
    CommitObserverRegistry::instance().EnsureAttachedForSession(ctx,
                                                                session_id);
  }

  BumpTurnEpoch();
  char cleaned_buf[192];
  const std::string_view cleaned_ctx =
      CleanContextTailToBuffer(raw_ctx, cleaned_buf, sizeof(cleaned_buf), 32u);
  const size_t limit = std::min<size_t>(
      max_candidates, static_cast<size_t>(cfg.max_predictions));

  std::lock_guard<std::mutex> lock(mutex_);
  EnsureResourcesLocked(cfg, true, true);

  const bool has_model = gru_model_.IsLoaded();
  const bool traditional = IsTraditionalMode(ctx, &gru_model_, cleaned_ctx);

  struct MergedCandidate {
    std::string text;
    float gru_logp = 0.0f;
    bool has_gru = false;
    float user_habit = 0.0f;
    float manual_bias = 0.0f;
    float dict_score = 0.0f;
    uint8_t sources = 0;
    bool is_pinned = false;
    bool can_emit = false;
  };

  std::vector<MergedCandidate> merged;
  merged.reserve(64);
  std::vector<std::string> local_blocked;

  auto get_or_add = [&](std::string_view word) -> MergedCandidate& {
    for (auto& existing : merged) {
      if (existing.text == word) {
        return existing;
      }
    }
    MergedCandidate next;
    next.text.assign(word.data(), word.size());
    merged.push_back(std::move(next));
    return merged.back();
  };

  // Way 1: Dynamic User N-gram Store (lockless Seqlock read).
  if (user_store_.IsOpen()) {
    auto user_res = user_store_.LookupBackoff(cleaned_ctx);
    local_blocked = std::move(user_res.blocked_words);
    for (const auto& u : user_res.candidates) {
      if (u.is_blocked)
        continue;
      const bool user_originated =
          (u.habit_score > 0.0f || u.is_pinned || u.manual_bias > 0.0f);
      if (!user_originated && u.manual_bias == 0.0f) {
        continue;
      }
      if (cfg.user_weight <= 0.0f && !u.is_pinned && u.manual_bias == 0.0f) {
        continue;
      }
      auto& m = get_or_add(u.text);
      m.user_habit = std::max(m.user_habit, u.habit_score);
      if (m.manual_bias == 0.0f)
        m.manual_bias = u.manual_bias;
      m.is_pinned = m.is_pinned || u.is_pinned;
      // Never originate a candidate solely from a negative Demote-only record,
      // while preserving its negative manual_bias if GRU or Dict recalls it.
      if (user_originated &&
          (cfg.user_weight > 0.0f || u.is_pinned || u.manual_bias > 0.0f)) {
        m.sources |= kRimeLmSourceUser;
        m.can_emit = true;
      }
    }
  }

  // Way 2: Micro-GRU Neural Semantic Layer.
  float top24_min_logp = -6.0f;
  if (has_model) {
    char simp_ctx_buf[192];
    const std::string_view model_ctx =
        traditional ? gru_model_.ConvertT2SToBuffer(cleaned_ctx, simp_ctx_buf,
                                                    sizeof(simp_ctx_buf))
                    : cleaned_ctx;
    std::vector<NeuralCandidate> neural_cands;
    if (gru_model_.PredictTopK(model_ctx, kNeuralTopK, &neural_cands,
                               &top24_min_logp)) {
      char disp_buf[128];
      for (const auto& nc : neural_cands) {
        const std::string_view display =
            traditional ? gru_model_.ConvertS2TToBuffer(nc.text, disp_buf,
                                                        sizeof(disp_buf))
                        : std::string_view(nc.text);
        if (!IsValidChineseTargetWord(display, 1, 7, 63))
          continue;
        auto& m = get_or_add(display);
        if (!m.has_gru || nc.logp > m.gru_logp) {
          m.gru_logp = nc.logp;
          m.has_gru = true;
        }
        m.sources |= kRimeLmSourceNeural;
        m.can_emit = true;
      }
    }
  }

  // Way 3: Main Dictionary Bounded Prefix Recall (skipped when
  // dict_prefix_weight == 0 or no schema).
  if (schema && cfg.dict_prefix_weight > 0.0f) {
    auto dict_cands = dict_recall_.Recall(schema, cfg, cleaned_ctx, has_model);
    for (const auto& dc : dict_cands) {
      auto& m = get_or_add(dc.text);
      if (dc.score > m.dict_score) {
        m.dict_score = dc.score;
      }
      m.sources |= kRimeLmSourceDict;
      m.can_emit = true;
    }
  }

  const float gru_oov_baseline =
      has_model ? std::min(-5.5f, top24_min_logp - 0.5f) : 0.0f;

  struct ScoredItem {
    std::string text;
    float score = 0.0f;
    uint8_t sources = 0;
    bool is_pinned = false;
  };
  std::vector<ScoredItem> final_items;
  final_items.reserve(merged.size());

  for (const auto& m : merged) {
    if (!m.can_emit)
      continue;
    if (m.text.empty() || m.text.size() >= sizeof(out_candidates[0].text)) {
      continue;
    }
    const bool is_local_blocked =
        std::find(local_blocked.begin(), local_blocked.end(), m.text) !=
        local_blocked.end();
    if (is_local_blocked)
      continue;
    if (user_store_.IsOpen() && user_store_.IsGloballyBlocked(m.text))
      continue;

    const float s_gru =
        has_model ? (m.has_gru ? m.gru_logp : gru_oov_baseline) : 0.0f;
    const float total = s_gru + cfg.user_weight * m.user_habit + m.manual_bias +
                        cfg.dict_prefix_weight * m.dict_score;
    final_items.push_back(ScoredItem{m.text, total, m.sources, m.is_pinned});
  }

  std::stable_sort(final_items.begin(), final_items.end(),
                   [](const ScoredItem& a, const ScoredItem& b) {
                     if (a.is_pinned != b.is_pinned)
                       return a.is_pinned;
                     return a.score > b.score;
                   });

  const size_t n_out = std::min(limit, final_items.size());
  for (size_t i = 0; i < n_out; ++i) {
    std::memset(&out_candidates[i], 0, sizeof(RimeLmPredictCandidate));
    const auto& item = final_items[i];
    const size_t copy_len =
        std::min(item.text.size(), sizeof(out_candidates[i].text) - 1);
    std::memcpy(out_candidates[i].text, item.text.data(), copy_len);
    out_candidates[i].text[copy_len] = '\0';
    out_candidates[i].score = item.score;
    out_candidates[i].sources = item.sources;
    out_candidates[i].is_pinned = item.is_pinned ? 1u : 0u;
  }
  return n_out;
}

bool PredictionService::LearnPredictedWord(RimeSessionId session_id,
                                           const char* context_utf8,
                                           const char* committed_utf8,
                                           bool selected_from_prediction) {
  if (!committed_utf8 || committed_utf8[0] == '\0')
    return false;

  rime::an<rime::Session> session;
  rime::Context* ctx = nullptr;
  rime::Schema* schema = nullptr;
  std::string raw_ctx;
  ResolveSessionContext(session_id, context_utf8, &session, &ctx, &schema,
                        &raw_ctx);

  if (ctx && ctx->get_option("ascii_mode")) {
    return false;
  }

  const EffectiveLmConfig cfg =
      LmConfigManager::instance().Resolve(schema ? schema->config() : nullptr);
  if (!cfg.enabled || !cfg.enable_predict) {
    return false;
  }

  std::string_view committed(committed_utf8);
  if (!HasCjkCharacter(committed))
    return false;
  const size_t total_chars = CountUtf8Codepoints(committed);
  if (total_chars == 0 || total_chars > kMaxLearnTotalChars)
    return false;

  BumpTurnEpoch();
  std::lock_guard<std::mutex> lock(mutex_);
  // 150ms deduplication applies only to regular (non-prediction) commits.
  if (!selected_from_prediction && ShouldDedupRegularCommitLocked(committed)) {
    return true;
  }

  EnsureResourcesLocked(cfg, true, true);
  if (!user_store_.IsOpen())
    return false;

  std::vector<std::string> words;
  if (total_chars <= 4 && IsValidChineseTargetWord(committed, 1, 7, 23)) {
    words.emplace_back(committed);
  } else {
    const bool traditional = IsTraditionalMode(ctx, &gru_model_, committed);
    words = SegmentTextLocked(schema, cfg, committed, traditional);
  }

  std::string rolling_ctx = CleanContextTail(raw_ctx, 32u);
  bool learned_any = false;
  for (const auto& w : words) {
    if (!IsValidChineseTargetWord(w, 1, 7, 23))
      continue;
    if (!rolling_ctx.empty()) {
      learned_any |=
          user_store_.LearnTransition(rolling_ctx, w, selected_from_prediction);
    }
    rolling_ctx += w;
    rolling_ctx = CleanContextTail(rolling_ctx, 32u);
  }

  if (!selected_from_prediction) {
    RecordRegularCommitLocked(committed);
  }
  return learned_any;
}

void PredictionService::LearnCommitSequence(
    const EffectiveLmConfig& cfg,
    std::string_view initial_context,
    const std::vector<std::string>& words,
    std::string_view full_surface_text) {
  if (!cfg.enabled || !cfg.enable_predict || words.empty())
    return;

  BumpTurnEpoch();
  std::lock_guard<std::mutex> lock(mutex_);
  if (!full_surface_text.empty() &&
      ShouldDedupRegularCommitLocked(full_surface_text)) {
    return;
  }

  EnsureResourcesLocked(cfg, false, true);
  if (!user_store_.IsOpen())
    return;

  std::string rolling_ctx = CleanContextTail(initial_context, 32u);
  for (const auto& w : words) {
    if (!IsValidChineseTargetWord(w, 1, 7, 23))
      continue;
    if (!rolling_ctx.empty()) {
      user_store_.LearnTransition(rolling_ctx, w, false);
    }
    rolling_ctx += w;
    rolling_ctx = CleanContextTail(rolling_ctx, 32u);
  }

  if (!full_surface_text.empty()) {
    RecordRegularCommitLocked(full_surface_text);
  }
}

bool PredictionService::AdjustPredictedWord(RimeSessionId session_id,
                                            const char* context_utf8,
                                            const char* candidate_utf8,
                                            RimeLmPredictAction action) {
  if (!candidate_utf8 || candidate_utf8[0] == '\0')
    return false;

  rime::an<rime::Session> session;
  rime::Context* ctx = nullptr;
  rime::Schema* schema = nullptr;
  std::string raw_ctx;
  ResolveSessionContext(session_id, context_utf8, &session, &ctx, &schema,
                        &raw_ctx);

  const EffectiveLmConfig cfg =
      LmConfigManager::instance().Resolve(schema ? schema->config() : nullptr);
  if (!cfg.enabled || !cfg.enable_predict) {
    return false;
  }

  char cleaned_buf[192];
  const std::string_view cleaned_ctx =
      CleanContextTailToBuffer(raw_ctx, cleaned_buf, sizeof(cleaned_buf), 32u);

  std::lock_guard<std::mutex> lock(mutex_);
  EnsureResourcesLocked(cfg, false, true);
  if (!user_store_.IsOpen())
    return false;
  return user_store_.ApplyAction(cleaned_ctx, candidate_utf8, action);
}

double PredictionService::ScoreGrammarTransition(const EffectiveLmConfig& cfg,
                                                 bool dict_weighted,
                                                 std::string_view context_utf8,
                                                 std::string_view word_utf8,
                                                 bool allow_new_ctx,
                                                 bool* created_new_ctx) {
  if (created_new_ctx)
    *created_new_ctx = false;
  if (!cfg.enabled || !cfg.enable_grammar || cfg.grammar_scale <= 0.0f ||
      !HasCjkCharacter(word_utf8)) {
    return kNativeGrammarPenalty;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  EnsureResourcesLocked(cfg, true, true);

  char cleaned_buf[192];
  const std::string_view cleaned_ctx = CleanContextTailToBuffer(
      context_utf8, cleaned_buf, sizeof(cleaned_buf), 32u);
  const float beta_user = 0.6f * (cfg.user_weight / 1.5f);
  const float user_gain =
      (user_store_.IsOpen() && beta_user > 0.0f)
          ? user_store_.ComputeUserBigramGain(cleaned_ctx, word_utf8)
          : 0.0f;

  if (!gru_model_.IsLoaded()) {
    // Graceful no-model fallback: combine native penalty scale with user habit
    // gain.
    const double score =
        kNativeGrammarPenalty + static_cast<double>(beta_user * user_gain);
    return std::min(-0.05, score);
  }

  const float eta_dict = dict_weighted ? 0.25f : 0.0f;
  const bool traditional = gru_model_.LooksTraditional(cleaned_ctx) ||
                           gru_model_.LooksTraditional(word_utf8);
  char simp_ctx_buf[192];
  char simp_word_buf[128];
  const std::string_view simp_ctx =
      traditional ? gru_model_.ConvertT2SToBuffer(cleaned_ctx, simp_ctx_buf,
                                                  sizeof(simp_ctx_buf))
                  : cleaned_ctx;
  const std::string_view simp_word =
      traditional ? gru_model_.ConvertT2SToBuffer(word_utf8, simp_word_buf,
                                                  sizeof(simp_word_buf))
                  : word_utf8;

  const ContextCacheSlot* slot =
      gru_model_.EnsureContextCached(simp_ctx, allow_new_ctx, created_new_ctx);
  const WordScoreResult ws = gru_model_.ScoreWord(slot, simp_word);

  const double raw =
      static_cast<double>(cfg.grammar_scale) *
          static_cast<double>(ws.cond_logp) -
      static_cast<double>(eta_dict) * static_cast<double>(ws.unigram_logp) +
      static_cast<double>(beta_user) * static_cast<double>(user_gain);
  return std::min(-0.05, raw);
}

double PredictionService::ScoreRerankSentence(
    const EffectiveLmConfig& cfg,
    rime::Schema* schema,
    rime::Config* config,
    std::string_view preceding_cleaned_utf8,
    const std::vector<std::string>& words,
    bool traditional_mode,
    bool has_explicit_eos) {
  if (words.empty())
    return 0.0;
  BumpTurnEpoch();
  std::lock_guard<std::mutex> lock(mutex_);
  EnsureResourcesLocked(cfg, true, true);

  const bool has_model = gru_model_.IsLoaded();
  const bool weighted =
      has_model ? dict_recall_.ProbeDictionaryWeighted(schema, config, cfg)
                : false;
  const float eta_dict = weighted ? 0.25f : 0.0f;
  const float beta_user = 0.6f * (cfg.user_weight / 1.5f);

  std::string rolling_surface(preceding_cleaned_utf8);
  std::string rolling_simp =
      (has_model &&
       (traditional_mode || gru_model_.LooksTraditional(rolling_surface)))
          ? gru_model_.ConvertT2S(rolling_surface)
          : rolling_surface;

  double total = 0.0;
  char simp_word_buf[128];
  for (const auto& w : words) {
    if (!HasCjkCharacter(w)) {
      total += kNativeGrammarPenalty;
      continue;
    }
    const float user_gain =
        (user_store_.IsOpen() && beta_user > 0.0f)
            ? user_store_.ComputeUserBigramGain(rolling_surface, w)
            : 0.0f;
    if (has_model) {
      const std::string_view simp_w =
          (traditional_mode || gru_model_.LooksTraditional(w))
              ? gru_model_.ConvertT2SToBuffer(w, simp_word_buf,
                                              sizeof(simp_word_buf))
              : std::string_view(w);
      const ContextCacheSlot* slot =
          gru_model_.EnsureContextCached(rolling_simp, true, nullptr);
      const WordScoreResult ws = gru_model_.ScoreWord(slot, simp_w);
      const double step =
          static_cast<double>(ws.cond_logp) -
          static_cast<double>(eta_dict) * static_cast<double>(ws.unigram_logp) +
          static_cast<double>(beta_user) * static_cast<double>(user_gain);
      total += std::min(-0.05, step);
      rolling_simp.append(simp_w.data(), simp_w.size());
      rolling_simp = CleanContextTail(rolling_simp, 32u);
    } else {
      total += static_cast<double>(beta_user * user_gain);
    }
    rolling_surface += w;
    rolling_surface = CleanContextTail(rolling_surface, 32u);
  }

  if (has_explicit_eos && has_model) {
    const float eos_logp = gru_model_.ScoreEosFromContext(rolling_simp);
    total += std::min(-0.05, static_cast<double>(eos_logp));
  }
  return total;
}

double PredictionService::ScoreRerankWord(
    const EffectiveLmConfig& cfg,
    rime::Schema* schema,
    rime::Config* config,
    std::string_view preceding_cleaned_utf8,
    std::string_view word_utf8,
    bool traditional_mode) {
  std::vector<std::string> single{std::string(word_utf8)};
  return ScoreRerankSentence(cfg, schema, config, preceding_cleaned_utf8,
                             single, traditional_mode, false);
}

bool PredictionService::ProbeDictionaryWeighted(rime::Schema* schema,
                                                rime::Config* config,
                                                const EffectiveLmConfig& cfg) {
  std::lock_guard<std::mutex> lock(mutex_);
  return dict_recall_.ProbeDictionaryWeighted(schema, config, cfg);
}

std::vector<std::string> PredictionService::SegmentForLearning(
    rime::Schema* schema,
    const EffectiveLmConfig& cfg,
    std::string_view text) {
  std::lock_guard<std::mutex> lock(mutex_);
  EnsureResourcesLocked(cfg, true, false);
  const bool traditional =
      gru_model_.IsLoaded() && gru_model_.LooksTraditional(text);
  return SegmentTextLocked(schema, cfg, text, traditional);
}

void PredictionService::FlushUserDb() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (user_store_.IsOpen()) {
    user_store_.Flush();
  }
}

bool PredictionService::ExportUserTsv(const char* tsv_path) {
  if (!tsv_path || tsv_path[0] == '\0')
    return false;
  const EffectiveLmConfig cfg = LmConfigManager::instance().Resolve(nullptr);
  std::lock_guard<std::mutex> lock(mutex_);
  if (!user_store_.IsOpen()) {
    if (!cfg.enabled)
      return false;
    rime::path db_path = cfg.resolved_user_db_path.empty()
                             ? LmConfigManager::ResolveUserDbPath("user_lm.bin")
                             : cfg.resolved_user_db_path;
    if (!user_store_.Open(db_path))
      return false;
  }
  return user_store_.ExportTsv(rime::path(tsv_path));
}

bool PredictionService::ImportUserTsv(const char* tsv_path) {
  if (!tsv_path || tsv_path[0] == '\0')
    return false;
  const EffectiveLmConfig cfg = LmConfigManager::instance().Resolve(nullptr);
  std::lock_guard<std::mutex> lock(mutex_);
  if (!user_store_.IsOpen()) {
    if (!cfg.enabled)
      return false;
    rime::path db_path = cfg.resolved_user_db_path.empty()
                             ? LmConfigManager::ResolveUserDbPath("user_lm.bin")
                             : cfg.resolved_user_db_path;
    if (!user_store_.Open(db_path))
      return false;
  }
  return user_store_.ImportTsv(rime::path(tsv_path));
}

void PredictionService::TrimMemory() {
  BumpTurnEpoch();
  std::lock_guard<std::mutex> lock(mutex_);
  if (user_store_.IsOpen()) {
    user_store_.Flush();
    user_store_.Close();
  }
  gru_model_.Unload();
  dict_recall_.TrimMemory();
  last_failed_model_path_.clear();
}

void PredictionService::OnHostConfigured() {
  BumpTurnEpoch();
  std::lock_guard<std::mutex> lock(mutex_);
  last_failed_model_path_.clear();
}

bool PredictionService::HasLoadedModelForTesting() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return gru_model_.IsLoaded();
}

bool PredictionService::HasOpenUserDbForTesting() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return user_store_.IsOpen();
}

bool PredictionService::HasArenaForTesting() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return gru_model_.has_arena();
}

}  // namespace rime::lm
