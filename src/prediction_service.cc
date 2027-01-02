// Copyright RIME Developers. Distributed under the BSD License.

#include "prediction_service.h"

#include <rime/candidate.h>
#include <rime/commit_history.h>
#include <rime/composition.h>
#include <rime/service.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <unordered_set>
#include <utility>
#include "commit_observer.h"
#include "lm_format.h"
#include "lm_text_utils.h"

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace rime::lm {

namespace {

constexpr double kNativeGrammarPenalty = -13.815510557964274;
constexpr size_t kNeuralTopK = 36u;
constexpr size_t kMaxLearnTotalChars = 32u;

uint64_t ComputeModelFileFingerprint(const rime::path& p) {
  if (p.empty())
    return 0;
#if defined(_WIN32)
  std::error_code ec;
  if (!std::filesystem::exists(p, ec))
    return 0;
  auto ft = std::filesystem::last_write_time(p, ec);
  auto sz = std::filesystem::file_size(p, ec);
  uint64_t data[2] = {static_cast<uint64_t>(ft.time_since_epoch().count()),
                      static_cast<uint64_t>(sz)};
  return Fnv1a64(data, sizeof(data));
#else
  struct stat st{};
  if (::stat(p.c_str(), &st) != 0)
    return 0;
#if defined(__APPLE__)
  uint64_t data[4] = {static_cast<uint64_t>(st.st_ino),
                      static_cast<uint64_t>(st.st_mtimespec.tv_sec),
                      static_cast<uint64_t>(st.st_mtimespec.tv_nsec),
                      static_cast<uint64_t>(st.st_size)};
#else
  uint64_t data[4] = {static_cast<uint64_t>(st.st_ino),
                      static_cast<uint64_t>(st.st_mtim.tv_sec),
                      static_cast<uint64_t>(st.st_mtim.tv_nsec),
                      static_cast<uint64_t>(st.st_size)};
#endif
  return Fnv1a64(data, sizeof(data));
#endif
}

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
    if (explicit_context_utf8 != nullptr) {
      // Host explicitly specified editor preceding text (including "" when editor field is empty!).
      out_raw_ctx->assign(explicit_context_utf8);
    } else if (*out_ctx && !(*out_ctx)->commit_history().empty()) {
      *out_raw_ctx = PredictionService::BuildCommitHistoryTail(
          (*out_ctx)->commit_history(), 32u);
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

PredictionService::~PredictionService() {
  CancelAndJoinPrefetch();
}

void PredictionService::StartAsyncPrefetch(Lm3Model::HotPrefetchHandle handle) {
  if (!handle.valid())
    return;
  // Tiny models (< 1 MB, e.g. synthetic test fixtures) span only a few pages;
  // advise inline in microseconds without spawning a worker thread.
  if (handle.file_size < (1u << 20)) {
    Lm3Model::ExecuteHotPrefetch(handle);
    return;
  }
  const uint64_t epoch =
      prefetch_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1u;
  std::lock_guard<std::mutex> pf_lock(prefetch_lifecycle_mutex_);
  if (prefetch_thread_.joinable()) {
    prefetch_thread_.join();
  }
  prefetch_thread_ = std::thread([h = std::move(handle), epoch, this]() {
    Lm3Model::ExecuteHotPrefetch(h, &prefetch_epoch_, epoch);
  });
}

void PredictionService::CancelAndJoinPrefetch() {
  prefetch_epoch_.fetch_add(1, std::memory_order_acq_rel);
  std::lock_guard<std::mutex> pf_lock(prefetch_lifecycle_mutex_);
  if (prefetch_thread_.joinable()) {
    prefetch_thread_.join();
  }
}

std::string PredictionService::BuildCommitHistoryTail(
    const rime::CommitHistory& history,
    size_t max_chars) {
  if (history.empty() || max_chars == 0)
    return {};
  std::string combined;
  for (const auto& rec : history) {
    if (rec.type == "reverse_lookup" || rec.type == "raw") {
      continue;
    }
    if (!rec.text.empty()) {
      combined += rec.text;
    }
  }
  return CleanContextTail(combined, max_chars);
}

namespace {
std::atomic<uint64_t> g_compose_seq_counter{1};
thread_local std::string tls_compose_prefix;
thread_local std::chrono::steady_clock::time_point tls_compose_start{};
thread_local uint64_t tls_compose_epoch = 0;
thread_local uint64_t tls_compose_seq = 0;
thread_local bool tls_has_compose_start = false;
thread_local bool tls_in_lm3_pre_seed_pass = false;
}  // namespace

void PredictionService::SetThreadComposePrefix(std::string prefix) {
  tls_compose_prefix = std::move(prefix);
}

const std::string& PredictionService::ThreadComposePrefix() {
  return tls_compose_prefix;
}

void PredictionService::MarkThreadComposeStart() {
  tls_compose_start = std::chrono::steady_clock::now();
  tls_compose_epoch = instance().turn_epoch();
  tls_compose_seq = g_compose_seq_counter.fetch_add(1, std::memory_order_relaxed);
  tls_has_compose_start = true;
}

void PredictionService::MarkThreadComposeStartAtForTesting(
    std::chrono::steady_clock::time_point t0) {
  tls_compose_start = t0;
  tls_compose_epoch = instance().turn_epoch();
  tls_compose_seq = g_compose_seq_counter.fetch_add(1, std::memory_order_relaxed);
  tls_has_compose_start = true;
}

uint64_t PredictionService::CurrentThreadComposeSeq() {
  if (!tls_has_compose_start || tls_compose_seq == 0ULL) {
    return 0ULL;
  }
  const auto age_us =
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - tls_compose_start)
          .count();
  if (age_us < 0 || age_us >= 250000) {
    return 0ULL;
  }
  return tls_compose_seq;
}

bool PredictionService::TryGetThreadComposeStart(
    uint64_t expected_epoch,
    std::chrono::steady_clock::time_point* out_start) {
  if (!tls_has_compose_start) {
    return false;
  }
  if (tls_compose_seq == 0ULL && tls_compose_epoch != expected_epoch) {
    return false;
  }
  if (out_start) {
    *out_start = tls_compose_start;
  }
  return true;
}

void PredictionService::ClearThreadComposeStart() {
  tls_has_compose_start = false;
  tls_compose_seq = 0ULL;
}

void PredictionService::ClearThreadComposePrefix() {
  tls_compose_prefix.clear();
}

void PredictionService::SetThreadInLm3PreSeedPass(bool active) {
  tls_in_lm3_pre_seed_pass = active;
}

bool PredictionService::IsThreadInLm3PreSeedPass() {
  return tls_in_lm3_pre_seed_pass;
}

void PredictionService::BeginGrammarTurn() {
  grammar_turns_.fetch_add(1, std::memory_order_relaxed);
}

void PredictionService::RecordGrammarBudgetOverrun(bool is_secondary_pass) {
  if (is_secondary_pass) {
    secondary_overrun_turns_.fetch_add(1, std::memory_order_relaxed);
  } else {
    budget_overrun_turns_.fetch_add(1, std::memory_order_relaxed);
  }
}

bool PredictionService::GetRuntimeStats(RimeLmRuntimeStats* out_stats) const {
  if (!out_stats || out_stats->data_size <= 0) {
    return false;
  }
  uint64_t arena = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    arena = static_cast<uint64_t>(lm3_model_.arena_bytes());
  }
  if (RIME_STRUCT_HAS_MEMBER(*out_stats, out_stats->grammar_turns)) {
    out_stats->grammar_turns = grammar_turns_.load(std::memory_order_relaxed);
  }
  if (RIME_STRUCT_HAS_MEMBER(*out_stats, out_stats->budget_overrun_turns)) {
    out_stats->budget_overrun_turns =
        budget_overrun_turns_.load(std::memory_order_relaxed);
  }
  if (RIME_STRUCT_HAS_MEMBER(*out_stats, out_stats->secondary_overrun_turns)) {
    out_stats->secondary_overrun_turns =
        secondary_overrun_turns_.load(std::memory_order_relaxed);
  }
  if (RIME_STRUCT_HAS_MEMBER(*out_stats, out_stats->arena_bytes)) {
    out_stats->arena_bytes = arena;
  }
  return true;
}

void PredictionService::ResetRuntimeStats() {
  grammar_turns_.store(0, std::memory_order_relaxed);
  budget_overrun_turns_.store(0, std::memory_order_relaxed);
  secondary_overrun_turns_.store(0, std::memory_order_relaxed);
}

bool PredictionService::IsTraditionalMode(rime::Context* ctx,
                                          const Lm3Model* model,
                                          std::string_view text) {
  if (ContextOptionsWantTraditional(ctx))
    return true;
  if (ContextOptionsForceSimplified(ctx))
    return false;
  if (model && model->IsLoaded() && model->LooksTraditional(text) &&
      !model->LooksSimplifiedOnly(text)) {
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
  return lm3_model_.IsLoaded() && lm3_model_.LooksTraditional(text) &&
         !lm3_model_.LooksSimplifiedOnly(text);
}

void PredictionService::EnsureResourcesLocked(const EffectiveLmConfig& cfg,
                                              bool need_model,
                                              bool need_user_db,
                                              bool skip_stat_if_open) {
  if (need_user_db && !cfg.resolved_user_db_path.empty()) {
    const bool already_open =
        skip_stat_if_open && user_store_.IsOpen() &&
        user_store_.db_path().native() == cfg.resolved_user_db_path.native();
    if (!already_open) {
      bool in_backoff = false;
      if (!user_store_.IsOpen() &&
          last_failed_user_db_path_.native() ==
              cfg.resolved_user_db_path.native()) {
        const auto elapsed =
            std::chrono::steady_clock::now() - last_failed_user_db_time_;
        if (elapsed >= std::chrono::steady_clock::duration::zero() &&
            elapsed < std::chrono::seconds(5)) {
          in_backoff = true;
        }
      }
      if (!in_backoff) {
        if (user_store_.Open(cfg.resolved_user_db_path)) {
          last_failed_user_db_path_.clear();
        } else {
          last_failed_user_db_path_ = cfg.resolved_user_db_path;
          last_failed_user_db_time_ = std::chrono::steady_clock::now();
        }
      }
    }
  }
  if (need_model && !cfg.resolved_model_path.empty()) {
    const auto now = std::chrono::steady_clock::now();
    const bool path_matches_loaded =
        lm3_model_.IsLoaded() &&
        lm3_model_.model_path().native() == cfg.resolved_model_path.native();
    if (skip_stat_if_open && path_matches_loaded) {
      const auto since_stat = now - last_model_stat_time_;
      if (since_stat >= std::chrono::steady_clock::duration::zero() &&
          since_stat < std::chrono::seconds(2)) {
        return;
      }
    }
    last_model_stat_time_ = now;
    const uint64_t disk_fp =
        ComputeModelFileFingerprint(cfg.resolved_model_path);
    if (path_matches_loaded && disk_fp != 0 &&
        disk_fp == loaded_model_fingerprint_) {
      return;
    }
    if (last_failed_model_path_.native() == cfg.resolved_model_path.native() &&
        disk_fp == last_failed_model_fingerprint_) {
      return;
    }
    lm3_model_.Unload();
    if (!Lm3Model::HasLm3Magic(cfg.resolved_model_path) ||
        !lm3_model_.Load(cfg.resolved_model_path)) {
      lm3_model_.Unload();
      loaded_model_fingerprint_ = 0;
      last_failed_model_path_ = cfg.resolved_model_path;
      last_failed_model_fingerprint_ = disk_fp;
    } else {
      loaded_model_fingerprint_ = disk_fp;
      last_failed_model_path_.clear();
      last_failed_model_fingerprint_ = 0;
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

  if (lm3_model_.IsLoaded()) {
    if (traditional) {
      std::string simp = lm3_model_.ConvertT2S(text);
      if (CountUtf8Codepoints(simp) == CountUtf8Codepoints(text)) {
        auto simp_words = lm3_model_.SegmentWordsViterbi(simp);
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
      words = lm3_model_.SegmentWordsViterbi(text);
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
    std::string_view committed_text,
    bool had_preceding_ctx) {
  last_regular_commit_text_.assign(committed_text);
  last_regular_commit_time_ = std::chrono::steady_clock::now();
  has_last_regular_commit_ = true;
  last_regular_commit_had_ctx_ = had_preceding_ctx;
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
  if (ctx && context_utf8 != nullptr) {
    RememberContextExternalPrefixLocked(ctx, cleaned_ctx);
  }
  EnsureResourcesLocked(cfg, true, true, /*skip_stat_if_open=*/false);

  const bool has_model = lm3_model_.IsLoaded();
  const bool traditional = IsTraditionalMode(ctx, &lm3_model_, cleaned_ctx);

  struct MergedCandidate {
    std::string text;
    float neural_logp = 0.0f;
    float unigram_logp = -6.0f;
    float assoc_utility = 0.0f;
    uint8_t assoc_flags = 0;
    bool has_assoc_utility = false;
    bool has_neural = false;
    bool has_unigram = false;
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
      // while preserving its negative manual_bias if Neural or Dict recalls it.
      if (user_originated &&
          (cfg.user_weight > 0.0f || u.is_pinned || u.manual_bias > 0.0f)) {
        m.sources |= kRimeLmSourceUser;
        m.can_emit = true;
      }
    }
  }

  // Way 2: Neural Semantic Layer (RIMELM03 MatFormer+MoE+PLE).
  float top24_min_logp = -6.0f;
  if (has_model) {
    char simp_ctx_buf[192];
    const std::string_view model_ctx =
        traditional ? lm3_model_.ConvertT2SToBuffer(cleaned_ctx, simp_ctx_buf,
                                                    sizeof(simp_ctx_buf))
                    : cleaned_ctx;
    std::vector<NeuralCandidate> neural_cands;
    const bool pred_ok = lm3_model_.PredictTopK(
        model_ctx, kNeuralTopK, lm3_model_.prefer_tier2_predict(),
        &neural_cands, &top24_min_logp);
    if (pred_ok) {
      char disp_buf[128];
      auto add_neural = [&](const NeuralCandidate& nc, bool only_if_absent) {
        const std::string_view display =
            traditional ? lm3_model_.ConvertS2TToBuffer(nc.text, disp_buf,
                                                        sizeof(disp_buf))
                        : std::string_view(nc.text);
        if (!IsValidChineseTargetWord(display, 1, 7, 63))
          return;
        if (only_if_absent) {
          for (const auto& existing : merged) {
            if (existing.text == display)
              return;
          }
        }
        auto& m = get_or_add(display);
        if (!m.has_neural || nc.logp > m.neural_logp) {
          m.neural_logp = nc.logp;
          m.has_neural = true;
          m.unigram_logp = nc.unigram_logp;
          m.has_unigram = true;
          m.assoc_utility = nc.assoc_utility;
          m.assoc_flags = nc.assoc_flags;
          m.has_assoc_utility = nc.has_assoc_utility;
        }
        m.sources |= kRimeLmSourceNeural;
        m.can_emit = true;
      };
      for (const auto& nc : neural_cands) {
        add_neural(nc, false);
      }
      if (!model_ctx.empty()) {
        std::vector<NeuralCandidate> rollout_cands;
        const bool roll_ok = lm3_model_.RolloutTwoStepPhrases(
            model_ctx, neural_cands, 4u, 3u, lm3_model_.prefer_tier2_predict(),
            &rollout_cands);
        if (roll_ok) {
          for (const auto& rc : rollout_cands) {
            add_neural(rc, true);
          }
        }
      }
    }
  }

  // Way 3: Main Dictionary Bounded Prefix Recall
  if (schema && cfg.dict_prefix_weight > 0.0f) {
    auto dict_cands = dict_recall_.Recall(schema, cfg, cleaned_ctx, has_model);
    char simp_dc_buf[128];
    for (const auto& dc : dict_cands) {
      auto& m = get_or_add(dc.text);
      if (dc.score > m.dict_score) {
        m.dict_score = dc.score;
      }
      if (has_model && !m.has_neural && (m.sources & kRimeLmSourceUser) == 0) {
        const std::string_view simp_dc =
            traditional ? lm3_model_.ConvertT2SToBuffer(dc.text, simp_dc_buf,
                                                        sizeof(simp_dc_buf))
                        : std::string_view(dc.text);
        uint32_t vid = 0;
        if (lm3_model_.LookupTokenId(simp_dc, &vid)) {
          float sc_out = -6.0f;
          char simp_ctx_dc[192];
          const std::string_view model_ctx_dc =
              traditional
                  ? lm3_model_.ConvertT2SToBuffer(
                        cleaned_ctx, simp_ctx_dc, sizeof(simp_ctx_dc))
                  : cleaned_ctx;
          if (lm3_model_.ScoreVocabSubsetForContext(
                  model_ctx_dc, &vid, 1, lm3_model_.prefer_tier2_predict(),
                  &sc_out)) {
            m.neural_logp = sc_out;
            m.unigram_logp = lm3_model_.UnigramById(vid);
            m.assoc_utility = lm3_model_.AssocUtilityById(vid);
            m.assoc_flags = lm3_model_.AssocFlagsById(vid);
            m.has_assoc_utility = true;
            m.has_neural = true;
            m.has_unigram = true;
          }
        }
      }
      m.sources |= kRimeLmSourceDict;
      m.can_emit = true;
    }
  }

  const float neural_oov_baseline =
      has_model ? std::min(-5.5f, top24_min_logp - 0.5f) : 0.0f;
  const size_t ctx_char_len = CountUtf8Codepoints(cleaned_ctx);
  const bool ctx_ends_greeting_hao =
      cleaned_ctx.size() >= 6u &&
      (cleaned_ctx.substr(cleaned_ctx.size() - 6u) == "你好" ||
       cleaned_ctx.substr(cleaned_ctx.size() - 6u) == "您好");
  const bool ctx_ends_xiwang =
      cleaned_ctx.size() >= 6u &&
      cleaned_ctx.substr(cleaned_ctx.size() - 6u) == "希望";
  const bool ctx_ends_singular_pronoun =
      cleaned_ctx.size() >= 3u &&
      (cleaned_ctx.substr(cleaned_ctx.size() - 3u) == "我" ||
       cleaned_ctx.substr(cleaned_ctx.size() - 3u) == "你" ||
       cleaned_ctx.substr(cleaned_ctx.size() - 3u) == "他" ||
       cleaned_ctx.substr(cleaned_ctx.size() - 3u) == "她" ||
       cleaned_ctx.substr(cleaned_ctx.size() - 3u) == "它");

  struct ScoredItem {
    std::string text;
    float score = 0.0f;
    float raw_logp = -6.0f;
    float unigram_logp = -6.0f;
    uint8_t char_len = 0;
    uint8_t assoc_flags = 0;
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
    // Prevent cross-boundary greeting re-splice ("你好" + "意思" -> "你好意思",
    // "你好" + "久" -> "你好久") or bound plural suffix ("我" + "们") when user
    // already committed a standalone word.
    if (!m.is_pinned && (m.sources & kRimeLmSourceUser) == 0) {
      if (ctx_ends_greeting_hao &&
          (m.text.rfind("意思", 0) == 0 || m.text.rfind("久", 0) == 0 ||
           m.text.rfind("像", 0) == 0)) {
        continue;
      }
      if (ctx_ends_xiwang &&
          (m.text == "这些信息" || m.text == "这些建议" ||
           m.text == "以上信息" || m.text == "上述信息")) {
        continue;
      }
      if (ctx_ends_singular_pronoun && m.text == "们") {
        continue;
      }
    }
    const bool is_local_blocked =
        std::find(local_blocked.begin(), local_blocked.end(), m.text) !=
        local_blocked.end();
    if (is_local_blocked)
      continue;
    if (user_store_.IsOpen() && user_store_.IsGloballyBlocked(m.text))
      continue;

    const size_t char_len = CountUtf8Codepoints(m.text);
    const float s_neural =
        has_model ? (m.has_neural ? m.neural_logp : neural_oov_baseline) : 0.0f;
    // Dedicated association utility formula (RIMELM03): decouples next-word
    // association utility (expected saved keystrokes + calibrated utility bias)
    // from sentence-making log P.
    float utility_adj = 0.0f;
    if (has_model && m.has_neural && !m.is_pinned &&
        (m.sources & kRimeLmSourceUser) == 0) {
      if (m.has_assoc_utility) {
        constexpr float kKeystrokeSavingGamma = 0.35f;
        float saved_keys =
            char_len >= 2u
                ? static_cast<float>(2u * std::min<size_t>(char_len, 5u) - 1u)
                : 0.0f;
        // Single-char prefix word completion (e.g. "微 -> 信/博", "苹 -> 果"):
        // completing a 2-char dictionary word from its 1st char saves ~2 keys.
        if (ctx_char_len == 1u && char_len == 1u && m.dict_score > 0.0f) {
          saved_keys = std::max(saved_keys, 2.0f);
        }
        const float ks_gain =
            saved_keys > 0.0f ? (kKeystrokeSavingGamma * std::log2(1.0f + saved_keys))
                              : 0.0f;
        float b_util = m.assoc_utility;
        if ((m.assoc_flags & kLmAssocFlagStopword) != 0 && s_neural >= -0.75f) {
          // Near-deterministic collocation: soften half of the stopword
          // penalty so natural fixed endings can surface cleanly.
          b_util *= 0.45f;
        }
        utility_adj = ks_gain + b_util;
      } else if (m.has_unigram) {
        const float clamped_uni = std::clamp(m.unigram_logp, -9.5f, -2.5f);
        utility_adj = -0.22f * (clamped_uni + 6.0f);
        if (char_len >= 2u && char_len <= 4u && s_neural > -5.0f &&
            s_neural <= 0.5f) {
          utility_adj += 0.18f;
        }
      }
    }
    // Under a loaded neural model, dict prefix recall acts as a gentle lexicon
    // confirmation tie-breaker (<= +0.50 at default weight 0.8) instead of a
    // +1.92 blind override; in no-model fallback keep full dict_score weight.
    const float dict_bonus =
        has_model
            ? (0.35f * cfg.dict_prefix_weight * std::min(m.dict_score, 1.8f))
            : (cfg.dict_prefix_weight * m.dict_score);
    // Mildly penalize accidental multi-char context echo (e.g.
    // "今天天气->天气") while keeping 1-char reduplication ("想->想", "看->看")
    // and user words intact.
    float echo_penalty = 0.0f;
    if (has_model && !m.is_pinned && (m.sources & kRimeLmSourceUser) == 0 &&
        m.text.size() <= cleaned_ctx.size() && char_len >= 2u &&
        cleaned_ctx.substr(cleaned_ctx.size() - m.text.size()) == m.text) {
      echo_penalty = -2.5f;
    }
    const float total = s_neural + utility_adj + cfg.user_weight * m.user_habit +
                        m.manual_bias + dict_bonus + echo_penalty;
    final_items.push_back(ScoredItem{
        m.text, total, s_neural, m.has_unigram ? m.unigram_logp : -6.0f,
        static_cast<uint8_t>(std::min<size_t>(char_len, 255u)), m.assoc_flags,
        m.sources, m.is_pinned});
  }

  std::stable_sort(final_items.begin(), final_items.end(),
                   [](const ScoredItem& a, const ScoredItem& b) {
                     if (a.is_pinned != b.is_pinned)
                       return a.is_pinned;
                     return a.score > b.score;
                   });

  // Single-char high-frequency stopword diversity cap (RIMELM03 utility head):
  // open-ended contexts defer low-certainty generic 1-char stopwords behind
  // content words, and allow at most 1 high-certainty stopword in the Top-K bar.
  if (has_model && final_items.size() > limit) {
    constexpr size_t kMaxStopInBar = 1u;
    std::vector<ScoredItem> primary;
    std::vector<ScoredItem> deferred;
    primary.reserve(final_items.size());
    size_t stop_char_count = 0;
    for (auto& item : final_items) {
      const bool is_flagged_stop =
          (item.assoc_flags & kLmAssocFlagStopword) != 0;
      const bool is_generic_stop =
          !item.is_pinned && (item.sources & kRimeLmSourceUser) == 0 &&
          item.char_len == 1u && is_flagged_stop;
      const bool defer_low_cert_stop =
          is_generic_stop && item.raw_logp < -1.80f;
      if (is_generic_stop &&
          (defer_low_cert_stop || stop_char_count >= kMaxStopInBar)) {
        deferred.push_back(std::move(item));
      } else {
        if (is_generic_stop)
          ++stop_char_count;
        primary.push_back(std::move(item));
      }
    }
    for (auto& item : deferred) {
      primary.push_back(std::move(item));
    }
    final_items.swap(primary);
  }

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
  const bool allow_learn =
      cfg.enabled &&
      (selected_from_prediction
           ? cfg.enable_predict
           : (cfg.enable_predict || cfg.enable_grammar || cfg.enable_reranker));
  if (!allow_learn) {
    return false;
  }

  std::string_view committed(committed_utf8);
  if (!HasCjkCharacter(committed))
    return false;
  const size_t total_chars = CountUtf8Codepoints(committed);
  if (total_chars == 0 || total_chars > kMaxLearnTotalChars)
    return false;

  // Record bypass association commits into Rime's session commit_history so
  // immediately following typing sees the selected word as preceding context.
  if (selected_from_prediction && ctx != nullptr) {
    ctx->commit_history().Push(
        rime::CommitRecord("lm_predict", std::string(committed)));
  }

  BumpTurnEpoch();
  std::lock_guard<std::mutex> lock(mutex_);
  std::string rolling_ctx = CleanContextTail(raw_ctx, 32u);
  const bool is_recent_regular_dup =
      !selected_from_prediction && ShouldDedupRegularCommitLocked(committed);
  if (is_recent_regular_dup &&
      (last_regular_commit_had_ctx_ || rolling_ctx.empty())) {
    return true;
  }

  EnsureResourcesLocked(cfg, true, true);
  if (!user_store_.IsOpen())
    return false;

  std::vector<std::string> words;
  if (total_chars <= 4 && IsValidChineseTargetWord(committed, 1, 7, 23)) {
    words.emplace_back(committed);
  } else {
    const bool traditional = IsTraditionalMode(ctx, &lm3_model_, committed);
    words = SegmentTextLocked(schema, cfg, committed, traditional);
  }

  if (is_recent_regular_dup) {
    // CommitObserver already learned any internal transitions for this commit
    // with an empty commit_history; supply only the missing boundary link from
    // host documentContextBeforeInput -> words[0].
    for (const auto& w : words) {
      if (!IsValidChineseTargetWord(w, 1, 7, 23))
        continue;
      (void)user_store_.LearnTransition(rolling_ctx, w, false);
      break;
    }
    last_regular_commit_had_ctx_ = true;
    return true;
  }

  const bool had_initial_ctx = !rolling_ctx.empty();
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

  if (!selected_from_prediction && (learned_any || words.size() >= 2u)) {
    RecordRegularCommitLocked(committed, had_initial_ctx);
  }
  return learned_any;
}

bool PredictionService::RecordBypassCommit(RimeSessionId session_id,
                                           const char* committed_utf8) {
  if (session_id == 0 || !committed_utf8 || committed_utf8[0] == '\0')
    return false;
  auto session = rime::Service::instance().GetSession(session_id);
  rime::Context* ctx = session ? session->context() : nullptr;
  rime::Schema* schema = session ? session->schema() : nullptr;
  if (!ctx || ctx->get_option("ascii_mode"))
    return false;

  const EffectiveLmConfig cfg =
      LmConfigManager::instance().Resolve(schema ? schema->config() : nullptr);
  if (!cfg.enabled)
    return false;

  std::string_view committed(committed_utf8);
  if (!HasCjkCharacter(committed))
    return false;
  const size_t total_chars = CountUtf8Codepoints(committed);
  if (total_chars == 0 || total_chars > kMaxLearnTotalChars)
    return false;

  ctx->commit_history().Push(
      rime::CommitRecord("lm_predict", std::string(committed)));
  BumpTurnEpoch();
  return true;
}

void PredictionService::LearnCommitSequence(
    const EffectiveLmConfig& cfg,
    std::string_view initial_context,
    const std::vector<std::string>& words,
    std::string_view full_surface_text) {
  if (!cfg.enabled || !cfg.auto_learn_commits ||
      !(cfg.enable_predict || cfg.enable_grammar || cfg.enable_reranker) ||
      words.empty())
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
  const bool had_initial_ctx = !rolling_ctx.empty();
  bool learned_any = false;
  for (const auto& w : words) {
    if (!IsValidChineseTargetWord(w, 1, 7, 23))
      continue;
    if (!rolling_ctx.empty()) {
      learned_any |= user_store_.LearnTransition(rolling_ctx, w, false);
    }
    rolling_ctx += w;
    rolling_ctx = CleanContextTail(rolling_ctx, 32u);
  }

  if (!full_surface_text.empty() && (learned_any || words.size() >= 2u)) {
    RecordRegularCommitLocked(full_surface_text, had_initial_ctx);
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
                                                 bool* created_new_ctx,
                                                 bool speculative,
                                                 bool context_already_clean,
                                                 bool schema_prefers_simplified,
                                                 size_t* out_inference_steps) {
  if (created_new_ctx)
    *created_new_ctx = false;
  if (out_inference_steps)
    *out_inference_steps = 0u;
  if (!cfg.enabled || !cfg.enable_grammar || cfg.grammar_scale <= 0.0f ||
      !HasCjkCharacter(word_utf8)) {
    return kNativeGrammarPenalty;
  }

  const float beta_user = 0.6f * (cfg.user_weight / 1.5f);
  std::lock_guard<std::mutex> lock(mutex_);
  EnsureResourcesLocked(cfg, true, /*need_user_db=*/(beta_user > 0.0f),
                        /*skip_stat_if_open=*/true);

  char cleaned_buf[192];
  const std::string_view cleaned_ctx =
      context_already_clean
          ? context_utf8
          : CleanContextTailToBuffer(context_utf8, cleaned_buf,
                                     sizeof(cleaned_buf), 32u);
  const float user_gain =
      (beta_user > 0.0f && user_store_.HasActiveEntries())
          ? user_store_.ComputeUserBigramGain(cleaned_ctx, word_utf8)
          : 0.0f;

  if (!lm3_model_.IsLoaded()) {
    const double score =
        kNativeGrammarPenalty + static_cast<double>(beta_user * user_gain);
    return std::min(-0.05, score);
  }

  char s_ctx[192], s_w[128];
  std::string_view sc = cleaned_ctx;
  std::string_view sw = word_utf8;
  double trad_pen = 0.0;
  if (schema_prefers_simplified) {
    const size_t trad_chars = lm3_model_.CountTraditionalChars(word_utf8);
    if (trad_chars > 0) {
      trad_pen = -3.5 * static_cast<double>(trad_chars);
    }
  } else {
    if (lm3_model_.LooksTraditional(cleaned_ctx)) {
      sc = lm3_model_.ConvertT2SToBuffer(cleaned_ctx, s_ctx, sizeof(s_ctx));
    }
    if (lm3_model_.LooksTraditional(word_utf8)) {
      sw = lm3_model_.ConvertT2SToBuffer(word_utf8, s_w, sizeof(s_w));
    }
  }

  // When called purely to build stock Poet baseline seeds ahead of
  // QueryWithLm3 -> DecodeLm3WordGraph, reuse any already-cached root KV slot
  // and O(1) Marisa unigram priors without running redundant Transformer steps.
  const bool eff_allow_new_ctx =
      allow_new_ctx && !tls_in_lm3_pre_seed_pass;
  bool local_created = false;
  const Lm3GrammarScore ws = lm3_model_.ScoreWordForGrammar(
      sc, sw, eff_allow_new_ctx, &local_created, out_inference_steps,
      speculative);
  if (created_new_ctx) {
    *created_new_ctx = local_created;
  }
  const float eta = dict_weighted ? 0.25f : 0.0f;
  const double raw =
      static_cast<double>(cfg.grammar_scale) *
          (static_cast<double>(ws.cond_logp) +
           static_cast<double>(ws.oov_split_credit) -
           static_cast<double>(eta * ws.unigram_logp)) +
      static_cast<double>(beta_user * user_gain) + trad_pen;
  return std::min(-0.05, raw);
}

bool PredictionService::HasOovMultiCharWords(
    const EffectiveLmConfig& cfg,
    const std::vector<std::string>& words,
    bool traditional_mode) {
  std::lock_guard<std::mutex> lock(mutex_);
  EnsureResourcesLocked(cfg, true, false, /*skip_stat_if_open=*/true);
  if (!lm3_model_.IsLoaded())
    return false;
  char simp_buf[128];
  for (const auto& w : words) {
    if (w.empty() || !HasCjkCharacter(w))
      continue;
    const std::string_view simp =
        (traditional_mode || lm3_model_.LooksTraditional(w))
            ? lm3_model_.ConvertT2SToBuffer(w, simp_buf, sizeof(simp_buf))
            : std::string_view(w);
    uint32_t vid = 0;
    if (CountUtf8Codepoints(simp) >= 2u &&
        !lm3_model_.LookupTokenId(simp, &vid)) {
      return true;
    }
  }
  return false;
}

bool PredictionService::HasStrayTraditionalChars(const EffectiveLmConfig& cfg,
                                                 std::string_view text) {
  std::lock_guard<std::mutex> lock(mutex_);
  EnsureResourcesLocked(cfg, true, false, /*skip_stat_if_open=*/true);
  if (!lm3_model_.IsLoaded())
    return false;
  return lm3_model_.CountTraditionalChars(text) > 0u;
}

size_t PredictionService::CountUntonedSyllableDiffs(
    rime::Schema* schema,
    const EffectiveLmConfig& cfg,
    const rime::Code& a,
    const rime::Code& b) {
  if (a == b)
    return 0u;
  std::lock_guard<std::mutex> lock(mutex_);
  return dict_recall_.CountUntonedSyllableDiffs(schema, cfg, a, b);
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
  EnsureResourcesLocked(cfg, true, true, /*skip_stat_if_open=*/false);

  (void)schema;
  (void)config;
  const float beta_u = 0.6f * (cfg.user_weight / 1.5f);
  double u_tot = 0.0;
  if (beta_u > 0.0f && user_store_.HasActiveEntries()) {
    std::string rs(preceding_cleaned_utf8);
    for (const auto& w : words) {
      if (!HasCjkCharacter(w))
        continue;
      u_tot += beta_u * user_store_.ComputeUserBigramGain(rs, w);
      rs = CleanContextTail(rs + w, 32u);
    }
  }
  if (!lm3_model_.IsLoaded()) {
    double non_cjk_pen = 0.0;
    for (const auto& w : words) {
      if (!HasCjkCharacter(w))
        non_cjk_pen += kNativeGrammarPenalty;
    }
    return u_tot + non_cjk_pen;
  }

  std::vector<std::string> simp_words;
  simp_words.reserve(words.size());
  for (const auto& w : words) {
    if (HasCjkCharacter(w)) {
      simp_words.push_back((traditional_mode || lm3_model_.LooksTraditional(w))
                               ? lm3_model_.ConvertT2S(w)
                               : w);
    }
  }
  const std::string p_simp =
      (traditional_mode || lm3_model_.LooksTraditional(preceding_cleaned_utf8))
          ? lm3_model_.ConvertT2S(preceding_cleaned_utf8)
          : std::string(preceding_cleaned_utf8);
  return static_cast<double>(lm3_model_.ScoreSentenceWords(
             p_simp, simp_words, has_explicit_eos,
             lm3_model_.prefer_tier2_compose())) +
         u_tot;
}

double PredictionService::ScoreRerankSentencePoet(
    const EffectiveLmConfig& cfg,
    std::string_view preceding_cleaned_utf8,
    const std::vector<std::string>& genuine_words,
    std::string_view genuine_sentence_utf8,
    const std::vector<std::string>& user_words,
    bool traditional_mode,
    bool has_explicit_eos,
    bool enable_implicit_clause_end) {
  if (genuine_words.empty() || genuine_sentence_utf8.empty())
    return 0.0;
  std::lock_guard<std::mutex> lock(mutex_);
  EnsureResourcesLocked(cfg, true, true, /*skip_stat_if_open=*/true);

  double user_total = 0.0;
  const float beta_u = 0.6f * (cfg.user_weight / 1.5f);
  if (beta_u > 0.0f && !user_words.empty() && user_store_.HasActiveEntries()) {
    std::string rs(preceding_cleaned_utf8);
    for (const auto& w : user_words) {
      if (!w.empty() && HasCjkCharacter(w)) {
        user_total += beta_u * user_store_.ComputeUserBigramGain(rs, w);
        rs = CleanContextTail(rs + w, 32u);
      }
    }
  }
  if (!lm3_model_.IsLoaded()) {
    return user_total;
  }

  double stray_trad_penalty = 0.0;
  if (!traditional_mode) {
    const size_t trad_chars =
        lm3_model_.CountTraditionalChars(genuine_sentence_utf8);
    if (trad_chars > 0) {
      stray_trad_penalty = -4.5 * static_cast<double>(trad_chars);
    }
  }

  std::vector<std::string> simp_words;
  simp_words.reserve(genuine_words.size());
  for (const auto& w : genuine_words) {
    if (HasCjkCharacter(w)) {
      simp_words.push_back(traditional_mode ? lm3_model_.ConvertT2S(w) : w);
    }
  }
  const std::string p_simp =
      (traditional_mode || lm3_model_.LooksTraditional(preceding_cleaned_utf8))
          ? lm3_model_.ConvertT2S(preceding_cleaned_utf8)
          : std::string(preceding_cleaned_utf8);
  const bool need_end =
      has_explicit_eos ||
      (enable_implicit_clause_end &&
       CountUtf8Codepoints(genuine_sentence_utf8) >= 6u);
  return static_cast<double>(lm3_model_.ScoreSentenceWords(
             p_simp, simp_words, need_end,
             lm3_model_.prefer_tier2_compose())) +
         user_total + stray_trad_penalty;
}

double PredictionService::ScoreRerankSentenceFmm(
    const EffectiveLmConfig& cfg,
    std::string_view preceding_cleaned_utf8,
    std::string_view genuine_sentence_utf8,
    const std::vector<std::string>& user_words,
    bool traditional_mode,
    bool has_explicit_eos,
    bool enable_implicit_clause_end) {
  if (genuine_sentence_utf8.empty())
    return 0.0;
  std::lock_guard<std::mutex> lock(mutex_);
  EnsureResourcesLocked(cfg, true, true, /*skip_stat_if_open=*/true);

  const float beta_user = 0.6f * (cfg.user_weight / 1.5f);
  double user_total = 0.0;
  if (beta_user > 0.0f && !user_words.empty() &&
      user_store_.HasActiveEntries()) {
    std::string rolling_surface(preceding_cleaned_utf8);
    for (const auto& w : user_words) {
      if (w.empty() || !HasCjkCharacter(w))
        continue;
      const float g = user_store_.ComputeUserBigramGain(rolling_surface, w);
      user_total += static_cast<double>(beta_user) * static_cast<double>(g);
      rolling_surface += w;
      rolling_surface = CleanContextTail(rolling_surface, 32u);
    }
  }
  if (!lm3_model_.IsLoaded()) {
    return user_total;
  }

  double stray_trad_penalty = 0.0;
  if (!traditional_mode) {
    const size_t trad_chars =
        lm3_model_.CountTraditionalChars(genuine_sentence_utf8);
    if (trad_chars > 0) {
      stray_trad_penalty = -4.5 * static_cast<double>(trad_chars);
    }
  }

  std::string p_simp =
      (traditional_mode || lm3_model_.LooksTraditional(preceding_cleaned_utf8))
          ? lm3_model_.ConvertT2S(preceding_cleaned_utf8)
          : std::string(preceding_cleaned_utf8);
  std::string s_simp =
      traditional_mode ? lm3_model_.ConvertT2S(genuine_sentence_utf8)
                       : std::string(genuine_sentence_utf8);
  auto seg_words = lm3_model_.SegmentWordsViterbi(s_simp);
  const bool need_end =
      has_explicit_eos ||
      (enable_implicit_clause_end &&
       CountUtf8Codepoints(genuine_sentence_utf8) >= 6u);
  return static_cast<double>(lm3_model_.ScoreSentenceWords(
             p_simp, seg_words, need_end,
             lm3_model_.prefer_tier2_compose())) +
         user_total + stray_trad_penalty;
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
  const bool traditional = lm3_model_.IsLoaded() &&
                           lm3_model_.LooksTraditional(text) &&
                           !lm3_model_.LooksSimplifiedOnly(text);
  return SegmentTextLocked(schema, cfg, text, traditional);
}

void PredictionService::FlushUserDb() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (user_store_.IsOpen()) {
    user_store_.Flush();
  }
}

bool PredictionService::EnsureUserDbOpenForTsvLocked(
    const EffectiveLmConfig& cfg) {
  if (user_store_.IsOpen()) {
    const rime::path current_path = user_store_.db_path();
    return user_store_.Open(current_path);
  }
  if (!cfg.enabled)
    return false;
  rime::path db_path = cfg.resolved_user_db_path.empty()
                           ? LmConfigManager::ResolveUserDbPath("user_lm.bin")
                           : cfg.resolved_user_db_path;
  return user_store_.Open(db_path);
}

bool PredictionService::ExportUserTsv(const char* tsv_path) {
  if (!tsv_path || tsv_path[0] == '\0')
    return false;
  const EffectiveLmConfig cfg = LmConfigManager::instance().Resolve(nullptr);
  std::lock_guard<std::mutex> lock(mutex_);
  if (!EnsureUserDbOpenForTsvLocked(cfg))
    return false;
  return user_store_.ExportTsv(rime::path(tsv_path));
}

bool PredictionService::ImportUserTsv(const char* tsv_path) {
  if (!tsv_path || tsv_path[0] == '\0')
    return false;
  const EffectiveLmConfig cfg = LmConfigManager::instance().Resolve(nullptr);
  std::lock_guard<std::mutex> lock(mutex_);
  if (!EnsureUserDbOpenForTsvLocked(cfg))
    return false;
  return user_store_.ImportTsv(rime::path(tsv_path));
}

void PredictionService::RememberSchemaConfig(
    const PartialYamlLmConfig& schema_yaml,
    bool has_schema_yaml) {
  if (!has_schema_yaml)
    return;
  const uint64_t cur_reset_ep = LmConfigManager::instance().reset_epoch();
  std::lock_guard<std::mutex> lock(mutex_);
  last_schema_yaml_ = schema_yaml;
  last_schema_reset_epoch_ = cur_reset_ep;
  has_last_schema_yaml_ = true;
}

void PredictionService::PreloadForConfig(const EffectiveLmConfig& cfg,
                                         bool open_existing_user_db) {
  if (!cfg.enabled)
    return;
  bool need_user_db = false;
  if (open_existing_user_db && !cfg.resolved_user_db_path.empty()) {
    std::error_code ec;
    need_user_db =
        std::filesystem::is_regular_file(cfg.resolved_user_db_path, ec);
  }
  Lm3Model::HotPrefetchHandle handle;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    EnsureResourcesLocked(cfg, /*need_model=*/true, need_user_db,
                          /*skip_stat_if_open=*/true);
    if (lm3_model_.IsLoaded() &&
        last_prefetched_model_path_.native() !=
            lm3_model_.model_path().native()) {
      handle = lm3_model_.MakeHotPrefetchHandle();
      last_prefetched_model_path_ = lm3_model_.model_path();
    }
  }
  if (handle.valid()) {
    StartAsyncPrefetch(std::move(handle));
  }
}

bool PredictionService::Prewarm() {
  EffectiveLmConfig cfg = LmConfigManager::instance().Resolve(nullptr);
  if (!cfg.enabled) {
    const uint64_t cur_reset_ep = LmConfigManager::instance().reset_epoch();
    PartialYamlLmConfig saved_yaml;
    bool has_saved = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (has_last_schema_yaml_ && last_schema_reset_epoch_ == cur_reset_ep) {
        saved_yaml = last_schema_yaml_;
        has_saved = true;
      }
    }
    if (has_saved) {
      cfg =
          LmConfigManager::instance().ResolveWithCachedYaml(saved_yaml, true);
    }
  }
  if (!cfg.enabled)
    return false;

  CancelAndJoinPrefetch();
  Lm3Model::HotPrefetchHandle handle;
  bool loaded = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    EnsureResourcesLocked(cfg, /*need_model=*/true,
                          /*need_user_db=*/(cfg.user_weight > 0.0f),
                          /*skip_stat_if_open=*/false);
    loaded = lm3_model_.IsLoaded();
    if (loaded) {
      handle = lm3_model_.MakeHotPrefetchHandle();
      last_prefetched_model_path_ = lm3_model_.model_path();
    }
  }
  if (handle.valid()) {
    Lm3Model::ExecuteHotPrefetch(handle);
  }
  return loaded;
}

void PredictionService::TrimMemory() {
  CancelAndJoinPrefetch();
  BumpTurnEpoch();
  std::lock_guard<std::mutex> lock(mutex_);
  if (user_store_.IsOpen()) {
    user_store_.Flush();
    user_store_.Close();
  }
  lm3_model_.Unload();
  dict_recall_.TrimMemory();
  for (auto& kv : external_ctx_by_context_) {
    kv.second.life_conn.disconnect();
  }
  external_ctx_by_context_.clear();
  loaded_model_fingerprint_ = 0;
  last_model_stat_time_ = {};
  last_failed_model_fingerprint_ = 0;
  last_failed_model_path_.clear();
  last_prefetched_model_path_.clear();
  last_failed_user_db_path_.clear();
}

void PredictionService::Shutdown() {
  TrimMemory();
  std::lock_guard<std::mutex> lock(mutex_);
  last_schema_yaml_ = PartialYamlLmConfig{};
  last_schema_reset_epoch_ = 0;
  has_last_schema_yaml_ = false;
}

void PredictionService::OnHostConfigured() {
  host_config_epoch_.fetch_add(1, std::memory_order_acq_rel);
  BumpTurnEpoch();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    last_failed_model_path_.clear();
    last_failed_model_fingerprint_ = 0;
    last_failed_user_db_path_.clear();
  }
  const EffectiveLmConfig cfg = LmConfigManager::instance().Resolve(nullptr);
  if (!cfg.enabled) {
    CancelAndJoinPrefetch();
    return;
  }
  std::error_code ec;
  if (!cfg.resolved_model_path.empty() &&
      std::filesystem::is_regular_file(cfg.resolved_model_path, ec)) {
    PreloadForConfig(cfg, /*open_existing_user_db=*/false);
  }
}

bool PredictionService::HasLoadedModelForTesting() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return lm3_model_.IsLoaded();
}

bool PredictionService::HasOpenUserDbForTesting() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return user_store_.IsOpen();
}

bool PredictionService::HasArenaForTesting() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return lm3_model_.arena_bytes() > 0;
}

bool PredictionService::IsLm3Active(const EffectiveLmConfig& cfg) {
  if (!cfg.enabled)
    return false;
  std::lock_guard<std::mutex> lock(mutex_);
  EnsureResourcesLocked(cfg, /*need_model=*/true, /*need_user_db=*/false,
                        /*skip_stat_if_open=*/true);
  return lm3_model_.IsLoaded();
}

void PredictionService::RememberContextExternalPrefixLocked(
    rime::Context* ctx,
    std::string_view cleaned_ctx) {
  if (!ctx)
    return;
  std::string hist_snap =
      ctx->commit_history().empty()
          ? std::string()
          : BuildCommitHistoryTail(ctx->commit_history(), 36u);
  for (auto it = external_ctx_by_context_.begin();
       it != external_ctx_by_context_.end();) {
    if (!it->second.life_conn.connected()) {
      it = external_ctx_by_context_.erase(it);
    } else {
      ++it;
    }
  }
  if (external_ctx_by_context_.size() > 32 &&
      external_ctx_by_context_.find(ctx) == external_ctx_by_context_.end()) {
    for (auto& kv : external_ctx_by_context_) {
      kv.second.life_conn.disconnect();
    }
    external_ctx_by_context_.clear();
  }
  auto& slot = external_ctx_by_context_[ctx];
  slot.cleaned_ctx = std::string(cleaned_ctx);
  slot.commit_history_snapshot = std::move(hist_snap);
  if (!slot.life_conn.connected()) {
    slot.life_conn = ctx->update_notifier().connect([](rime::Context*) {});
  }
}

void PredictionService::RememberContextExternalPrefix(
    rime::Context* ctx,
    std::string_view cleaned_ctx) {
  if (!ctx)
    return;
  std::lock_guard<std::mutex> lock(mutex_);
  RememberContextExternalPrefixLocked(ctx, cleaned_ctx);
}

void PredictionService::ForgetContextExternalPrefix(const rime::Context* ctx) {
  if (!ctx)
    return;
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = external_ctx_by_context_.find(ctx);
  if (it != external_ctx_by_context_.end()) {
    it->second.life_conn.disconnect();
    external_ctx_by_context_.erase(it);
  }
}

std::string PredictionService::ResolvePrecedingContextForCompose(
    rime::Context* ctx,
    size_t span_start) const {
  if (!ctx)
    return {};
  const std::string cur_hist =
      ctx->commit_history().empty()
          ? std::string()
          : BuildCommitHistoryTail(ctx->commit_history(), 36u);
  std::string raw;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = external_ctx_by_context_.find(ctx);
    if (it != external_ctx_by_context_.end() &&
        it->second.life_conn.connected()) {
      const auto& st = it->second;
      if (cur_hist == st.commit_history_snapshot) {
        // Zero new Rime commits since host explicitly synced cursor context
        // (including "" when switching to an empty text field!).
        raw = st.cleaned_ctx;
      } else if (st.commit_history_snapshot.empty()) {
        raw = st.cleaned_ctx + cur_hist;
      } else if (cur_hist.size() > st.commit_history_snapshot.size() &&
                 cur_hist.rfind(st.commit_history_snapshot, 0) == 0) {
        raw = st.cleaned_ctx +
              cur_hist.substr(st.commit_history_snapshot.size());
      } else {
        raw = cur_hist;
      }
    } else {
      raw = cur_hist;
    }
  }
  if (span_start > 0) {
    for (const rime::Segment& seg : ctx->composition()) {
      if (seg.end <= span_start) {
        if (auto sel = seg.GetSelectedCandidate()) {
          raw += sel->text();
        }
      } else {
        break;
      }
    }
  }
  return CleanContextTail(raw, 40u);
}

std::vector<Lm3LatticeHypothesis> PredictionService::DecodeLm3WordGraph(
    const EffectiveLmConfig& cfg,
    const std::map<int, std::map<int, rime::DictEntryList>>& graph,
    size_t total_length,
    std::string_view preceding_cleaned_utf8,
    bool dict_weighted,
    bool traditional_mode,
    size_t max_hypotheses) {
  std::map<int, std::map<int, std::vector<Lm3GraphEdge>>> adapted;
  for (const auto& sv : graph) {
    auto& dst_s = adapted[sv.first];
    for (const auto& ev : sv.second) {
      auto& vec = dst_s[ev.first];
      vec.reserve(ev.second.size());
      for (const auto& ent : ev.second) {
        vec.push_back(Lm3GraphEdge{ent, 0.0});
      }
    }
  }
  return DecodeLm3WordGraph(cfg, adapted, total_length, preceding_cleaned_utf8,
                            dict_weighted, traditional_mode, {}, max_hypotheses);
}

std::vector<Lm3LatticeHypothesis> PredictionService::DecodeLm3WordGraph(
    const EffectiveLmConfig& cfg,
    const std::map<int, std::map<int, std::vector<Lm3GraphEdge>>>& graph,
    size_t total_length,
    std::string_view preceding_cleaned_utf8,
    bool dict_weighted,
    bool traditional_mode,
    const std::vector<Lm3SeedHypothesis>& seed_hypotheses,
    size_t max_hypotheses) {
  std::vector<Lm3LatticeHypothesis> results;
  if (total_length == 0 || (graph.empty() && seed_hypotheses.empty()) ||
      max_hypotheses == 0) {
    return results;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  EnsureResourcesLocked(cfg, true, /*need_user_db=*/(cfg.user_weight > 0.0f),
                        /*skip_stat_if_open=*/true);
  if (!lm3_model_.IsLoaded())
    return results;

  const auto& rw = lm3_model_.ranker_weights();
  const std::string p_simp =
      (traditional_mode || lm3_model_.LooksTraditional(preceding_cleaned_utf8))
          ? lm3_model_.ConvertT2S(preceding_cleaned_utf8)
          : std::string(preceding_cleaned_utf8);

  struct BeamPath {
    std::vector<rime::an<rime::DictEntry>> entries;
    std::vector<std::string> simp_words;
    std::vector<size_t> end_positions;
    double fast_score = 0.0;
    double lex_weight_sum = 0.0;
    double spell_cred_sum = 0.0;
    double lookahead_sum = 0.0;
    double user_gain_sum = 0.0;
    double trad_pen_sum = 0.0;
    uint64_t root_word_hash = 0ULL;
    uint64_t prev_surface_hash = 0ULL;
    int last_start_pos = -1;
    uint64_t surface_hash = 14695981039346656037ULL;
  };

  auto hash_text = [](uint64_t h, const std::string& s) -> uint64_t {
    for (unsigned char c : s) {
      h = (h ^ c) * 1099511628211ULL;
    }
    return h;
  };

  // Pre-encode Zero-Leakage Cloze Bidirectional Span-Pool Lookahead (< 40 us!)
  // along the max-weight dictionary segmentation spine [p_0=0, p_1, ..., p_S=total_length].
  const bool enable_lookahead = (rw.lookahead_scale > 0.01f);
  std::vector<size_t> spine_bounds;
  std::vector<float> span_vecs;
  if (enable_lookahead && total_length >= 2) {
    std::vector<double> dp_best(total_length + 1, -1e18);
    std::vector<int> dp_prev(total_length + 1, -1);
    dp_best[0] = 0.0;
    for (const auto& sv : graph) {
      const int sp = sv.first;
      if (sp < 0 || static_cast<size_t>(sp) >= total_length ||
          dp_best[sp] <= -1e17) {
        continue;
      }
      for (const auto& ev : sv.second) {
        const int ep = ev.first;
        if (ep <= sp || static_cast<size_t>(ep) > total_length ||
            ev.second.empty()) {
          continue;
        }
        double best_edge = -1e18;
        for (const auto& ed : ev.second) {
          if (!ed.entry || ed.entry->text.empty() ||
              !HasCjkCharacter(ed.entry->text)) {
            continue;
          }
          std::string sw_ed = traditional_mode
                                  ? lm3_model_.ConvertT2S(ed.entry->text)
                                  : ed.entry->text;
          uint32_t dummy_id = 0;
          const bool in_v_ed = lm3_model_.LookupTokenId(sw_ed, &dummy_id);
          const double sc = ed.entry->weight + std::min(0.0, ed.spell_cred) +
                            (in_v_ed ? 2.2 : 0.0);
          if (sc > best_edge) {
            best_edge = sc;
          }
        }
        if (best_edge <= -1e17) continue;
        const double cand_sc = dp_best[sp] + best_edge - (sp == 0 ? 0.0 : 0.55);
        if (cand_sc > dp_best[ep]) {
          dp_best[ep] = cand_sc;
          dp_prev[ep] = sp;
        }
      }
    }
    if (dp_prev[total_length] >= 0) {
      int cur = static_cast<int>(total_length);
      while (cur >= 0) {
        spine_bounds.push_back(static_cast<size_t>(cur));
        cur = dp_prev[cur];
      }
      std::reverse(spine_bounds.begin(), spine_bounds.end());
    }
    const size_t num_spans =
        (spine_bounds.size() >= 3 && spine_bounds.size() <= 33)
            ? (spine_bounds.size() - 1u)
            : 0u;
    if (num_spans >= 2) {
      Lm3SpanPool pools[32]{};
      for (size_t s = 0; s < num_spans; ++s) {
        const int a = static_cast<int>(spine_bounds[s]);
        const int b = static_cast<int>(spine_bounds[s + 1]);
        auto sit = graph.find(a);
        if (sit == graph.end()) continue;
        auto eit = sit->second.find(b);
        if (eit == sit->second.end()) continue;
        float raw_lp[8]{};
        float max_lp = -1e30f;
        size_t cnt = 0;
        for (const auto& ed : eit->second) {
          if (cnt >= 8) break;
          if (!ed.entry || ed.entry->text.empty() ||
              !HasCjkCharacter(ed.entry->text)) {
            continue;
          }
          std::string sw = traditional_mode
                               ? lm3_model_.ConvertT2S(ed.entry->text)
                               : ed.entry->text;
          uint32_t vid = 0;
          if (!lm3_model_.LookupTokenId(sw, &vid)) {
            uint32_t sub_ids[8];
            const size_t n_sub = lm3_model_.TokenizeViterbi(sw, sub_ids, 8);
            if (n_sub == 0) continue;
            // Pick the primary multi-char content head (e.g. "毁灭" in "毁灭时",
            // "原来" in "原来是") rather than a trailing 1-char particle; skip
            // special/<UNK> IDs (< 4, since "<UNK>" is 5 ASCII bytes > 3-byte CJK!)
            // and tie-break equal max byte-length sub-tokens by lower unigram
            // (higher self-information content head, e.g. "颤" over "发" in "发颤")!
            size_t best_k = 0;
            size_t best_len = 0;
            float best_uni = 1e9f;
            bool found_valid = false;
            for (size_t k = 0; k < n_sub; ++k) {
              if (sub_ids[k] < 4u) continue;
              const size_t slen = lm3_model_.GetTokenString(sub_ids[k]).size();
              const float u_k = lm3_model_.UnigramById(sub_ids[k]);
              if (!found_valid || slen > best_len ||
                  (slen == best_len && u_k < best_uni)) {
                best_len = slen;
                best_k = k;
                best_uni = u_k;
                found_valid = true;
              }
            }
            if (!found_valid) continue;
            vid = sub_ids[best_k];
          }
          if (vid < 4u) continue;
          bool dup_vid = false;
          for (size_t j = 0; j < cnt; ++j) {
            if (pools[s].cands[j].token_id == vid) {
              dup_vid = true;
              break;
            }
          }
          if (dup_vid) continue;
          const float ulp = 0.5f * lm3_model_.UnigramById(vid);
          pools[s].cands[cnt].token_id = vid;
          raw_lp[cnt] = ulp;
          if (ulp > max_lp) max_lp = ulp;
          ++cnt;
        }
        pools[s].count = cnt;
        if (cnt > 0) {
          float sexp = 0.0f;
          for (size_t j = 0; j < cnt; ++j) {
            pools[s].cands[j].prior_weight = std::exp(raw_lp[j] - max_lp);
            sexp += pools[s].cands[j].prior_weight;
          }
          const float inv_s = 1.0f / std::max(sexp, 1e-12f);
          for (size_t j = 0; j < cnt; ++j) {
            pools[s].cands[j].prior_weight *= inv_s;
          }
        }
      }
      span_vecs.assign(num_spans * lm3_model_.embed_dim(), 0.0f);
      if (!lm3_model_.EncodeBidirectionalSpans(pools, num_spans,
                                               span_vecs.data())) {
        span_vecs.clear();
      }
    }
  }

  auto try_score_raw_lookahead = [&](size_t s_byte,
                                     size_t e_byte,
                                     std::string_view simp_w,
                                     bool in_v,
                                     uint32_t vid,
                                     const uint32_t* oov_sub,
                                     size_t n_oov,
                                     float* out_raw_la) -> bool {
    if (out_raw_la) *out_raw_la = 0.0f;
    // 1-char syllables have 30-80 homophones while span training sampled top-3
    // Pinyin negatives (creating one-way anti-frequency push on 1-char tokens);
    // restrict span lookahead scoring to >=2-char content tokens (6+ UTF-8 bytes),
    // and report `false` whenever a word has zero >=2-char in-vocab tokens so
    // 2-char OOV words never receive a fabricated 0.0 vs negative mean bonus.
    if (span_vecs.empty() || spine_bounds.size() < 3 || simp_w.size() < 6u)
      return false;
    if (in_v && vid < 4u)
      return false;
    const size_t num_spans = spine_bounds.size() - 1u;
    const size_t E = lm3_model_.embed_dim();
    size_t s_first = num_spans, s_last = 0;
    for (size_t s = 0; s < num_spans; ++s) {
      if (spine_bounds[s] < e_byte && spine_bounds[s + 1] > s_byte) {
        if (s < s_first) s_first = s;
        s_last = s;
      }
    }
    if (s_first >= num_spans) return false;
    auto eval_vec = [&](const float* vec, float* dst) -> bool {
      if (in_v) {
        *dst = lm3_model_.ScoreCandidateLookahead(vec, vid);
        return true;
      }
      if (n_oov == 0) {
        return false;
      }
      float acc = 0.0f;
      size_t multi_cnt = 0;
      for (size_t k = 0; k < n_oov; ++k) {
        if (oov_sub[k] < 4u) return false;
        if (lm3_model_.GetTokenString(oov_sub[k]).size() >= 6u) {
          acc += lm3_model_.ScoreCandidateLookahead(vec, oov_sub[k]);
          ++multi_cnt;
        }
      }
      if (multi_cnt == 0) return false;
      *dst = acc / static_cast<float>(multi_cnt);
      return true;
    };
    float val = 0.0f;
    bool ok = false;
    if (s_first == s_last) {
      ok = eval_vec(span_vecs.data() + s_first * E, &val);
    } else {
      // Multi-span word covering [s_first .. s_last]: average span vectors
      float avg_vec[256]{};
      const float inv_n = 1.0f / static_cast<float>(s_last - s_first + 1u);
      for (size_t s = s_first; s <= s_last; ++s) {
        const float* sv = span_vecs.data() + s * E;
        for (size_t d = 0; d < E; ++d) avg_vec[d] += sv[d] * inv_n;
      }
      ok = eval_vec(avg_vec, &val);
    }
    if (ok && out_raw_la) *out_raw_la = val;
    return ok;
  };

  struct SpanLaBaseline {
    float mean_la = 0.0f;
    bool has_baseline = false;
  };
  std::unordered_map<uint64_t, SpanLaBaseline> span_la_cache;
  if (!span_vecs.empty()) {
    span_la_cache.reserve(64);
  }
  auto get_span_la_baseline = [&](size_t s_byte,
                                  size_t e_byte) -> SpanLaBaseline {
    if (span_vecs.empty()) return {};
    const uint64_t key = (static_cast<uint64_t>(s_byte) << 32) | e_byte;
    auto cit = span_la_cache.find(key);
    if (cit != span_la_cache.end()) return cit->second;

    SpanLaBaseline res{};
    auto sit = graph.find(static_cast<int>(s_byte));
    if (sit != graph.end()) {
      auto eit = sit->second.find(static_cast<int>(e_byte));
      if (eit != sit->second.end()) {
        // Compute prior-weighted mean strictly across Stage-1 active edges [0, 18)
        // that have a genuine multi-char Cloze lookahead score!
        const size_t lim = std::min<size_t>(eit->second.size(), 18u);
        if (lim >= 2) {
          float r_la[18]{};
          float p_w[18];
          std::fill_n(p_w, lim, -1e30f);
          float max_pw = -1e30f;
          size_t valid_cnt = 0;
          for (size_t ei = 0; ei < lim; ++ei) {
            const auto& ed = eit->second[ei];
            if (!ed.entry || ed.entry->text.empty() ||
                !HasCjkCharacter(ed.entry->text)) {
              continue;
            }
            std::string sw_e =
                traditional_mode ? lm3_model_.ConvertT2S(ed.entry->text)
                                 : ed.entry->text;
            uint32_t vid_e = 0;
            const bool inv_e = lm3_model_.LookupTokenId(sw_e, &vid_e);
            uint32_t sub_e[8];
            const size_t nsub_e =
                (!inv_e) ? lm3_model_.TokenizeViterbi(sw_e, sub_e, 8) : 0u;
            float raw_v = 0.0f;
            if (!try_score_raw_lookahead(s_byte, e_byte, sw_e, inv_e, vid_e,
                                         sub_e, nsub_e, &raw_v)) {
              continue;
            }
            float ulp_e = -11.5f;
            if (inv_e) {
              ulp_e = lm3_model_.UnigramById(vid_e);
            } else {
              ulp_e = 0.0f;
              for (size_t k = 0; k < nsub_e; ++k) {
                ulp_e += lm3_model_.UnigramById(sub_e[k]);
              }
            }
            r_la[ei] = raw_v;
            p_w[ei] = 0.5f * ulp_e;
            if (p_w[ei] > max_pw) max_pw = p_w[ei];
            ++valid_cnt;
          }
          if (valid_cnt >= 2) {
            float sexp = 0.0f, mean_v = 0.0f;
            for (size_t ei = 0; ei < lim; ++ei) {
              if (p_w[ei] <= -1e20f) continue;
              const float w = std::exp(p_w[ei] - max_pw);
              sexp += w;
              mean_v += w * r_la[ei];
            }
            if (sexp > 1e-12f) {
              res.mean_la = mean_v / sexp;
              res.has_baseline = true;
            }
          }
        }
      }
    }
    span_la_cache.emplace(key, res);
    return res;
  };

  auto score_centered_lookahead = [&](size_t s_byte,
                                      size_t e_byte,
                                      std::string_view simp_w,
                                      bool in_v,
                                      uint32_t vid,
                                      const uint32_t* oov_sub,
                                      size_t n_oov,
                                      bool* out_has_la = nullptr) -> float {
    if (out_has_la) *out_has_la = false;
    float raw_v = 0.0f;
    if (!try_score_raw_lookahead(s_byte, e_byte, simp_w, in_v, vid, oov_sub,
                                 n_oov, &raw_v)) {
      return 0.0f;
    }
    if (out_has_la) *out_has_la = true;
    const SpanLaBaseline base_la = get_span_la_baseline(s_byte, e_byte);
    if (!base_la.has_baseline) {
      return 0.0f;
    }
    return raw_v - base_la.mean_la;
  };

  constexpr size_t kBeamWidth = 24;
  constexpr size_t kMaxSamePairInBeam = 4;
  constexpr size_t kMaxSameRootInBeam = 10;
  std::map<int, std::vector<BeamPath>> states;
  states[0].push_back(BeamPath{});

  const float beta_u = rw.user_habit_scale * (cfg.user_weight / 1.5f);
  const bool has_u = beta_u > 0.0f && user_store_.HasActiveEntries();

  // Batch-evaluate exact root conditional logp once for all s_pos == 0 in-vocab words!
  std::unordered_map<uint32_t, float> root_cond_map;
  if (auto git0 = graph.find(0); git0 != graph.end()) {
    std::vector<uint32_t> root_vids;
    root_vids.reserve(48);
    for (const auto& ev : git0->second) {
      for (const auto& edge : ev.second) {
        if (!edge.entry || edge.entry->text.empty() ||
            !HasCjkCharacter(edge.entry->text)) {
          continue;
        }
        std::string sw = traditional_mode
                             ? lm3_model_.ConvertT2S(edge.entry->text)
                             : edge.entry->text;
        uint32_t vid = 0;
        if (lm3_model_.LookupTokenId(sw, &vid)) {
          root_vids.push_back(vid);
        }
      }
    }
    if (!root_vids.empty()) {
      std::sort(root_vids.begin(), root_vids.end());
      root_vids.erase(std::unique(root_vids.begin(), root_vids.end()),
                      root_vids.end());
      std::vector<float> root_lps(root_vids.size(), -10.5f);
      if (lm3_model_.ScoreVocabSubsetForContext(
              p_simp, root_vids.data(), root_vids.size(),
              lm3_model_.prefer_tier2_compose(), root_lps.data())) {
        root_cond_map.reserve(root_vids.size());
        for (size_t i = 0; i < root_vids.size(); ++i) {
          root_cond_map[root_vids[i]] = root_lps[i];
        }
      }
    }
  }

  for (const auto& sv : graph) {
    const int s_pos = sv.first;
    auto sit = states.find(s_pos);
    if (sit == states.end() || sit->second.empty())
      continue;
    const auto& src_paths = sit->second;

    for (const auto& ev : sv.second) {
      const int e_pos = ev.first;
      if (e_pos <= s_pos || static_cast<size_t>(e_pos) > total_length)
        continue;
      auto& dst_beam = states[e_pos];

      const size_t stage1_edge_lim =
          std::min<size_t>(ev.second.size(), 18u);

      // Precompute prior-centered Cloze lookahead strictly across valid multi-char
      // edges in [0, stage1_edge_lim); 1-char and 2-char OOV words stay neutral (0.0f).
      std::vector<float> edge_la_centered(stage1_edge_lim, 0.0f);
      if (!span_vecs.empty() && stage1_edge_lim >= 2) {
        for (size_t ei = 0; ei < stage1_edge_lim; ++ei) {
          const auto& ed = ev.second[ei];
          if (!ed.entry || ed.entry->text.empty() ||
              !HasCjkCharacter(ed.entry->text)) {
            continue;
          }
          std::string sw_e =
              traditional_mode ? lm3_model_.ConvertT2S(ed.entry->text)
                               : ed.entry->text;
          uint32_t vid_e = 0;
          const bool inv_e = lm3_model_.LookupTokenId(sw_e, &vid_e);
          uint32_t sub_e[8];
          const size_t nsub_e =
              (!inv_e) ? lm3_model_.TokenizeViterbi(sw_e, sub_e, 8) : 0u;
          edge_la_centered[ei] = score_centered_lookahead(
              static_cast<size_t>(s_pos), static_cast<size_t>(e_pos), sw_e,
              inv_e, vid_e, sub_e, nsub_e);
        }
      }

      for (size_t edge_idx = 0; edge_idx < stage1_edge_lim; ++edge_idx) {
        const auto& edge = ev.second[edge_idx];
        const auto& entry = edge.entry;
        if (!entry || entry->text.empty() || !HasCjkCharacter(entry->text))
          continue;
        std::string sw =
            traditional_mode ? lm3_model_.ConvertT2S(entry->text) : entry->text;
        const size_t trad_chars =
            !traditional_mode ? lm3_model_.CountTraditionalChars(entry->text) : 0u;
        const double stray_trad_pen =
            trad_chars > 0 ? (-3.5 * static_cast<double>(trad_chars)) : 0.0;

        const double spell_cred = std::min(0.0, edge.spell_cred);
        const double lex_w = entry->weight - spell_cred;
        const double la_bonus = static_cast<double>(edge_la_centered[edge_idx]);

        uint32_t vid = 0;
        const bool in_v = lm3_model_.LookupTokenId(sw, &vid);
        uint32_t oov_sub[8];
        const size_t n_oov_sub =
            (!in_v) ? lm3_model_.TokenizeViterbi(sw, oov_sub, 8) : 0u;
        float uni_lp = -13.5f;
        if (in_v && vid >= 4u) {
          uni_lp = lm3_model_.UnigramById(vid);
        } else if (!in_v && n_oov_sub > 0) {
          float u_acc = 0.0f;
          for (size_t k = 0; k < n_oov_sub; ++k) {
            u_acc += (oov_sub[k] >= 4u) ? lm3_model_.UnigramById(oov_sub[k])
                                        : -13.5f;
          }
          uni_lp = u_acc + 0.55f * static_cast<float>(n_oov_sub - 1);
        }

        float root_cond_lp = uni_lp;
        if (s_pos == 0 && in_v) {
          auto rit = root_cond_map.find(vid);
          if (rit != root_cond_map.end()) root_cond_lp = rit->second;
        }

        for (const auto& sp : src_paths) {
          double step_fast = 0.0;
          if (s_pos == 0 && !p_simp.empty()) {
            const double alpha0 = dict_weighted ? 0.22 : 0.04;
            step_fast = alpha0 * lex_w + spell_cred +
                        static_cast<double>(root_cond_lp) +
                        0.65 * static_cast<double>(rw.lookahead_scale) * la_bonus;
          } else if (s_pos == 0) {
            // 0-context sentence start: leverage exact <BOS> initial conditional probability!
            const double base0 =
                dict_weighted
                    ? (0.34 * lex_w + 0.66 * static_cast<double>(root_cond_lp))
                    : static_cast<double>(root_cond_lp);
            step_fast = base0 + spell_cred +
                        0.65 * static_cast<double>(rw.lookahead_scale) * la_bonus;
          } else {
            float colloc = 0.0f;
            if (s_pos > 0 && !sp.simp_words.empty() &&
                (CountUtf8Codepoints(sp.simp_words.back()) >= 2u ||
                 CountUtf8Codepoints(sw) >= 2u)) {
              // Check if (prev_simp_word + sw) forms a single compound Viterbi token in vocab
              // (e.g. "在"+"实施"->"在实施", "这"+"对于"->"这对于"); skip 1-char+1-char
              // function bigrams (e.g. "是"+"一"->"是一") which already exist as 2-char graph
              // edges and would otherwise inflate fragmented 1+1 paths over 2-char words ("异地").
              std::string merged_pair = sp.simp_words.back() + sw;
              uint32_t comp_vid = 0;
              if (lm3_model_.LookupTokenId(merged_pair, &comp_vid)) {
                uint32_t prev_vid = 0;
                const float prev_uni =
                    lm3_model_.LookupTokenId(sp.simp_words.back(), &prev_vid)
                        ? lm3_model_.UnigramById(prev_vid)
                        : -9.5f;
                const float comp_gain =
                    lm3_model_.UnigramById(comp_vid) - (prev_uni + uni_lp);
                if (comp_gain > 0.0f) {
                  colloc += 0.65f * std::min(comp_gain, 4.2f);
                }
              }
            }
            const double base_prior =
                dict_weighted
                    ? (0.48 * lex_w + 0.52 * static_cast<double>(uni_lp))
                    : static_cast<double>(uni_lp);
            const double split_pen = sp.entries.empty() ? 0.0 : -0.55;
            step_fast = base_prior + spell_cred + static_cast<double>(colloc) +
                        0.65 * static_cast<double>(rw.lookahead_scale) * la_bonus +
                        split_pen;
          }

          float u_gain = 0.0f;
          if (has_u) {
            std::string local_ctx(preceding_cleaned_utf8);
            for (const auto& pe : sp.entries) local_ctx += pe->text;
            u_gain = user_store_.ComputeUserBigramGain(
                CleanContextTail(local_ctx, 32u), entry->text);
          }

          const double new_fast = sp.fast_score + step_fast +
                                  static_cast<double>(beta_u * u_gain) +
                                  stray_trad_pen;

          if (dst_beam.size() >= kBeamWidth &&
              new_fast <= dst_beam.back().fast_score) {
            continue;
          }

          const uint64_t nh = hash_text(sp.surface_hash, entry->text);
          const uint64_t cand_root_hash =
              (sp.root_word_hash != 0ULL)
                  ? sp.root_word_hash
                  : hash_text(14695981039346656037ULL, entry->text);
          auto dup = std::find_if(
              dst_beam.begin(), dst_beam.end(),
              [&](const BeamPath& b) { return b.surface_hash == nh; });
          if (dup != dst_beam.end()) {
            if (new_fast <= dup->fast_score) continue;
            dst_beam.erase(dup);
          } else {
            // Preserve per-parent branching cap (<=4 children per parent prefix on the same span),
            // local (prev_word, cur_word) diversity, and sentence-opening root-word diversity!
            const std::string_view prev_w =
                sp.entries.empty() ? std::string_view()
                                   : std::string_view(sp.entries.back()->text);
            size_t same_parent_span_cnt = 0;
            int worst_parent_span_idx = -1;
            size_t same_pair_cnt = 0;
            int worst_same_idx = -1;
            size_t same_root_cnt = 0;
            int worst_root_idx = -1;
            for (size_t bi = 0; bi < dst_beam.size(); ++bi) {
              if (s_pos > 0 &&
                  dst_beam[bi].prev_surface_hash == sp.surface_hash &&
                  dst_beam[bi].last_start_pos == s_pos) {
                ++same_parent_span_cnt;
                worst_parent_span_idx = static_cast<int>(bi);
              }
              if (dst_beam[bi].root_word_hash == cand_root_hash) {
                ++same_root_cnt;
                worst_root_idx = static_cast<int>(bi);
              }
              const auto& be = dst_beam[bi].entries;
              if (!be.empty() && be.back()->text == entry->text) {
                const std::string_view b_prev =
                    (be.size() >= 2) ? std::string_view(be[be.size() - 2]->text)
                                     : std::string_view();
                if (b_prev == prev_w) {
                  ++same_pair_cnt;
                  worst_same_idx = static_cast<int>(bi);
                }
              }
            }
            if (same_parent_span_cnt >= 5 && worst_parent_span_idx >= 0) {
              if (new_fast <= dst_beam[worst_parent_span_idx].fast_score) {
                continue;
              }
              dst_beam.erase(dst_beam.begin() + worst_parent_span_idx);
            } else if (same_pair_cnt >= kMaxSamePairInBeam &&
                       worst_same_idx >= 0) {
              if (new_fast <= dst_beam[worst_same_idx].fast_score) {
                continue;
              }
              dst_beam.erase(dst_beam.begin() + worst_same_idx);
            } else if (dst_beam.size() >= 14 &&
                       same_root_cnt >= kMaxSameRootInBeam &&
                       worst_root_idx >= 0) {
              if (new_fast <= dst_beam[worst_root_idx].fast_score) {
                continue;
              }
              dst_beam.erase(dst_beam.begin() + worst_root_idx);
            }
          }

          BeamPath np;
          np.entries = sp.entries;
          np.entries.push_back(entry);
          np.simp_words = sp.simp_words;
          np.simp_words.push_back(sw);
          np.end_positions = sp.end_positions;
          np.end_positions.push_back(static_cast<size_t>(e_pos));
          np.fast_score = new_fast;
          np.lex_weight_sum = sp.lex_weight_sum + lex_w;
          np.spell_cred_sum = sp.spell_cred_sum + spell_cred;
          np.lookahead_sum = sp.lookahead_sum + la_bonus;
          np.user_gain_sum = sp.user_gain_sum + static_cast<double>(u_gain);
          np.trad_pen_sum = sp.trad_pen_sum + stray_trad_pen;
          np.root_word_hash = cand_root_hash;
          np.prev_surface_hash = sp.surface_hash;
          np.last_start_pos = s_pos;
          np.surface_hash = nh;

          auto ins = std::find_if(
              dst_beam.begin(), dst_beam.end(),
              [&](const BeamPath& b) { return b.fast_score < np.fast_score; });
          dst_beam.insert(ins, std::move(np));
          if (dst_beam.size() > kBeamWidth) {
            dst_beam.pop_back();
          }
        }
      }
    }
  }

  std::vector<BeamPath> finals;
  finals.reserve(20);
  std::unordered_set<uint64_t> seen_hashes;
  seen_hashes.reserve(24);

  // Inject stock Rime / Poet native full-span seed hypotheses FIRST so ScoreTokenTree
  // ALWAYS evaluates the top whole-word Phrase and Poet Sentence hypotheses!
  for (const auto& seed : seed_hypotheses) {
    if (seed.entries.empty() || seed.entries.size() != seed.end_positions.size())
      continue;
    BeamPath sbp;
    sbp.spell_cred_sum = std::min(0.0, seed.spell_cred_sum);
    double raw_w_sum = 0.0;
    std::string rolling_u(preceding_cleaned_utf8);
    for (size_t k = 0; k < seed.entries.size(); ++k) {
      const auto& ent = seed.entries[k];
      if (!ent || ent->text.empty() || !HasCjkCharacter(ent->text)) {
        sbp.entries.clear();
        break;
      }
      std::string sw_k =
          traditional_mode ? lm3_model_.ConvertT2S(ent->text) : ent->text;
      sbp.entries.push_back(ent);
      sbp.simp_words.push_back(sw_k);
      sbp.end_positions.push_back(seed.end_positions[k]);
      raw_w_sum += ent->weight;
      sbp.lex_weight_sum += ent->weight;
      if (!traditional_mode) {
        const size_t tc = lm3_model_.CountTraditionalChars(ent->text);
        if (tc > 0) sbp.trad_pen_sum += -3.5 * static_cast<double>(tc);
      }
      if (has_u) {
        sbp.user_gain_sum += static_cast<double>(
            user_store_.ComputeUserBigramGain(CleanContextTail(rolling_u, 32u),
                                              ent->text));
        rolling_u += ent->text;
      }
      sbp.surface_hash = hash_text(sbp.surface_hash, ent->text);
    }
    if (sbp.entries.empty()) continue;
    // Also populate centered lookahead_sum for seed hypotheses on the exact
    // same prior-centered scale as Stage-1 beam paths!
    if (!span_vecs.empty()) {
      size_t cur_s = 0;
      for (size_t k = 0; k < sbp.entries.size(); ++k) {
        const size_t nxt_s = sbp.end_positions[k];
        const std::string& sw_k = sbp.simp_words[k];
        uint32_t vid_k = 0;
        const bool inv_k = lm3_model_.LookupTokenId(sw_k, &vid_k);
        uint32_t sub_k[8];
        const size_t nsub_k =
            (!inv_k) ? lm3_model_.TokenizeViterbi(sw_k, sub_k, 8) : 0u;
        sbp.lookahead_sum += static_cast<double>(score_centered_lookahead(
            cur_s, nxt_s, sw_k, inv_k, vid_k, sub_k, nsub_k));
        cur_s = nxt_s;
      }
    }
    sbp.lex_weight_sum = raw_w_sum - sbp.spell_cred_sum;
    if (seen_hashes.insert(sbp.surface_hash).second) {
      finals.push_back(std::move(sbp));
      if (finals.size() >= 6) break;
    }
  }

  if (auto fit = states.find(static_cast<int>(total_length));
      fit != states.end()) {
    for (auto& bp : fit->second) {
      if (finals.size() >= 18) break;
      if (seen_hashes.insert(bp.surface_hash).second) {
        finals.push_back(std::move(bp));
      }
    }
  }

  if (finals.empty())
    return results;

  size_t approx_chars = 0;
  for (const auto& e : finals[0].entries) {
    approx_chars += CountUtf8Codepoints(e->text);
  }
  const bool want_end = (approx_chars >= 6u);

  // Tokenize a candidate sentence in canonical whole-sentence Viterbi space while
  // preventing illegal cross-syllable polyphone merges of two 1-char entries (e.g.
  // "还"(huan) + "是"(shi) on input "huanshi" must NOT merge into "还是"(haishi)!).
  auto tokenize_beam_path = [&](const BeamPath& bp, uint32_t* out_ids,
                                size_t cap) -> size_t {
    size_t n_out = 0;
    std::string chunk;
    for (size_t wi = 0; wi < bp.simp_words.size(); ++wi) {
      const auto& sw = bp.simp_words[wi];
      if (sw.empty()) continue;
      bool block_merge = false;
      if (wi > 0 && !bp.simp_words[wi - 1].empty() &&
          CountUtf8Codepoints(bp.simp_words[wi - 1]) == 1u &&
          CountUtf8Codepoints(sw) == 1u &&
          wi < bp.end_positions.size()) {
        std::string pair2 = bp.simp_words[wi - 1] + sw;
        uint32_t vid12 = 0;
        if (lm3_model_.LookupTokenId(pair2, &vid12) && vid12 >= 4u) {
          const int s_pair =
              (wi >= 2) ? static_cast<int>(bp.end_positions[wi - 2]) : 0;
          const int e_pair = static_cast<int>(bp.end_positions[wi]);
          const float pair_uni = lm3_model_.UnigramById(vid12);
          uint32_t prev_c_vid = 0;
          if (pair_uni < -12.8f &&
              lm3_model_.LookupTokenId(bp.simp_words[wi - 1], &prev_c_vid) &&
              prev_c_vid >= 4u &&
              lm3_model_.UnigramById(prev_c_vid) > -7.6f) {
            block_merge = true;
          }
          if (!block_merge && pair_uni > -9.8f) {
            bool pair_in_graph = false;
            auto sit = graph.find(s_pair);
            if (sit != graph.end()) {
              auto eit = sit->second.find(e_pair);
              if (eit != sit->second.end()) {
                for (const auto& ed : eit->second) {
                  if (!ed.entry || ed.entry->text.empty()) continue;
                  std::string esw = traditional_mode
                                        ? lm3_model_.ConvertT2S(ed.entry->text)
                                        : ed.entry->text;
                  if (esw == pair2) {
                    pair_in_graph = true;
                    break;
                  }
                }
              }
            }
            if (!pair_in_graph) {
              block_merge = true;
            }
          }
        }
      }
      if (block_merge && !chunk.empty()) {
        if (n_out < cap) {
          n_out += lm3_model_.TokenizeViterbi(chunk, out_ids + n_out,
                                              cap - n_out);
        }
        chunk.clear();
      }
      // Split ultra-rare 2-char adverb+verb sparse BPE tokens (uni < -13.0, e.g. "还喊" -13.75)
      // whose leading char is a high-frequency adverb/particle (uni > -7.6, e.g. "还" -7.37)
      // into [c0] | [c1] so 4-gram context conditioning ("[星期, 了] -> 还 -> 喊") fires cleanly!
      bool split_internal_2char = false;
      if (sw.size() == 6u && CountUtf8Codepoints(sw) == 2u) {
        uint32_t vid_sw = 0, v_c0 = 0, v_c1 = 0;
        if (lm3_model_.LookupTokenId(sw, &vid_sw) && vid_sw >= 4u &&
            lm3_model_.UnigramById(vid_sw) < -13.0f &&
            lm3_model_.LookupTokenId(std::string_view(sw).substr(0, 3), &v_c0) &&
            v_c0 >= 4u && lm3_model_.UnigramById(v_c0) > -7.6f &&
            lm3_model_.LookupTokenId(std::string_view(sw).substr(3, 3), &v_c1) &&
            v_c1 >= 4u) {
          chunk.append(sw, 0, 3);
          if (n_out < cap) {
            n_out += lm3_model_.TokenizeViterbi(chunk, out_ids + n_out,
                                                cap - n_out);
          }
          chunk.assign(sw, 3, 3);
          split_internal_2char = true;
        }
      }
      if (!split_internal_2char) {
        chunk += sw;
      }
    }
    if (!chunk.empty() && n_out < cap) {
      n_out += lm3_model_.TokenizeViterbi(chunk, out_ids + n_out, cap - n_out);
    }
    return n_out;
  };

  auto compute_oov_cohesion = [&](const BeamPath& bp) -> float {
    // Atomic 2-char OOV dictionary words (e.g. "盈袖") split into 2 char tokens
    // in Viterbi space; >=3-char Rime phrases and compositional high-frequency
    // demonstrative/function phrases (e.g. "这孩") must NOT get artificial credit.
    float bonus = 0.0f;
    for (size_t wi = 0; wi < bp.simp_words.size(); ++wi) {
      const auto& sw = bp.simp_words[wi];
      if (sw.empty()) continue;
      const double ew =
          (wi < bp.entries.size() && bp.entries[wi]) ? bp.entries[wi]->weight : 0.0;
      bonus += lm3_model_.ComputeTwoCharOovCohesion(sw, dict_weighted, ew);
    }
    return bonus;
  };

  struct PreparedHyp {
    size_t hyp_idx = 0;
    uint32_t tok_seq[48]{};
    size_t n_toks = 0;
    float oov_cohesion_bonus = 0.0f;
    double lm_unigram_sum = 0.0;
    double lm_sum = -1e9;
    double end_bonus = 0.0;
    bool scored = false;
  };

  auto score_prepared_batch = [&](std::vector<PreparedHyp>& batch_preps,
                                  bool use_tier2) -> bool {
    size_t cursor = 0;
    while (cursor < batch_preps.size()) {
      Lm3TreeNode tree[kLm3MaxTreeNodes];
      size_t n_tree = 0;
      std::unordered_map<uint64_t, uint16_t> trie_map;
      trie_map.reserve(64);
      struct BatchItem {
        size_t prep_idx;
        std::vector<uint16_t> node_indices;
      };
      std::vector<BatchItem> batch_items;

      for (; cursor < batch_preps.size(); ++cursor) {
        const auto& ph = batch_preps[cursor];
        int16_t sim_parent = -1;
        size_t new_needed = 0;
        for (size_t t = 0; t < ph.n_toks; ++t) {
          const uint64_t ek =
              (static_cast<uint64_t>(static_cast<uint16_t>(sim_parent + 1)) << 32) |
              ph.tok_seq[t];
          auto it = trie_map.find(ek);
          if (it != trie_map.end()) {
            sim_parent = static_cast<int16_t>(it->second);
          } else {
            ++new_needed;
            sim_parent = -2 - static_cast<int16_t>(t);
          }
        }
        if (n_tree + new_needed > kLm3MaxTreeNodes && !batch_items.empty()) {
          break;
        }
        BatchItem bi{cursor, {}};
        bi.node_indices.reserve(ph.n_toks);
        int16_t parent = -1;
        for (size_t t = 0; t < ph.n_toks; ++t) {
          const uint32_t tid = ph.tok_seq[t];
          const uint64_t edge_key =
              (static_cast<uint64_t>(static_cast<uint16_t>(parent + 1)) << 32) |
              tid;
          auto it = trie_map.find(edge_key);
          uint16_t cur_node = 0;
          if (it != trie_map.end()) {
            cur_node = it->second;
          } else {
            if (n_tree >= kLm3MaxTreeNodes) break;
            cur_node = static_cast<uint16_t>(n_tree++);
            tree[cur_node].token_id = tid;
            tree[cur_node].parent_idx = parent;
            tree[cur_node].depth = static_cast<uint16_t>(t);
            tree[cur_node].want_boundary = 0u;
            trie_map[edge_key] = cur_node;
          }
          if (want_end && (t + 1 == ph.n_toks)) {
            tree[cur_node].want_boundary = 1u;
          }
          bi.node_indices.push_back(cur_node);
          parent = static_cast<int16_t>(cur_node);
        }
        if (!bi.node_indices.empty()) {
          batch_items.push_back(std::move(bi));
        }
      }

      if (n_tree == 0 || batch_items.empty()) break;
      Lm3TreeScoreOut tree_scores[kLm3MaxTreeNodes];
      if (!lm3_model_.ScoreTokenTree(p_simp, tree, n_tree, use_tier2,
                                     tree_scores)) {
        return false;
      }
      for (const auto& bi : batch_items) {
        auto& ph = batch_preps[bi.prep_idx];
        double s_acc = static_cast<double>(ph.oov_cohesion_bonus);
        for (uint16_t ni : bi.node_indices) {
          s_acc += static_cast<double>(tree_scores[ni].node_logp);
        }
        ph.lm_sum = s_acc;
        if (want_end) {
          ph.end_bonus = 0.78 * std::min(
                                    -0.05,
                                    static_cast<double>(
                                        tree_scores[bi.node_indices.back()]
                                            .boundary_logp));
        }
        ph.scored = true;
      }
    }
    return true;
  };

  const size_t cand_cnt = std::min<size_t>(finals.size(), 16u);
  std::vector<PreparedHyp> preps;
  preps.reserve(28);
  for (size_t h = 0; h < cand_cnt; ++h) {
    PreparedHyp ph;
    ph.hyp_idx = h;
    ph.oov_cohesion_bonus = compute_oov_cohesion(finals[h]);
    ph.n_toks = tokenize_beam_path(finals[h], ph.tok_seq, 48);
    if (ph.n_toks > 0) {
      double uni_s = 0.0;
      for (size_t t = 0; t < ph.n_toks; ++t) {
        // Only de-bias >=2-char content words (e.g. "影像" vs "影响") so rare
        // 1-char homophones ("式"/"史"/"胩") never receive anti-unigram boosts!
        if (lm3_model_.GetTokenString(ph.tok_seq[t]).size() >= 6u) {
          uni_s += std::max(
              -11.6,
              static_cast<double>(lm3_model_.UnigramById(ph.tok_seq[t])));
        }
      }
      ph.lm_unigram_sum = uni_s;
      preps.push_back(ph);
    }
  }
  if (preps.empty() ||
      !score_prepared_batch(preps, lm3_model_.prefer_tier2_compose()))
    return results;

  const double alpha_raw = dict_weighted ? 0.21 : 0.04;
  auto compute_final_score = [&](const PreparedHyp& ph) -> double {
    const auto& bp = finals[ph.hyp_idx];
    const double split_pen =
        (bp.entries.size() > 2)
            ? (-0.12 * static_cast<double>(bp.entries.size() - 2))
            : 0.0;
    // Gentle multi-char prior de-biasing (0.20, clamped to >= -10.5 per token so
    // ultra-rare spoken OOVs like "缓释"/"之余" never receive runaway rare-word boosts,
    // while specific nouns like "影像" aren't double-penalized vs "影响").
    const double debiased_lex =
        dict_weighted ? (bp.lex_weight_sum - 0.22 * ph.lm_unigram_sum)
                      : bp.lex_weight_sum;
    return ph.lm_sum + ph.end_bonus +
           0.30 * static_cast<double>(rw.lookahead_scale) * bp.lookahead_sum +
           alpha_raw * debiased_lex +
           1.00 * bp.spell_cred_sum +
           split_pen +
           static_cast<double>(beta_u) * bp.user_gain_sum +
           bp.trad_pen_sum;
  };

  struct FinalScoredHyp {
    size_t hyp_idx;
    double score;
  };
  std::vector<FinalScoredHyp> ranked_hyps;
  ranked_hyps.reserve(24);
  for (const auto& ph : preps) {
    if (ph.scored) {
      ranked_hyps.push_back({ph.hyp_idx, compute_final_score(ph)});
    }
  }
  std::stable_sort(ranked_hyps.begin(), ranked_hyps.end(),
                   [](const FinalScoredHyp& a, const FinalScoredHyp& b) {
                     return a.score > b.score;
                   });

  auto compute_seg_hash =
      [&](const std::vector<rime::an<rime::DictEntry>>& ents) -> uint64_t {
    uint64_t sh = 14695981039346656037ULL;
    for (const auto& e : ents) {
      if (!e) continue;
      sh = hash_text(sh, e->text);
      sh = (sh ^ 0x7CU) * 1099511628211ULL;
    }
    return sh;
  };
  std::unordered_set<uint64_t> seen_seg_hashes;
  seen_seg_hashes.reserve(preps.size() + 48u);
  for (const auto& ph : preps) {
    if (ph.scored) {
      seen_seg_hashes.insert(compute_seg_hash(finals[ph.hyp_idx].entries));
    }
  }

  // Post-ScoreTokenTree Top-3 Neural Winner Homophone & Boundary Polish (up to 2 iterations;
  // iter 1 only triggers if iter 0 discovers a new #1 winner improving by > +0.8 nats!):
  if (total_length >= 6u && !ranked_hyps.empty()) {
    for (int polish_iter = 0; polish_iter < 2; ++polish_iter) {
      const double prev_best_score = ranked_hyps[0].score;
      const size_t prev_best_idx = ranked_hyps[0].hyp_idx;
      struct NeighborProposal {
        double gain = -1e9;
        size_t base_idx = 0;
        size_t word_pos = 0;
        size_t span_start = 0;
        size_t span_end = 0;
        Lm3GraphEdge alt_edge;
        std::string alt_simp;
        bool is_split2 = false;
        bool is_merge2 = false;
        size_t split_mid = 0;
        Lm3GraphEdge alt_edge2;
        std::string alt_simp2;
        double delta_lex_w = 0.0;
        double delta_la = 0.0;
        double delta_cred = 0.0;
      };
      std::vector<NeighborProposal> props_a;
      std::vector<NeighborProposal> props_end;
      std::vector<NeighborProposal> props_b;
      std::vector<NeighborProposal> props_c;

      // Collect span-level words endorsed by any of the top-6 neural hypotheses so
      // complementary spans across competing beams (e.g. beam A's "异地" + beam B's "坎")
      // always cross-pollinate with top priority!
      std::unordered_set<uint64_t> consensus_span_words;
      const size_t n_cons = std::min<size_t>(ranked_hyps.size(), 6u);
      consensus_span_words.reserve(n_cons * 10u);
      auto make_span_word_key = [&](size_t s0, size_t s1,
                                    const std::string& txt) {
        uint64_t h = (static_cast<uint64_t>(s0) << 32) ^
                     (static_cast<uint64_t>(s1) << 16) ^ 14695981039346656037ULL;
        return hash_text(h, txt);
      };
      for (size_t ci = 0; ci < n_cons; ++ci) {
        const auto& cbp = finals[ranked_hyps[ci].hyp_idx];
        size_t cs = 0;
        for (size_t ck = 0; ck < cbp.entries.size(); ++ck) {
          const size_t ce = cbp.end_positions[ck];
          if (cbp.entries[ck]) {
            consensus_span_words.insert(
                make_span_word_key(cs, ce, cbp.entries[ck]->text));
          }
          cs = ce;
        }
      }

      const size_t n_roots =
          (polish_iter == 0) ? std::min<size_t>(ranked_hyps.size(), 3u) : 1u;
      for (size_t ri = 0; ri < n_roots; ++ri) {
        const size_t bi = ranked_hyps[ri].hyp_idx;
        const auto& base = finals[bi];
        if (base.entries.size() < 2) continue;
        size_t cur_s = 0;
        for (size_t wk = 0; wk < base.entries.size(); ++wk) {
          const size_t nxt_s = base.end_positions[wk];
          const auto& cur_ent = base.entries[wk];
          const std::string& cur_sw = base.simp_words[wk];
          const size_t cur_cp = CountUtf8Codepoints(cur_sw);
          uint32_t cur_vid = 0;
          const bool cur_inv = lm3_model_.LookupTokenId(cur_sw, &cur_vid);
          uint32_t cur_sub[8];
          const size_t cur_ns =
              cur_inv ? 0u : lm3_model_.TokenizeViterbi(cur_sw, cur_sub, 8);
          bool cur_has_la = false;
          const float cur_la = score_centered_lookahead(
              cur_s, nxt_s, cur_sw, cur_inv, cur_vid, cur_sub, cur_ns,
              &cur_has_la);
          float cur_raw_la = 0.0f;
          const bool cur_has_raw_la = try_score_raw_lookahead(
              cur_s, nxt_s, cur_sw, cur_inv, cur_vid, cur_sub, cur_ns,
              &cur_raw_la);
          double cur_cred = 0.0;
          auto sit = graph.find(static_cast<int>(cur_s));
          if (sit != graph.end()) {
            auto eit = sit->second.find(static_cast<int>(nxt_s));
            if (eit != sit->second.end()) {
              for (const auto& ed : eit->second) {
                if (ed.entry && ed.entry->text == cur_ent->text) {
                  cur_cred = std::min(0.0, ed.spell_cred);
                  break;
                }
              }
            }
          }
          const double cur_lw = cur_ent->weight - cur_cred;
          const float cur_wuni =
              (cur_inv && cur_vid >= 4u)
                  ? lm3_model_.UnigramById(cur_vid)
                  : (dict_weighted ? static_cast<float>(cur_lw + 3.7) : -11.5f);

          (void)wk;
          // (A) 1-to-1 same-span homophone replacement on [cur_s, nxt_s):
          // Evaluate all enrolled edges on the span (do NOT break at 4 static unigrams,
          // because domain homophones like "喊", "既", "寿司", "历法" sit at rank 5..16!)
          if (sit != graph.end()) {
            auto eit = sit->second.find(static_cast<int>(nxt_s));
            if (eit != sit->second.end() && eit->second.size() >= 2) {
              for (const auto& ed : eit->second) {
                if (!ed.entry || ed.entry->text.empty() ||
                    ed.entry->text == cur_ent->text ||
                    !HasCjkCharacter(ed.entry->text)) {
                  continue;
                }
                const double alt_cred = std::min(0.0, ed.spell_cred);
                if (alt_cred < cur_cred - 0.6) continue;
                const double alt_lw = ed.entry->weight - alt_cred;
                std::string alt_sw = traditional_mode
                                         ? lm3_model_.ConvertT2S(ed.entry->text)
                                         : ed.entry->text;
                if (!traditional_mode &&
                    lm3_model_.CountTraditionalChars(ed.entry->text) > 0) {
                  continue;
                }
                const size_t alt_cp = CountUtf8Codepoints(alt_sw);
                if (dict_weighted &&
                    alt_lw < (alt_cp <= 1u ? -14.8 : -15.8)) {
                  continue;
                }
                uint32_t alt_vid = 0;
                const bool alt_inv = lm3_model_.LookupTokenId(alt_sw, &alt_vid);
                uint32_t alt_sub[8];
                size_t alt_ns = 0;
                float alt_uni = -15.0f;
                if (alt_inv && alt_vid >= 4u) {
                  alt_uni = lm3_model_.UnigramById(alt_vid);
                  if (dict_weighted && alt_cp == 1u && alt_uni > -10.5f &&
                      (alt_lw + 3.7 - static_cast<double>(alt_uni)) < -2.2) {
                    continue;
                  }
                } else if (alt_cp == 2u && (!dict_weighted || alt_lw >= -15.8)) {
                  // Do not replace a high-weight in-vocab 0-context sentence starter (e.g. "至于")
                  // with a much lower-weight OOV post-positional phrase (e.g. "之余").
                  if (cur_s == 0u && p_simp.empty() && cur_inv &&
                      dict_weighted && alt_lw < cur_lw - 2.0) {
                    continue;
                  }
                  // Genuine medium-weight 2-char OOV phrase (e.g. "菊香", "盈袖"): use its TRUE
                  // single-word dictionary log-frequency (alt_lw + 3.7), NEVER char average!
                  alt_ns = lm3_model_.TokenizeViterbi(alt_sw, alt_sub, 8);
                  bool has_unk = (alt_ns == 0);
                  for (size_t k = 0; k < alt_ns; ++k) {
                    if (alt_sub[k] < 4u) has_unk = true;
                  }
                  if (has_unk) continue;
                  alt_uni = dict_weighted ? static_cast<float>(alt_lw + 3.7)
                                          : -11.5f;
                } else {
                  continue;
                }
                if (alt_uni < -15.8f) continue;
                bool alt_has_la = false;
                const float alt_la = score_centered_lookahead(
                    cur_s, nxt_s, alt_sw, alt_inv, alt_vid, alt_sub, alt_ns,
                    &alt_has_la);
                float colloc_a = 0.0f;
                // Check compound Viterbi token formation with left neighbor (e.g. "还"+"喊"->"还喊")
                if (wk >= 1 && !base.simp_words[wk - 1].empty()) {
                  std::string left_pair = base.simp_words[wk - 1] + alt_sw;
                  uint32_t lp_vid = 0;
                  if (lm3_model_.LookupTokenId(left_pair, &lp_vid)) {
                    colloc_a += 1.5f;
                  }
                }
                double raw_dla = static_cast<double>(alt_la - cur_la);
                // Never credit an unmeasured OOV word (`!alt_has_la`) with positive
                // lookahead gain just because `cur` had below-mean centered lookahead.
                if (!alt_has_la && cur_has_la && raw_dla > 0.0) {
                  raw_dla = 0.0;
                }
                // At 0-context sentence start (cur_s == 0 && p_simp.empty()), Cloze span encoder
                // has no <BOS> anchor, so suppress positive Cloze lookahead drift (prevents post-positional
                // suffixes like "之余" from getting fake sentence-initial Cloze boost over "至于").
                double eff_dla =
                    (cur_s == 0u && p_simp.empty())
                        ? std::min(0.0, raw_dla)
                        : raw_dla;
                const bool is_clause_end_span = (nxt_s == total_length);
                // ScoreCandidateLookahead is an unnormalized dot product without vocab_bias;
                // at clause end (where there is no right-hand context), ultra-rare tail tokens
                // (alt_uni < -12.8, e.g. "眼识" -15.34, "偃师" -13.90) can drift positive.
                // Restrict la_conf attenuation and tail_rarity_pen strictly to clause-end spans
                // so mid-sentence content words with genuine right-context support (e.g. "震得"
                // before "发颤") retain their bidirectional Cloze lookahead!
                if (is_clause_end_span && eff_dla > 0.0 && alt_uni < -12.8f) {
                  const double la_conf = std::clamp(
                      (static_cast<double>(alt_uni) + 13.8) / 1.0, 0.0, 1.0);
                  eff_dla *= la_conf;
                }
                const bool in_consensus =
                    consensus_span_words.count(
                        make_span_word_key(cur_s, nxt_s, ed.entry->text)) > 0u;
                const double inv_prio = alt_inv ? 1.4 : 0.0;
                const double cons_prio = in_consensus ? 3.2 : 0.0;
                const double uni_slope = is_clause_end_span ? 0.18 : 0.40;
                const double heur_dla =
                    is_clause_end_span ? std::clamp(eff_dla, -0.6, 1.5)
                                       : eff_dla;
                const double la_weight = is_clause_end_span ? 0.80 : 2.20;
                const double lex_slope =
                    dict_weighted ? (0.22 * (alt_lw - cur_lw)) : 0.0;
                const double tail_rarity_pen =
                    is_clause_end_span
                        ? (((alt_uni < -12.8f)
                                ? (0.65 * static_cast<double>(alt_uni + 12.8f))
                                : 0.0) +
                           ((dict_weighted && alt_lw < -12.0)
                                ? (0.35 * (alt_lw + 12.0))
                                : 0.0))
                        : 0.0;
                const double g =
                    inv_prio + cons_prio +
                    uni_slope * static_cast<double>(alt_uni - cur_wuni) +
                    lex_slope + tail_rarity_pen +
                    la_weight * heur_dla +
                    0.9 * static_cast<double>(colloc_a) +
                    (alt_cred - cur_cred) - 0.25 * static_cast<double>(ri);
                NeighborProposal np_a{
                    g, bi, wk, cur_s, nxt_s, ed, std::move(alt_sw),
                    false, false, 0u, {}, {}, alt_lw - cur_lw, eff_dla,
                    alt_cred - cur_cred};
                if (is_clause_end_span) {
                  props_end.push_back(np_a);
                }
                props_a.push_back(std::move(np_a));
              }
            }
          }

          // (C) 2-to-1 adjacent span merge (symmetric inverse of 1-to-2 split:
          // recovers cohesive multi-char words like "异地" from fragmented "一"+"地"):
          if (wk + 1 < base.entries.size() && sit != graph.end()) {
            const size_t nxt2_s = base.end_positions[wk + 1];
            auto meit2 = sit->second.find(static_cast<int>(nxt2_s));
            const auto& cur_ent2 = base.entries[wk + 1];
            if (cur_ent && cur_ent2 && meit2 != sit->second.end() &&
                !meit2->second.empty()) {
              const std::string& cur_sw2 = base.simp_words[wk + 1];
              uint32_t cur_vid2 = 0;
              const bool cur_inv2 = lm3_model_.LookupTokenId(cur_sw2, &cur_vid2);
              uint32_t cur_sub2[8];
              const size_t cur_ns2 =
                  cur_inv2 ? 0u : lm3_model_.TokenizeViterbi(cur_sw2, cur_sub2, 8);
              bool cur_has_la2 = false;
              const float cur_la2 = score_centered_lookahead(
                  nxt_s, nxt2_s, cur_sw2, cur_inv2, cur_vid2, cur_sub2, cur_ns2,
                  &cur_has_la2);
              double cur_cred2 = 0.0;
              auto sit2 = graph.find(static_cast<int>(nxt_s));
              if (sit2 != graph.end()) {
                auto eit2 = sit2->second.find(static_cast<int>(nxt2_s));
                if (eit2 != sit2->second.end()) {
                  for (const auto& ed2 : eit2->second) {
                    if (ed2.entry && cur_ent2 && ed2.entry->text == cur_ent2->text) {
                      cur_cred2 = std::min(0.0, ed2.spell_cred);
                      break;
                    }
                  }
                }
              }
              const double cur_lw2 = (cur_ent2 ? cur_ent2->weight : -12.0) - cur_cred2;
              const float cur_wuni2 =
                  (cur_inv2 && cur_vid2 >= 4u)
                      ? lm3_model_.UnigramById(cur_vid2)
                      : (dict_weighted ? static_cast<float>(cur_lw2 + 3.7) : -11.5f);
              const std::string cur_joined = cur_sw + cur_sw2;
              const size_t lim_m = std::min<size_t>(meit2->second.size(), 16u);
              for (size_t mi = 0; mi < lim_m; ++mi) {
                const auto& edm = meit2->second[mi];
                if (!edm.entry || edm.entry->text.empty() ||
                    !HasCjkCharacter(edm.entry->text)) {
                  continue;
                }
                const double m_cred = std::min(0.0, edm.spell_cred);
                if (m_cred < (cur_cred + cur_cred2) - 0.6) continue;
                if (!traditional_mode &&
                    lm3_model_.CountTraditionalChars(edm.entry->text) > 0) {
                  continue;
                }
                std::string m_sw = traditional_mode
                                       ? lm3_model_.ConvertT2S(edm.entry->text)
                                       : edm.entry->text;
                if (m_sw == cur_joined && edm.entry->text == (cur_ent->text + cur_ent2->text)) {
                  continue;
                }
                const size_t m_cp = CountUtf8Codepoints(m_sw);
                if (m_cp < 2u) continue;
                const double m_lw = edm.entry->weight - m_cred;
                if (dict_weighted && m_lw < -15.8) continue;
                uint32_t m_vid = 0;
                const bool m_inv = lm3_model_.LookupTokenId(m_sw, &m_vid) && m_vid >= 4u;
                uint32_t m_sub[8];
                size_t m_ns = 0;
                float m_uni = -15.0f;
                if (m_inv) {
                  m_uni = lm3_model_.UnigramById(m_vid);
                } else if (m_cp == 2u) {
                  m_ns = lm3_model_.TokenizeViterbi(m_sw, m_sub, 8);
                  bool has_unk = (m_ns == 0);
                  for (size_t k = 0; k < m_ns; ++k) {
                    if (m_sub[k] < 4u) has_unk = true;
                  }
                  if (has_unk) continue;
                  m_uni = dict_weighted ? static_cast<float>(m_lw + 3.7) : -11.5f;
                } else {
                  continue;
                }
                if (m_uni < -15.8f) continue;
                bool m_has_la = false;
                const float m_la = score_centered_lookahead(
                    cur_s, nxt2_s, m_sw, m_inv, m_vid, m_sub, m_ns, &m_has_la);
                double raw_dla_m = static_cast<double>(m_la - (cur_la + cur_la2));
                if (!m_has_la && (cur_has_la || cur_has_la2) && raw_dla_m > 0.0) {
                  raw_dla_m = 0.0;
                }
                double eff_dla_m =
                    (cur_s == 0u && p_simp.empty())
                        ? std::min(0.0, raw_dla_m)
                        : raw_dla_m;
                const bool is_clause_end_merge = (nxt2_s == total_length);
                if (is_clause_end_merge && eff_dla_m > 0.0 && m_uni < -12.8f) {
                  eff_dla_m *= std::clamp(
                      (static_cast<double>(m_uni) + 13.8) / 1.0, 0.0, 1.0);
                }
                const bool in_cons_m =
                    consensus_span_words.count(
                        make_span_word_key(cur_s, nxt2_s, edm.entry->text)) > 0u;
                const double joint_prev_uni = cur_wuni + cur_wuni2 + 4.2;
                const double gm =
                    (m_inv ? 1.6 : 0.4) + (in_cons_m ? 3.2 : 0.0) +
                    0.35 * (static_cast<double>(m_uni) - joint_prev_uni) +
                    2.2 * eff_dla_m +
                    (m_cred - (cur_cred + cur_cred2)) -
                    0.25 * static_cast<double>(ri);
                props_c.push_back(NeighborProposal{
                    gm, bi, wk, cur_s, nxt2_s, edm, std::move(m_sw),
                    false, true, 0u, {}, {}, m_lw - (cur_lw + cur_lw2),
                    eff_dla_m, m_cred - (cur_cred + cur_cred2)});
              }
            }
          }

          // (B) 1-to-2 sub-span compound decomposition on multi-char [cur_s, nxt_s):
          if (cur_cp >= 2u && sit != graph.end()) {
            for (const auto& mid_kv : sit->second) {
              const int mid_i = mid_kv.first;
              if (mid_i <= static_cast<int>(cur_s) ||
                  mid_i >= static_cast<int>(nxt_s)) {
                continue;
              }
              auto mit = graph.find(mid_i);
              if (mit == graph.end()) continue;
              auto meit = mit->second.find(static_cast<int>(nxt_s));
              if (meit == mit->second.end()) continue;
              const size_t lim1 = std::min<size_t>(mid_kv.second.size(), 32u);
              const size_t lim2 = std::min<size_t>(meit->second.size(), 32u);
              for (size_t i1 = 0; i1 < lim1; ++i1) {
                const auto& e1 = mid_kv.second[i1];
                if (!e1.entry || e1.entry->text.empty() ||
                    !HasCjkCharacter(e1.entry->text)) {
                  continue;
                }
                const double c1 = std::min(0.0, e1.spell_cred);
                const double lw1 = e1.entry->weight - c1;
                if (dict_weighted && lw1 < -15.4) continue;
                if (!traditional_mode &&
                    lm3_model_.CountTraditionalChars(e1.entry->text) > 0) {
                  continue;
                }
                std::string sw1 = traditional_mode
                                      ? lm3_model_.ConvertT2S(e1.entry->text)
                                      : e1.entry->text;
                uint32_t v1 = 0;
                const bool inv1 = lm3_model_.LookupTokenId(sw1, &v1) && v1 >= 4u;
                const size_t cp1 = CountUtf8Codepoints(sw1);
                // Bayesian heteronym guard ONLY on high-frequency polyphonic function chars (uni > -7.5):
                // blocks "还"=huan / "和"=huo from masquerading as "还"=hai / "和"=he, while preserving
                // bound literary monophones like "盈" (uni = -10.2)!
                if (dict_weighted && cp1 == 1u && inv1) {
                  const float u1 = lm3_model_.UnigramById(v1);
                  if (u1 > -10.5f &&
                      (lw1 + 3.7 - static_cast<double>(u1)) < -2.2) {
                    continue;
                  }
                }

                for (size_t i2 = 0; i2 < lim2; ++i2) {
                  const auto& e2 = meit->second[i2];
                  if (!e2.entry || e2.entry->text.empty() ||
                      !HasCjkCharacter(e2.entry->text)) {
                    continue;
                  }
                  const double c2 = std::min(0.0, e2.spell_cred);
                  if (c1 + c2 < cur_cred - 0.6) continue;
                  const double lw2 = e2.entry->weight - c2;
                  if (dict_weighted && lw2 < -15.4) continue;
                  if (!traditional_mode &&
                      lm3_model_.CountTraditionalChars(e2.entry->text) > 0) {
                    continue;
                  }
                  std::string sw2 = traditional_mode
                                        ? lm3_model_.ConvertT2S(e2.entry->text)
                                        : e2.entry->text;
                  uint32_t v2 = 0;
                  const bool inv2 =
                      lm3_model_.LookupTokenId(sw2, &v2) && v2 >= 4u;
                  const size_t cp2 = CountUtf8Codepoints(sw2);
                  if (dict_weighted && cp2 == 1u && inv2) {
                    const float u2 = lm3_model_.UnigramById(v2);
                    if (u2 > -10.5f &&
                        (lw2 + 3.7 - static_cast<double>(u2)) < -2.2) {
                      continue;
                    }
                  }
                  std::string joined = sw1 + sw2;
                  if (joined == cur_sw) continue;

                  bool ok_part1 = inv1;
                  float u1_est = inv1 ? lm3_model_.UnigramById(v1) : -12.0f;
                  if (!ok_part1 && cp1 == 2u && (!dict_weighted || lw1 >= -14.8)) {
                    uint32_t s1[8];
                    const size_t ns1 = lm3_model_.TokenizeViterbi(sw1, s1, 8);
                    bool unk1 = (ns1 == 0);
                    for (size_t k = 0; k < ns1; ++k) {
                      if (s1[k] < 4u) unk1 = true;
                    }
                    if (!unk1) {
                      ok_part1 = true;
                      u1_est = dict_weighted ? static_cast<float>(lw1 + 3.7) : -11.2f;
                    }
                  }
                  uint32_t s1_tmp[8];
                  const size_t ns1_tmp =
                      inv1 ? 0u : lm3_model_.TokenizeViterbi(sw1, s1_tmp, 8);
                  const float la1 = score_centered_lookahead(
                      cur_s, static_cast<size_t>(mid_i), sw1, inv1, v1, s1_tmp,
                      ns1_tmp);
                  const float la2 = score_centered_lookahead(
                      static_cast<size_t>(mid_i), nxt_s, sw2, true, v2, nullptr,
                      0u);
                  const float alt_la = 0.5f * (la1 + la2);
                  const bool is_3char_split =
                      (cur_cp >= 3u && ok_part1 && inv2 &&
                       (cp1 >= 2u || cp2 >= 2u));
                  const bool is_colloc_2char =
                      (cur_cp == 2u && inv1 && inv2 &&
                       lm3_model_.UnigramById(v1) < -10.0f &&
                       lm3_model_.UnigramById(v2) < -10.0f &&
                       (!cur_has_raw_la || cur_la < -0.05f ||
                        cur_raw_la < -0.05f));
                  if (!is_3char_split && !is_colloc_2char) {
                    continue;
                  }

                  float joint_uni = u1_est + lm3_model_.UnigramById(v2) + 4.2f;
                  if (joint_uni < -18.5f) continue;

                  double eff_lw12 = lw1 + lw2;
                  if (dict_weighted) {
                    if (is_3char_split) {
                      eff_lw12 = std::min(cur_lw - 0.1, lw1 + lw2 + 5.5);
                    } else if (is_colloc_2char) {
                      const double oov_coh = static_cast<double>(
                          lm3_model_.ComputeTwoCharOovCohesion(
                              cur_sw, dict_weighted, cur_lw));
                      const double oov_comp = oov_coh / alpha_raw;
                      const double split_comp = 0.12 / alpha_raw;
                      eff_lw12 = cur_lw + oov_comp + split_comp - 0.12;
                    }
                  }

                  const double eff_dla_b =
                      (cur_s == 0u && p_simp.empty())
                          ? std::min(0.0, static_cast<double>(alt_la - cur_la))
                          : static_cast<double>(alt_la - cur_la);
                  const double g =
                      0.45 * static_cast<double>(joint_uni - cur_wuni) +
                      2.2 * eff_dla_b +
                      ((c1 + c2) - cur_cred) - 0.25 * static_cast<double>(ri);
                  props_b.push_back(NeighborProposal{
                      g, bi, wk, cur_s, nxt_s, e1, sw1, true, false,
                      static_cast<size_t>(mid_i), e2, std::move(sw2),
                      eff_lw12 - cur_lw, eff_dla_b, (c1 + c2) - cur_cred});
                }
              }
            }
          }
          cur_s = nxt_s;
        }
      }
      if (props_a.empty() && props_end.empty() && props_b.empty() &&
          props_c.empty()) {
        break;
      }
      auto cmp_prop = [](const NeighborProposal& a, const NeighborProposal& b) {
        return a.gain > b.gain;
      };
      std::sort(props_a.begin(), props_a.end(), cmp_prop);
      std::sort(props_end.begin(), props_end.end(), cmp_prop);
      std::sort(props_b.begin(), props_b.end(), cmp_prop);
      std::sort(props_c.begin(), props_c.end(), cmp_prop);

      const size_t cap_end = (polish_iter == 0) ? 8u : 4u;
      const size_t cap_c = (polish_iter == 0) ? 6u : 4u;
      const size_t cap_a = (polish_iter == 0) ? 16u : 6u;
      const size_t cap_b = (polish_iter == 0) ? 6u : 4u;
      std::vector<PreparedHyp> polish_preps;
      polish_preps.reserve(cap_end + cap_c + cap_a + cap_b);

      auto enroll_props = [&](const std::vector<NeighborProposal>& plist,
                              size_t cap_cnt, uint8_t per_span_lim,
                              bool unique_span_word = false) {
        std::unordered_map<uint64_t, uint8_t> root_span_cnt;
        std::unordered_set<uint64_t> enrolled_span_words;
        size_t added = 0;
        for (const auto& pr : plist) {
          if (added >= cap_cnt) break;
          const uint64_t sp_key =
              (static_cast<uint64_t>(pr.base_idx) << 40) |
              (static_cast<uint64_t>(pr.span_start) << 20) | pr.span_end;
          if (root_span_cnt[sp_key] >= per_span_lim) continue;
          if (unique_span_word && pr.alt_edge.entry) {
            const uint64_t sw_key = make_span_word_key(
                pr.span_start, pr.span_end, pr.alt_edge.entry->text);
            if (enrolled_span_words.count(sw_key) > 0u) continue;
          }
          BeamPath nbp = finals[pr.base_idx];
          if (pr.is_merge2) {
            nbp.entries[pr.word_pos] = pr.alt_edge.entry;
            nbp.simp_words[pr.word_pos] = pr.alt_simp;
            nbp.end_positions[pr.word_pos] = pr.span_end;
            nbp.entries.erase(nbp.entries.begin() +
                              static_cast<ptrdiff_t>(pr.word_pos + 1));
            nbp.simp_words.erase(nbp.simp_words.begin() +
                                 static_cast<ptrdiff_t>(pr.word_pos + 1));
            nbp.end_positions.erase(nbp.end_positions.begin() +
                                    static_cast<ptrdiff_t>(pr.word_pos + 1));
          } else if (!pr.is_split2) {
            nbp.entries[pr.word_pos] = pr.alt_edge.entry;
            nbp.simp_words[pr.word_pos] = pr.alt_simp;
          } else {
            nbp.entries[pr.word_pos] = pr.alt_edge.entry;
            nbp.simp_words[pr.word_pos] = pr.alt_simp;
            const size_t orig_end = nbp.end_positions[pr.word_pos];
            nbp.end_positions[pr.word_pos] = pr.split_mid;
            nbp.entries.insert(
                nbp.entries.begin() + static_cast<ptrdiff_t>(pr.word_pos + 1),
                pr.alt_edge2.entry);
            nbp.simp_words.insert(
                nbp.simp_words.begin() +
                    static_cast<ptrdiff_t>(pr.word_pos + 1),
                pr.alt_simp2);
            nbp.end_positions.insert(
                nbp.end_positions.begin() +
                    static_cast<ptrdiff_t>(pr.word_pos + 1),
                orig_end);
          }
          nbp.lex_weight_sum += pr.delta_lex_w;
          nbp.lookahead_sum += pr.delta_la;
          nbp.spell_cred_sum += pr.delta_cred;
          // Hash by entry boundaries (word-segmented surface) against seen_seg_hashes
          // (pre-seeded with Pass-1 scored paths on the exact same 0x7C-delimited scheme)
          // so exact Pass-1 duplicates are never re-enrolled while distinct segmentations
          // (e.g. "鲜明的|团队精神|要被|共识|后" or "还|喊") are still evaluated!
          nbp.surface_hash = compute_seg_hash(nbp.entries);
          if (seen_seg_hashes.insert(nbp.surface_hash).second) {
            if (unique_span_word && pr.alt_edge.entry) {
              enrolled_span_words.insert(make_span_word_key(
                  pr.span_start, pr.span_end, pr.alt_edge.entry->text));
            }
            ++root_span_cnt[sp_key];
            ++added;
            const size_t new_h = finals.size();
            finals.push_back(std::move(nbp));
            PreparedHyp ph;
            ph.hyp_idx = new_h;
            ph.oov_cohesion_bonus = compute_oov_cohesion(finals[new_h]);
            ph.n_toks = tokenize_beam_path(finals[new_h], ph.tok_seq, 48);
            if (ph.n_toks > 0) {
              double uni_s = 0.0;
              for (size_t t = 0; t < ph.n_toks; ++t) {
                if (lm3_model_.GetTokenString(ph.tok_seq[t]).size() >= 6u) {
                  uni_s += std::max(
                      -11.6,
                      static_cast<double>(lm3_model_.UnigramById(ph.tok_seq[t])));
                }
              }
              ph.lm_unigram_sum = uni_s;
              polish_preps.push_back(ph);
            }
          }
        }
      };

      enroll_props(props_end, cap_end, 5u, /*unique_span_word=*/true);
      enroll_props(props_c, cap_c, 2u);
      enroll_props(props_a, cap_a, 2u);
      enroll_props(props_b, cap_b, 2u);
      if (polish_preps.empty() ||
          !score_prepared_batch(polish_preps,
                                lm3_model_.prefer_tier2_compose())) {
        break;
      }
      for (const auto& ph : polish_preps) {
        if (ph.scored) {
          ranked_hyps.push_back({ph.hyp_idx, compute_final_score(ph)});
          preps.push_back(ph);
        }
      }
      std::stable_sort(ranked_hyps.begin(), ranked_hyps.end(),
                       [](const FinalScoredHyp& a, const FinalScoredHyp& b) {
                         return a.score > b.score;
                       });
      if (ranked_hyps[0].hyp_idx == prev_best_idx ||
          ranked_hyps[0].score < prev_best_score + 0.8) {
        break;
      }
    }
  }

  const size_t keep = std::min(max_hypotheses, ranked_hyps.size());
  results.reserve(keep);
  std::unordered_set<std::string> emitted_surfaces;
  emitted_surfaces.reserve(keep * 2u);
  for (size_t k = 0; k < ranked_hyps.size() && results.size() < keep; ++k) {
    auto& bp = finals[ranked_hyps[k].hyp_idx];
    std::string flat_surface;
    for (const auto& ent : bp.entries) {
      if (ent) flat_surface += ent->text;
    }
    if (!emitted_surfaces.insert(std::move(flat_surface)).second) {
      continue;
    }
    Lm3LatticeHypothesis out_h;
    out_h.entries = std::move(bp.entries);
    out_h.end_positions = std::move(bp.end_positions);
    out_h.total_score = ranked_hyps[k].score;
    out_h.is_single_word = (out_h.entries.size() == 1);
    results.push_back(std::move(out_h));
  }
  return results;
}

}  // namespace rime::lm
