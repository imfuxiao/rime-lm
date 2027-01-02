// Copyright RIME Developers. Distributed under the BSD License.

#include "neural_grammar.h"

#include <rime/deployer.h>
#include <rime/registry.h>
#include <rime/service.h>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <utility>
#include "lm_format.h"
#include "lm_text_utils.h"
#include "prediction_service.h"

#if defined(RIME_LM_HAS_OCTAGRAM)
#include "octagram.h"
#endif

namespace rime::lm {

namespace {

constexpr double kNativePenalty = -13.815510557964274;
constexpr double kDefaultOctagramFloor = -12.0;
constexpr size_t kMaxPrefixChainEntries = 1024u;
constexpr size_t kSoftTimeCheckMinPrimarySteps = 32u;
constexpr size_t kSoftTimeCheckMinSpecSteps = 16u;
constexpr int64_t kPrimaryTurnSoftBudgetUs = 18000;
constexpr int64_t kComposeTurnSoftBudgetUs = 15500;
// Cap outer pre-grammar (Table::Query / Syllabifier) time deducted from
// NeuralGrammar's primary budget so slower mobile CPUs always retain at least
// (15.5 - 6.0) = 9.5 ms of dedicated LM compute beyond the 32-step floor.
constexpr int64_t kMaxDeductedPreGrammarUs = 6000;
constexpr int64_t kSpecTurnSoftBudgetUs = 10000;
constexpr int64_t kComposeTotalTurnCapUs = 19500;
constexpr int64_t kMinGuaranteedSpecBudgetUs = 3000;

std::atomic<int> g_disable_wallclock_override{-1};

bool IsWallclockBudgetDisabled() {
  const int ov = g_disable_wallclock_override.load(std::memory_order_relaxed);
  if (ov >= 0) {
    return ov != 0;
  }
  const char* env = std::getenv("RIME_LM_DISABLE_WALLCLOCK_BUDGET");
  return env != nullptr && env[0] != '\0' && env[0] != '0';
}

bool DetectSchemaPrefersSimplified(rime::Config* config,
                                   const std::string& grammar_lang) {
  if (grammar_lang.find("hans") != std::string::npos ||
      grammar_lang.find("simp") != std::string::npos) {
    return true;
  }
  if (!config)
    return false;
  if (auto switches = config->GetList("switches")) {
    for (auto it = switches->begin(); it != switches->end(); ++it) {
      auto mp = rime::As<rime::ConfigMap>(*it);
      if (!mp)
        continue;
      std::string name;
      if (auto nv = mp->GetValue("name")) {
        name = nv->str();
      }
      if (name == "traditionalization" || name == "zh_hant" ||
          name == "traditional") {
        return true;
      }
    }
  }
  return false;
}

bool DetectSchemaContextualSuggestions(rime::Config* config) {
  if (!config)
    return false;
  bool enabled = false;
  if (config->GetBool("translator/contextual_suggestions", &enabled)) {
    return enabled;
  }
  return false;
}

double ReadOctagramFloor(rime::Config* config) {
  double floor = kDefaultOctagramFloor;
  if (config) {
    config->GetDouble("grammar/non_collocation_penalty", &floor);
  }
  return floor;
}

bool HasConfiguredGrammarLanguage(rime::Config* config, std::string* out_lang) {
  if (!config)
    return false;
  std::string lang;
  if (!config->GetString("grammar/language", &lang) || lang.empty())
    return false;
  if (out_lang)
    *out_lang = std::move(lang);
  return true;
}

#if defined(RIME_LM_HAS_OCTAGRAM)
std::string BuildGramCacheKey(const std::string& lang) {
  const auto& d = rime::Service::instance().deployer();
  std::string key;
  key.reserve(lang.size() + 128u);
  key += d.user_data_dir.to_utf8_string();
  key.push_back('|');
  key += d.shared_data_dir.to_utf8_string();
  key.push_back('|');
  key += lang;
  return key;
}
#endif

}  // namespace

NeuralGrammar::NeuralGrammar(EffectiveLmConfig eff_cfg,
                             bool dict_weighted,
                             std::unique_ptr<rime::Grammar> octagram_delegate,
                             PartialYamlLmConfig schema_yaml,
                             bool has_schema_yaml,
                             uint64_t initial_config_epoch,
                             LmGrammarComponent* owner_component,
                             std::string grammar_language,
                             double octagram_floor,
                             bool schema_prefers_simplified,
                             bool schema_contextual_suggestions)
    : cfg_(std::move(eff_cfg)),
      schema_yaml_(std::move(schema_yaml)),
      has_schema_yaml_(has_schema_yaml),
      last_config_epoch_(initial_config_epoch),
      dict_weighted_(dict_weighted),
      schema_prefers_simplified_(schema_prefers_simplified),
      schema_contextual_suggestions_(schema_contextual_suggestions),
      owner_component_(owner_component),
      grammar_language_(std::move(grammar_language)),
      octagram_floor_(octagram_floor),
      delegate_probed_(octagram_delegate != nullptr),
      octagram_delegate_(std::move(octagram_delegate)) {}

void NeuralGrammar::SetDisableWallclockBudgetForTesting(int mode) {
  g_disable_wallclock_override.store(mode, std::memory_order_relaxed);
}

double NeuralGrammar::ScoreNeuralTransitionLocked(
    const rime::string& context,
    const rime::string& word,
    bool is_rear) {
  const uint64_t service_epoch = PredictionService::instance().turn_epoch();
  const uint64_t compose_seq = PredictionService::CurrentThreadComposeSeq();
  const auto query_now = std::chrono::steady_clock::now();
  bool reset_turn = false;
  if (compose_seq != 0ULL) {
    // Active compose-thread token from update_notifier / select_notifier:
    // immune to cross-thread PredictNextWords / LearnPredictedWord epoch bumps.
    if (!has_turn_root_ || compose_seq != last_compose_seq_) {
      reset_turn = true;
      is_secondary_pass_ = false;
    } else if (!in_beam_ && context.empty() && !turn_root_context_.empty()) {
      reset_turn = true;
      is_secondary_pass_ = false;
    } else if (in_beam_ && (context.empty() || context == turn_root_context_)) {
      // Guard against mid-beam Poet Line::context() coinciding with a non-empty
      // preceding_text (e.g. committed "我们" followed by typing "我们..."):
      // if `context` is already an active chained node in prefix_chain_, keep
      // threading the beam rather than wiping prefix_chain_.
      if (context.empty() || prefix_chain_.find(context) == prefix_chain_.end()) {
        reset_turn = true;
        is_secondary_pass_ = true;
      }
    }
  } else {
    // Fallback for standalone Grammar::Query calls or minimal custom schemas
    // without uniquifier / lm_reranker / lm_learner hooks.
    if (!has_turn_root_ || service_epoch != last_turn_epoch_ ||
        last_compose_seq_ != 0ULL) {
      reset_turn = true;
      is_secondary_pass_ = false;
    } else if (!in_beam_ && context.empty() && !turn_root_context_.empty()) {
      reset_turn = true;
      is_secondary_pass_ = false;
    } else if (in_beam_ && (context.empty() || context == turn_root_context_)) {
      if (context.empty() || prefix_chain_.find(context) == prefix_chain_.end()) {
        reset_turn = true;
        const auto gap_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(query_now -
                                                                  turn_start_)
                .count();
        // In filterless schemas where turn_epoch never bumps between keystrokes,
        // promote back to a primary pass after a previous secondary pass or an
        // inter-keystroke gap (>= 25 ms), never getting stuck in secondary mode.
        is_secondary_pass_ = (!is_secondary_pass_ && gap_ms < 25);
      }
    }
  }
  if (reset_turn) {
    if (!prefix_chain_reserved_) {
      prefix_chain_.reserve(512u);
      mru_raw_context_.reserve(96u);
      mru_effective_ctx_.reserve(128u);
      mru_p_last_.reserve(32u);
      mru_a_last_.reserve(32u);
      scratch_next_key_.reserve(64u);
      prefix_chain_reserved_ = true;
    }
    new_contexts_this_turn_ = 0;
    step_events_this_turn_ = 0;
    next_time_check_steps_ = is_secondary_pass_ ? kSoftTimeCheckMinSpecSteps
                                                : kSoftTimeCheckMinPrimarySteps;
    turn_root_context_ = context;
    if (context.empty() && !schema_contextual_suggestions_ &&
        !PredictionService::ThreadComposePrefix().empty()) {
      turn_root_cleaned_ = PredictionService::ThreadComposePrefix();
    } else {
      turn_root_cleaned_ = CleanContextTail(context, 32u);
    }
    last_turn_epoch_ = service_epoch;
    last_compose_seq_ = compose_seq;
    has_turn_root_ = true;
    in_beam_ = false;
    wallclock_budget_disabled_ = IsWallclockBudgetDisabled();
    time_budget_exceeded_ = false;
    const auto now = query_now;
    turn_start_ = now;
    turn_soft_budget_us_ =
        is_secondary_pass_ ? kSpecTurnSoftBudgetUs : kPrimaryTurnSoftBudgetUs;
    std::chrono::steady_clock::time_point compose_t0{};
    if (!wallclock_budget_disabled_ &&
        PredictionService::TryGetThreadComposeStart(service_epoch,
                                                    &compose_t0)) {
      const auto age_us =
          std::chrono::duration_cast<std::chrono::microseconds>(now -
                                                                compose_t0)
              .count();
      if (age_us >= 0 && age_us < 250000) {
        if (!is_secondary_pass_) {
          const int64_t deducted_pre_us =
              std::min<int64_t>(age_us, kMaxDeductedPreGrammarUs);
          turn_soft_budget_us_ = kComposeTurnSoftBudgetUs - deducted_pre_us;
        } else {
          const int64_t rem_us = kComposeTotalTurnCapUs - age_us;
          turn_soft_budget_us_ = std::clamp<int64_t>(
              rem_us, kMinGuaranteedSpecBudgetUs, kSpecTurnSoftBudgetUs);
        }
      }
    }
    prefix_chain_.clear();
    mru_ctx_valid_ = false;
    if (!is_secondary_pass_) {
      PredictionService::instance().BeginGrammarTurn();
    }
  } else if (context != turn_root_context_) {
    in_beam_ = true;
  }

  // Prefix-Chain State Threading with 1-entry MRU context cache across
  // consecutive Poet homophone queries sharing the exact same `context`.
  if (!mru_ctx_valid_ || context != mru_raw_context_) {
    mru_raw_context_.assign(context);
    mru_parent_cum_ = 0.0;
    mru_p_last_.clear();
    mru_a_last_.clear();
    mru_is_chained_ = false;
    mru_from_root_ = false;
    if (!in_beam_ && context == turn_root_context_) {
      mru_effective_ctx_.assign(turn_root_cleaned_);
      mru_is_chained_ = true;
      mru_from_root_ = true;
    } else {
      auto it = prefix_chain_.find(context);
      if (it != prefix_chain_.end()) {
        mru_effective_ctx_.assign(it->second.full_prefix);
        mru_parent_cum_ = it->second.best_cum_score;
        mru_p_last_.assign(it->second.primary_last_word);
        mru_a_last_.assign(it->second.alt_last_word);
        mru_is_chained_ = true;
      } else {
        mru_effective_ctx_.assign(context);
      }
    }
    mru_ctx_valid_ = true;
  }

  const std::string_view effective_ctx = mru_effective_ctx_;
  const double parent_cum = mru_parent_cum_;
  const bool is_chained = mru_is_chained_;
  const bool from_root = mru_from_root_;

  // Keep both primary and speculative passes bounded within their slot and soft
  // wall-clock budgets (gracefully falling back to unigram on overrun rather
  // than scoring with a mismatched ancestor hidden state).
  const size_t ctx_cap = is_secondary_pass_ ? kMaxSpeculativeNewContextsPerTurn
                                            : kMaxNewContextsPerTurn;
  const bool allow_new_ctx =
      (new_contexts_this_turn_ < ctx_cap) && !time_budget_exceeded_;
  bool created_new = false;
  size_t ctx_inference_steps = 0u;
  const double score = PredictionService::instance().ScoreGrammarTransition(
      cfg_, dict_weighted_, effective_ctx, word, allow_new_ctx, &created_new,
      is_secondary_pass_, /*context_already_clean=*/is_chained,
      schema_prefers_simplified_, &ctx_inference_steps);
  if (created_new) {
    ++new_contexts_this_turn_;
  }
  const size_t total_steps_used = ctx_inference_steps;
  if (!wallclock_budget_disabled_ && total_steps_used > 0u) {
    step_events_this_turn_ += total_steps_used;
    if (!time_budget_exceeded_ &&
        step_events_this_turn_ >= next_time_check_steps_) {
      next_time_check_steps_ = step_events_this_turn_ + 8u;
      const auto elapsed_us =
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - turn_start_)
              .count();
      if (elapsed_us >= turn_soft_budget_us_) {
        time_budget_exceeded_ = true;
        ++budget_overrun_turns_;
        PredictionService::instance().RecordGrammarBudgetOverrun(
            is_secondary_pass_);
      }
    }
  }

  if (is_chained && !is_rear && !word.empty() &&
      !PredictionService::IsThreadInLm3PreSeedPass()) {
    const double next_cum = parent_cum + score;
    char combined_buf[384];
    char cleaned_buf[256];
    std::string_view next_full_prefix;
    bool cleaned_ready = false;

    auto ensure_cleaned_prefix = [&]() -> std::string_view {
      if (cleaned_ready)
        return next_full_prefix;
      cleaned_ready = true;
      const size_t total_len = effective_ctx.size() + word.size();
      if (total_len <= sizeof(combined_buf)) {
        if (!effective_ctx.empty()) {
          std::memcpy(combined_buf, effective_ctx.data(), effective_ctx.size());
        }
        std::memcpy(combined_buf + effective_ctx.size(), word.data(),
                    word.size());
        next_full_prefix = CleanContextTailToBuffer(
            std::string_view(combined_buf, total_len), cleaned_buf,
            sizeof(cleaned_buf), 32u);
      } else {
        std::string combined;
        combined.reserve(total_len);
        combined.append(effective_ctx.data(), effective_ctx.size());
        combined.append(word);
        next_full_prefix = CleanContextTailToBuffer(
            combined, cleaned_buf, sizeof(cleaned_buf), 32u);
      }
      return next_full_prefix;
    };

    auto upsert_chain = [&](const std::string& next_key) {
      if (next_key.empty()) {
        return;
      }
      auto it = prefix_chain_.find(next_key);
      if (it != prefix_chain_.end()) {
        if (next_cum > it->second.best_cum_score) {
          const std::string_view cleaned = ensure_cleaned_prefix();
          it->second.full_prefix.assign(cleaned.data(), cleaned.size());
          it->second.best_cum_score = next_cum;
          if (it->second.primary_last_word != word) {
            it->second.alt_last_word = std::move(it->second.primary_last_word);
            it->second.primary_last_word = word;
          }
          if (mru_ctx_valid_ && next_key == mru_raw_context_) {
            mru_ctx_valid_ = false;
          }
        } else if (it->second.primary_last_word != word &&
                   it->second.alt_last_word.empty()) {
          it->second.alt_last_word = word;
          if (mru_ctx_valid_ && next_key == mru_raw_context_) {
            mru_ctx_valid_ = false;
          }
        }
      } else if (prefix_chain_.size() < kMaxPrefixChainEntries) {
        const std::string_view cleaned = ensure_cleaned_prefix();
        prefix_chain_.emplace(
            next_key,
            PrefixChainEntry{std::string(cleaned), next_cum, word, {}});
        if (mru_ctx_valid_ && next_key == mru_raw_context_) {
          mru_ctx_valid_ = false;
        }
      }
    };

    if (from_root) {
      upsert_chain(word);
    } else {
      if (!mru_p_last_.empty()) {
        scratch_next_key_.assign(mru_p_last_);
        scratch_next_key_.append(word);
        upsert_chain(scratch_next_key_);
      }
      if (!mru_a_last_.empty()) {
        scratch_next_key_.assign(mru_a_last_);
        scratch_next_key_.append(word);
        upsert_chain(scratch_next_key_);
      }
    }
  }

  return score;
}

double NeuralGrammar::Query(const rime::string& context,
                            const rime::string& word,
                            bool is_rear) {
  std::lock_guard<std::mutex> lock(turn_mutex_);
  const uint64_t cfg_epoch = PredictionService::instance().host_config_epoch();
  if (cfg_epoch != last_config_epoch_) {
    cfg_ = LmConfigManager::instance().ResolveWithCachedYaml(schema_yaml_,
                                                             has_schema_yaml_);
    last_config_epoch_ = cfg_epoch;
  }

  const bool lm_active =
      cfg_.enabled && cfg_.enable_grammar && cfg_.grammar_scale > 0.0f;

  // Pure Either-Or Dynamic Proxy:
  // - LM ON: RIMELM02 takes 100% independent control of full-sentence decoding
  //   (with Prefix-Chain State Threading + Same-Space Residual Phrase Memory),
  //   completely avoiding incompatible .gram score-space mixing.
  // - LM OFF: 100% zero-overhead pass-through to Octagram if the schema has a
  //   live .gram file (lazily instantiated on demand), or native penalty.
  if (lm_active) {
    if (!HasCjkCharacter(word)) {
      return kNativePenalty;
    }
    return ScoreNeuralTransitionLocked(context, word, is_rear);
  }

  if (!octagram_delegate_ && !delegate_probed_ && owner_component_ &&
      !grammar_language_.empty()) {
    delegate_probed_ = true;
    octagram_delegate_ = owner_component_->CreateLazyDelegateForLanguage(
        grammar_language_, octagram_floor_);
  }
  if (octagram_delegate_) {
    return octagram_delegate_->Query(context, word, is_rear);
  }
  return kNativePenalty;
}

LmGrammarComponent::LmGrammarComponent(
    std::unique_ptr<rime::Grammar::Component> delegate)
    : delegate_(std::move(delegate)) {}

void LmGrammarComponent::SetDelegateForTesting(
    std::unique_ptr<rime::Grammar::Component> delegate) {
  std::lock_guard<std::mutex> lock(delegate_mutex_);
  delegate_ = std::move(delegate);
  missing_gram_keys_.clear();
}

bool LmGrammarComponent::IsDelegateLiveLocked(rime::Config* config,
                                              const std::string& lang,
                                              bool has_lang) const {
  if (!delegate_)
    return false;
#if defined(RIME_LM_HAS_OCTAGRAM)
  if (auto* oct_comp = dynamic_cast<rime::OctagramComponent*>(delegate_.get())) {
    if (!has_lang || lang.empty())
      return false;
    const std::string cache_key = BuildGramCacheKey(lang);
    if (missing_gram_keys_.find(cache_key) != missing_gram_keys_.end()) {
      return false;
    }
    if (oct_comp->GetDb(lang) == nullptr) {
      missing_gram_keys_.insert(cache_key);
      return false;
    }
    return true;
  }
#else
  (void)lang;
#endif
  return (config == nullptr) || has_lang;
}

bool LmGrammarComponent::HasLiveDelegateForConfig(rime::Config* config) const {
  std::string lang;
  const bool has_lang = HasConfiguredGrammarLanguage(config, &lang);
  std::lock_guard<std::mutex> lock(delegate_mutex_);
  return IsDelegateLiveLocked(config, lang, has_lang);
}

std::unique_ptr<rime::Grammar>
LmGrammarComponent::CreateLazyDelegateForLanguage(const std::string& lang,
                                                  double octagram_floor) const {
  if (lang.empty())
    return nullptr;
  rime::Config synth_cfg;
  synth_cfg.SetString("grammar/language", lang);
  synth_cfg.SetDouble("grammar/non_collocation_penalty", octagram_floor);

  std::lock_guard<std::mutex> lock(delegate_mutex_);
  if (!IsDelegateLiveLocked(&synth_cfg, lang, true))
    return nullptr;
  return std::unique_ptr<rime::Grammar>(delegate_->Create(&synth_cfg));
}

rime::Grammar* LmGrammarComponent::Create(rime::Config* config) {
  const bool has_schema_yaml = (config != nullptr);
  const PartialYamlLmConfig schema_yaml =
      LmConfigManager::instance().ExtractSchemaYaml(config);
  const uint64_t cfg_epoch = PredictionService::instance().host_config_epoch();
  const EffectiveLmConfig cfg =
      LmConfigManager::instance().ResolveWithCachedYaml(schema_yaml,
                                                        has_schema_yaml);

  std::string grammar_lang;
  const bool has_lang = HasConfiguredGrammarLanguage(config, &grammar_lang);
  const double octagram_floor = ReadOctagramFloor(config);
  const bool lm_active = cfg.enabled && cfg.enable_grammar;

  // When LM is ON, do not touch or mmap .gram eagerly (zero .gram I/O or
  // virtual memory; if user hot-disables LM later, NeuralGrammar lazily creates
  // the Octagram delegate once on demand).
  std::unique_ptr<rime::Grammar> octagram_delegate;
  if (!lm_active) {
    std::lock_guard<std::mutex> lock(delegate_mutex_);
    if (IsDelegateLiveLocked(config, grammar_lang, has_lang)) {
      octagram_delegate.reset(delegate_->Create(config));
    }
    if (!octagram_delegate) {
      // True Zero-Overhead Default OFF: return nullptr so Poet stays on native
      // single-path DynamicProgramming with 0 files opened and 0 Arena
      // allocated.
      return nullptr;
    }
  }

  const bool dict_weighted =
      PredictionService::instance().ProbeDictionaryWeighted(nullptr, config,
                                                            cfg);
  PredictionService::instance().RememberSchemaConfig(schema_yaml,
                                                     has_schema_yaml);
  PredictionService::instance().PreloadForConfig(
      cfg, /*open_existing_user_db=*/(cfg.user_weight > 0.0f));
  const bool schema_prefers_simplified =
      DetectSchemaPrefersSimplified(config, grammar_lang);
  const bool schema_contextual_suggestions =
      DetectSchemaContextualSuggestions(config);
  return new NeuralGrammar(cfg, dict_weighted, std::move(octagram_delegate),
                           schema_yaml, has_schema_yaml, cfg_epoch, this,
                           std::move(grammar_lang), octagram_floor,
                           schema_prefers_simplified,
                           schema_contextual_suggestions);
}

bool HasLiveOctagramForConfig(rime::Config* config) {
  auto* comp = dynamic_cast<LmGrammarComponent*>(
      rime::Registry::instance().Find("grammar"));
  if (!comp)
    return false;
  return comp->HasLiveDelegateForConfig(config);
}

}  // namespace rime::lm
