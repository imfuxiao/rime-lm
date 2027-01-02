// Copyright RIME Developers. Distributed under the BSD License.

#include "sentence_reranker.h"

#include <rime/candidate.h>
#include <rime/commit_history.h>
#include <rime/composition.h>
#include <rime/context.h>
#include <rime/engine.h>
#include <rime/gear/translator_commons.h>
#include <rime/schema.h>
#include <rime/translation.h>
#include <algorithm>
#include <deque>
#include <string>
#include <string_view>
#include <vector>
#include "commit_observer.h"
#include "lm_format.h"
#include "lm_text_utils.h"
#include "neural_grammar.h"
#include "prediction_service.h"

namespace rime::lm {

namespace {

bool IsRerankablePhraseTier(const std::string& type) {
  return type == "phrase" || type == "user_phrase" || type == "table";
}

bool SchemaHasExplicitLmReranker(rime::Config* config) {
  if (!config)
    return false;
  auto filters = config->GetList("engine/filters");
  if (!filters)
    return false;
  for (auto it = filters->begin(); it != filters->end(); ++it) {
    auto val = rime::As<rime::ConfigValue>(*it);
    if (!val)
      continue;
    const std::string& spec = val->str();
    if (spec == "lm_reranker" || spec.rfind("lm_reranker@", 0) == 0 ||
        spec == "filter@lm_reranker" ||
        spec.rfind("filter@lm_reranker@", 0) == 0) {
      return true;
    }
  }
  return false;
}

bool SchemaHasLm3Translator(rime::Config* config) {
  if (!config)
    return false;
  auto translators = config->GetList("engine/translators");
  if (!translators)
    return false;
  for (auto it = translators->begin(); it != translators->end(); ++it) {
    auto val = rime::As<rime::ConfigValue>(*it);
    if (!val)
      continue;
    std::string_view spec = val->str();
    if (spec.rfind("translator@", 0) == 0) {
      spec.remove_prefix(11);
    }
    const size_t at = spec.find('@');
    const std::string_view comp =
        (at == std::string_view::npos) ? spec : spec.substr(0, at);
    if (comp == "script_translator" || comp == "r10n_translator" ||
        comp == "table_translator") {
      return true;
    }
  }
  return false;
}

bool ShouldSkipSegmentForRerank(rime::Context* ctx, size_t span_start) {
  if (!ctx)
    return false;
  if (ctx->get_option("ascii_mode"))
    return true;
  const auto& comp = ctx->composition();
  for (const rime::Segment& seg : comp) {
    if (seg.start == span_start) {
      return IsSkippableLmSegment(seg);
    }
  }
  return false;
}

bool IsSchemaDefaultSimplified(rime::Config* config) {
  if (!config)
    return false;
  std::string lang;
  if (config->GetString("grammar/language", &lang) &&
      (lang.find("hans") != std::string::npos ||
       lang.find("simp") != std::string::npos)) {
    return true;
  }
  if (auto switches = config->GetList("switches")) {
    for (auto it = switches->begin(); it != switches->end(); ++it) {
      auto mp = rime::As<rime::ConfigMap>(*it);
      if (!mp)
        continue;
      if (auto nv = mp->GetValue("name")) {
        const std::string& name = nv->str();
        if (name == "traditionalization" || name == "zh_hant" ||
            name == "traditional") {
          return true;
        }
      }
    }
  }
  return false;
}

bool IsContextualSuggestionsEnabled(rime::Config* config) {
  if (!config)
    return false;
  bool enabled = false;
  if (config->GetBool("translator/contextual_suggestions", &enabled)) {
    return enabled;
  }
  if (auto translators = config->GetList("engine/translators")) {
    for (auto it = translators->begin(); it != translators->end(); ++it) {
      auto val = rime::As<rime::ConfigValue>(*it);
      if (!val)
        continue;
      const std::string& spec = val->str();
      const size_t at = spec.find('@');
      if (at != std::string::npos && at + 1 < spec.size()) {
        const std::string ns = spec.substr(at + 1);
        if (config->GetBool(ns + "/contextual_suggestions", &enabled) &&
            enabled) {
          return true;
        }
      }
    }
  }
  std::string smart_dict;
  if (config->GetString("smart/dictionary", &smart_dict) &&
      !smart_dict.empty() &&
      config->GetBool("smart/contextual_suggestions", &enabled) && enabled) {
    return true;
  }
  return false;
}

std::string_view StripTrailingBoundaryAndSpace(std::string_view s) {
  size_t pos = 0;
  size_t last_content_end = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(s, &pos, &cp)) {
    if (cp == ' ' || cp == '\t' || cp == 0x3000u || cp == 0x00A0u ||
        IsSentenceBoundaryCodepoint(cp)) {
      continue;
    }
    last_content_end = pos;
  }
  return s.substr(0, last_content_end);
}

class LmRerankerTranslation : public rime::Translation {
 public:
  LmRerankerTranslation(rime::an<rime::Translation> translation,
                        rime::Engine* engine,
                        EffectiveLmConfig cfg)
      : translation_(std::move(translation)),
        engine_(engine),
        cfg_(std::move(cfg)) {
    set_exhausted(!translation_ || translation_->exhausted());
  }

  bool Next() override {
    if (exhausted())
      return false;
    if (!prepared_)
      PrepareHead();
    if (!buffer_.empty()) {
      buffer_.pop_front();
      set_exhausted(buffer_.empty() &&
                    (!translation_ || translation_->exhausted()));
      return !exhausted();
    }
    if (!translation_ || translation_->exhausted()) {
      set_exhausted(true);
      return false;
    }
    const bool ok = translation_->Next();
    set_exhausted(!ok || translation_->exhausted());
    return !exhausted();
  }

  rime::an<rime::Candidate> Peek() override {
    if (exhausted())
      return nullptr;
    if (!prepared_)
      PrepareHead();
    if (!buffer_.empty())
      return buffer_.front();
    if (!translation_ || translation_->exhausted()) {
      set_exhausted(true);
      return nullptr;
    }
    return translation_->Peek();
  }

 private:
  void PrepareHead() {
    prepared_ = true;
    if (!translation_ || translation_->exhausted()) {
      set_exhausted(true);
      return;
    }

    auto first = translation_->Peek();
    if (!first) {
      set_exhausted(true);
      return;
    }
    translation_->Next();

    const size_t span_start = first->start();
    const size_t span_end = first->end();
    rime::Context* ctx = engine_ ? engine_->context() : nullptr;
    if (ShouldSkipSegmentForRerank(ctx, span_start)) {
      buffer_.push_back(std::move(first));
      set_exhausted(buffer_.empty() && translation_->exhausted());
      return;
    }
    const size_t top_k = std::clamp<size_t>(cfg_.rerank_top_k, 2u, 12u);

    std::vector<rime::an<rime::Candidate>> head;
    head.reserve(top_k);
    head.push_back(std::move(first));

    while (!translation_->exhausted() && head.size() < top_k) {
      auto next = translation_->Peek();
      if (!next)
        break;
      if (next->start() != span_start || next->end() != span_end) {
        // Leave next unconsumed at the front of translation_.
        break;
      }
      head.push_back(std::move(next));
      translation_->Next();
    }

    if (head.size() >= 2 && cfg_.rerank_scale > 0.0f) {
      RerankHeadWindow(&head, span_start, span_end);
    }

    for (auto& cand : head) {
      buffer_.push_back(std::move(cand));
    }
    set_exhausted(buffer_.empty() && translation_->exhausted());
  }

  void RerankHeadWindow(std::vector<rime::an<rime::Candidate>>* head,
                        size_t span_start,
                        size_t span_end) {
    rime::Context* ctx = engine_ ? engine_->context() : nullptr;
    rime::Schema* schema = engine_ ? engine_->schema() : nullptr;
    rime::Config* config = schema ? schema->config() : nullptr;

    // Build complete preceding context: commit_history + ALL confirmed segments
    // with seg.end <= span_start (forward traversal fixes multi-segment prefix
    // loss).
    std::string stage1_ctx;
    if (ctx) {
      if (span_start > 0) {
        stage1_ctx = ctx->composition().GetTextBefore(span_start);
      } else if (!ctx->commit_history().empty()) {
        // Stage-1 ContextualTranslation uses commit_history().latest_text() at
        // span_start == 0; match it exactly so stripping never under/over-runs.
        stage1_ctx = ctx->commit_history().latest_text();
      }
    }
    const std::string preceding_cleaned =
        PredictionService::instance().ResolvePrecedingContextForCompose(
            ctx, span_start);
    const std::string sample_surface =
        preceding_cleaned + (!head->empty() ? (*head)[0]->text() : "");
    const bool explicit_trad =
        ctx &&
        (ctx->get_option("traditional") ||
         ctx->get_option("traditionalization") ||
         ctx->get_option("zh_hant") || ctx->get_option("zh_tw") ||
         ctx->get_option("zh_hk"));
    const bool schema_prefers_simplified = IsSchemaDefaultSimplified(config);
    const bool traditional =
        explicit_trad
            ? true
            : (schema_prefers_simplified
                   ? false
                   : PredictionService::instance().DetectTraditional(
                         ctx, sample_surface));
    const bool dict_weighted =
        PredictionService::instance().ProbeDictionaryWeighted(schema, config,
                                                              cfg_);
    const bool contextual_suggestions = IsContextualSuggestionsEnabled(config);

    // Partition into contiguous runs of identical genuine candidate type so
    // user_phrase (negative log formula_p) is NEVER compared against system
    // phrase.
    size_t i = 0;
    while (i < head->size()) {
      auto g_i = rime::Candidate::GetGenuineCandidate((*head)[i]);
      const std::string tier = g_i ? g_i->type() : (*head)[i]->type();
      size_t j = i + 1;
      while (j < head->size()) {
        auto g_j = rime::Candidate::GetGenuineCandidate((*head)[j]);
        const std::string t_j = g_j ? g_j->type() : (*head)[j]->type();
        if (t_j != tier)
          break;
        ++j;
      }

      if (j - i >= 2) {
        if (tier == "sentence") {
          RerankSentenceRun(head, i, j, schema, config, preceding_cleaned,
                            traditional, dict_weighted);
        } else if (IsRerankablePhraseTier(tier)) {
          // Equal-weight shape-code protection: preserve static order for <= 4
          // code table runs when there is no preceding context, even when
          // preceded by a user_table candidate in the same window.
          const bool protect_equal_weight_table =
              (tier == "table" && !dict_weighted && preceding_cleaned.empty() &&
               span_end >= span_start && (span_end - span_start) <= 4u);
          // Weighted dictionary 0-context protection: without preceding
          // context, standalone 1..3-char phrase candidates already carry
          // calibrated dictionary unigram weights (and touch-correction #1
          // priority). For >=4-char homophone phrases (e.g. idioms where dict
          // frequency inverted '确是如此' over '确实如此'), allow a strict
          // high-confidence LM Top-1 rescue (+2.2 nats margin).
          const bool is_zero_ctx_weighted_phrase =
              (preceding_cleaned.empty() && dict_weighted &&
               (tier == "phrase" || tier == "user_phrase"));
          if (is_zero_ctx_weighted_phrase) {
            if (tier == "phrase" &&
                CountUtf8Codepoints((*head)[i]->text()) >= 4u) {
              RerankLongZeroContextPhraseRun(head, i, j, traditional);
            }
          } else if (!protect_equal_weight_table) {
            RerankPhraseRun(head, i, j, schema, config, preceding_cleaned,
                            stage1_ctx, traditional, dict_weighted,
                            contextual_suggestions, schema_prefers_simplified);
          }
        }
      }
      i = j;
    }
  }

  void RerankLongZeroContextPhraseRun(
      std::vector<rime::an<rime::Candidate>>* head,
      size_t begin,
      size_t end,
      bool traditional) {
    const auto& top_outer = (*head)[begin];
    const size_t top_chars = CountUtf8Codepoints(top_outer->text());
    if (top_chars < 4u || !HasCjkCharacter(top_outer->text()))
      return;

    auto score_phrase = [&](const rime::an<rime::Candidate>& cand) -> double {
      auto genuine = rime::Candidate::GetGenuineCandidate(cand);
      const std::string& genuine_text = genuine ? genuine->text() : cand->text();
      std::vector<std::string> user_words{cand->text()};
      return PredictionService::instance().ScoreRerankSentenceFmm(
          cfg_, "", genuine_text, user_words, traditional,
          /*has_explicit_eos=*/false, /*enable_implicit_clause_end=*/false);
    };

    const double top_lm = score_phrase(top_outer);
    constexpr double kLongPhraseTop1Margin = 2.2;
    size_t winner = begin;
    double best_lm = top_lm;
    for (size_t idx = begin + 1; idx < end; ++idx) {
      const auto& cand = (*head)[idx];
      if (CountUtf8Codepoints(cand->text()) != top_chars ||
          !HasCjkCharacter(cand->text())) {
        continue;
      }
      const double lm_sc = score_phrase(cand);
      if (lm_sc > top_lm + kLongPhraseTop1Margin && lm_sc > best_lm) {
        best_lm = lm_sc;
        winner = idx;
      }
    }
    if (winner != begin) {
      auto chosen = std::move((*head)[winner]);
      for (size_t k = winner; k > begin; --k) {
        (*head)[k] = std::move((*head)[k - 1]);
      }
      (*head)[begin] = std::move(chosen);
    }
  }

  void RerankSentenceRun(std::vector<rime::an<rime::Candidate>>* head,
                         size_t begin,
                         size_t end,
                         rime::Schema* schema,
                         rime::Config* config,
                         const std::string& preceding_cleaned,
                         bool traditional,
                         bool dict_weighted) {
    (void)config;
    // Pure Either-Or RIMELM02 Stage-2 Reranker:
    // When Stage-1 NeuralGrammar already scored a 2-word window with empty
    // preceding context, every candidate sentence has the same <=2 component
    // structure with no OOV multi-char words, no ShadowCandidate divergence,
    // no explicit trailing EOS, and no stray traditional char in simplified
    // mode, Stage-2 adds zero new context beyond Poet. Skip reranking to
    // preserve Stage-1 / touch-correction Top-1 margins cleanly.
    if (preceding_cleaned.empty() && cfg_.enable_grammar &&
        LmModuleOwnsGrammar()) {
      bool has_extra_stage2_signal = false;
      size_t first_comp_cnt = 0u;
      std::vector<std::string> comp_words;
      for (size_t idx = begin; idx < end; ++idx) {
        const auto& outer = (*head)[idx];
        auto genuine = rime::Candidate::GetGenuineCandidate(outer);
        auto sent = rime::As<rime::Sentence>(genuine);
        if (!sent)
          continue;
        if (idx == begin) {
          first_comp_cnt = sent->components().size();
        } else if (sent->components().size() != first_comp_cnt) {
          has_extra_stage2_signal = true;
          break;
        }
        if (sent->components().size() > 2u ||
            HasTrailingSentenceBoundary(outer->text()) ||
            StripTrailingBoundaryAndSpace(outer->text()) != sent->text()) {
          has_extra_stage2_signal = true;
          break;
        }
        comp_words.clear();
        comp_words.reserve(sent->components().size());
        for (const auto& comp : sent->components()) {
          comp_words.push_back(comp.text);
        }
        if (PredictionService::instance().HasOovMultiCharWords(cfg_, comp_words,
                                                               traditional)) {
          has_extra_stage2_signal = true;
          break;
        }
        if (!traditional &&
            PredictionService::instance().HasStrayTraditionalChars(
                cfg_, sent->text())) {
          has_extra_stage2_signal = true;
          break;
        }
      }
      if (!has_extra_stage2_signal) {
        return;
      }
    }

    struct ScoredCand {
      rime::an<rime::Candidate> outer;  // Preserves ShadowCandidate verbatim.
      double same_score = 0.0;          // Same-code homophone ranking score.
      double cross_score = 0.0;         // Full base_score + LM for touch edits.
      size_t syllable_diffs_from_top = 0u;
    };
    std::vector<ScoredCand> items;
    items.reserve(end - begin);

    auto top_genuine = rime::Candidate::GetGenuineCandidate((*head)[begin]);
    auto top_sent = rime::As<rime::Sentence>(top_genuine);
    const bool has_top_code = top_sent && !top_sent->code().empty();
    bool top_has_ascii = false;
    for (unsigned char ch : (*head)[begin]->text()) {
      if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) {
        top_has_ascii = true;
        break;
      }
    }
    const bool protect_cross_code_top1 = has_top_code && !top_has_ascii;
    // De-bias Rime's segmentation-dependent dict unigram sum on same-code
    // homophone sentences (which otherwise penalizes valid 2-word splits by
    // -7..-9 points against a single dict compound), while keeping 100% of
    // base_score (which carries touch credibility penalties) when evaluating
    // cross-code touch-corrected challengers!
    const double alpha_same_base = dict_weighted ? 0.25 : 1.0;

    for (size_t idx = begin; idx < end; ++idx) {
      auto outer = (*head)[idx];
      auto genuine = rime::Candidate::GetGenuineCandidate(outer);
      auto sent = rime::As<rime::Sentence>(genuine);
      if (!sent || sent->components().empty()) {
        items.push_back(ScoredCand{std::move(outer), -1e9, -1e9,
                                   idx == begin ? 0u : 1u});
        continue;
      }
      const size_t syllable_diffs =
          (idx == begin || !has_top_code)
              ? 0u
              : PredictionService::instance().CountUntonedSyllableDiffs(
                    schema, cfg_, sent->code(), top_sent->code());

      double base_score = 0.0;
      for (const auto& comp : sent->components()) {
        base_score += comp.weight;
      }

      const std::string& outer_text = outer->text();
      const bool has_explicit_eos = HasTrailingSentenceBoundary(outer_text);
      const std::string_view outer_clause =
          StripTrailingBoundaryAndSpace(outer_text);

      std::vector<std::string> user_words;
      user_words.reserve(sent->components().size());
      bool sliced_shadow = false;
      if (outer_clause != sent->text() &&
          CountUtf8Codepoints(outer_clause) ==
              CountUtf8Codepoints(sent->text())) {
        // Slice Traditional ShadowCandidate surface by Sentence::components()
        // codepoint lengths so UserNgramStore matches Traditional words.
        size_t cp_offset = 0;
        const size_t total_cps = CountUtf8Codepoints(outer_clause);
        bool aligned_ok = true;
        for (const auto& comp : sent->components()) {
          const size_t comp_cps = CountUtf8Codepoints(comp.text);
          if (cp_offset + comp_cps > total_cps) {
            aligned_ok = false;
            break;
          }
          user_words.push_back(
              SliceUtf8ByCodepoints(outer_clause, cp_offset, comp_cps));
          cp_offset += comp_cps;
        }
        sliced_shadow = aligned_ok && !user_words.empty();
      }
      std::vector<std::string> genuine_words;
      genuine_words.reserve(sent->components().size());
      for (const auto& comp : sent->components()) {
        genuine_words.push_back(comp.text);
      }
      if (!sliced_shadow) {
        user_words = genuine_words;
      }

      const double lm_poet = PredictionService::instance().ScoreRerankSentencePoet(
          cfg_, preceding_cleaned, genuine_words, sent->text(), user_words,
          traditional, has_explicit_eos, /*enable_implicit_clause_end=*/true);
      const double scaled_lm = static_cast<double>(cfg_.rerank_scale) * lm_poet;
      const double same_sc = alpha_same_base * base_score + scaled_lm;
      const double cross_sc = base_score + scaled_lm;
      items.push_back(
          ScoredCand{std::move(outer), same_sc, cross_sc, syllable_diffs});
    }

    // Step 1: pick the strongest same-code homophone sentence (diffs == 0)
    // using de-biased `same_score` (eliminating dict split-word bias).
    size_t best_same_idx = 0;
    for (size_t k = 1; k < items.size(); ++k) {
      if (items[k].syllable_diffs_from_top == 0u &&
          items[k].same_score > items[best_same_idx].same_score) {
        best_same_idx = k;
      }
    }

    // Step 2: cross-code touch-corrected challengers (diffs > 0) compete
    // against `best_same_idx` using full `cross_score` (preserving touch
    // credibility penalties in base_score) plus explicit cross-code margins.
    constexpr double kCrossCodeTop1Margin = 1.3;
    constexpr double kCrossCodeExtraSyllableMargin = 2.5;
    size_t winner_idx = best_same_idx;
    double winner_cross = items[best_same_idx].cross_score;
    for (size_t k = 0; k < items.size(); ++k) {
      const size_t diffs = items[k].syllable_diffs_from_top;
      if (diffs == 0u)
        continue;
      const double required_floor =
          protect_cross_code_top1
              ? (items[best_same_idx].cross_score + kCrossCodeTop1Margin +
                 kCrossCodeExtraSyllableMargin *
                     static_cast<double>(diffs - 1u))
              : items[best_same_idx].cross_score;
      if (items[k].cross_score > required_floor &&
          items[k].cross_score > winner_cross) {
        winner_idx = k;
        winner_cross = items[k].cross_score;
      }
    }

    (*head)[begin] = std::move(items[winner_idx].outer);
    items.erase(items.begin() + static_cast<ptrdiff_t>(winner_idx));
    std::stable_sort(items.begin(), items.end(),
                     [](const ScoredCand& a, const ScoredCand& b) {
                       return a.same_score > b.same_score;
                     });
    for (size_t k = 0; k < items.size(); ++k) {
      (*head)[begin + 1 + k] = std::move(items[k].outer);
    }
  }

  void RerankPhraseRun(std::vector<rime::an<rime::Candidate>>* head,
                       size_t begin,
                       size_t end,
                       rime::Schema* schema,
                       rime::Config* config,
                       const std::string& preceding_cleaned,
                       const std::string& stage1_ctx,
                       bool traditional,
                       bool dict_weighted,
                       bool contextual_suggestions,
                       bool schema_prefers_simplified) {
    struct ScoredCand {
      rime::an<rime::Candidate> outer;
      double score = 0.0;
    };
    std::vector<ScoredCand> items;
    items.reserve(end - begin);

    const bool strip_stage1 = contextual_suggestions && cfg_.enable_grammar &&
                              LmModuleOwnsGrammar() && !stage1_ctx.empty();
    const bool lock_single_char_run =
        (CountUtf8Codepoints((*head)[begin]->text()) == 1u);

    for (size_t idx = begin; idx < end; ++idx) {
      auto outer = (*head)[idx];
      auto genuine = rime::Candidate::GetGenuineCandidate(outer);
      auto phrase = rime::As<rime::Phrase>(genuine);
      if (lock_single_char_run && CountUtf8Codepoints(outer->text()) != 1u) {
        items.push_back(
            ScoredCand{std::move(outer), -1e9 - static_cast<double>(idx)});
        continue;
      }
      double w_base = phrase ? phrase->weight() : outer->quality();
      if (strip_stage1 && phrase) {
        // ContextualTranslation mutated phrase->weight() in-place with Stage-1
        // Grammar::Evaluate(stage1_ctx, genuine->text()). Strip it before
        // adding Stage-2 score to prevent double-counting.
        const double stage1_score =
            PredictionService::instance().ScoreGrammarTransition(
                cfg_, dict_weighted, stage1_ctx, genuine->text(), true,
                nullptr, /*speculative=*/false,
                /*context_already_clean=*/false,
                /*schema_prefers_simplified=*/schema_prefers_simplified);
        w_base -= stage1_score;
      }
      const double lm_step = PredictionService::instance().ScoreRerankWord(
          cfg_, schema, config, preceding_cleaned, outer->text(), traditional);
      const double total =
          w_base + static_cast<double>(cfg_.rerank_scale) * lm_step;
      items.push_back(ScoredCand{std::move(outer), total});
    }

    std::stable_sort(items.begin(), items.end(),
                     [](const ScoredCand& a, const ScoredCand& b) {
                       return a.score > b.score;
                     });
    for (size_t k = 0; k < items.size(); ++k) {
      (*head)[begin + k] = std::move(items[k].outer);
    }
  }

  rime::an<rime::Translation> translation_;
  rime::Engine* engine_ = nullptr;
  EffectiveLmConfig cfg_;
  bool prepared_ = false;
  std::deque<rime::an<rime::Candidate>> buffer_;
};

}  // namespace

void LmFilterRuntimeState::Init(rime::Engine* engine) {
  rime::Config* config =
      (engine && engine->schema()) ? engine->schema()->config() : nullptr;
  has_schema_yaml = (config != nullptr);
  schema_yaml = LmConfigManager::instance().ExtractSchemaYaml(config);
  last_config_epoch = PredictionService::instance().host_config_epoch();
  cfg = LmConfigManager::instance().ResolveWithCachedYaml(schema_yaml,
                                                          has_schema_yaml);
  if (cfg.enabled) {
    PredictionService::instance().RememberSchemaConfig(schema_yaml,
                                                       has_schema_yaml);
    if (cfg.enable_reranker || cfg.enable_predict || cfg.enable_grammar) {
      PredictionService::instance().PreloadForConfig(
          cfg,
          /*open_existing_user_db=*/(cfg.user_weight > 0.0f ||
                                     cfg.auto_learn_commits));
    }
  }
  if (engine && cfg.enabled) {
    if (cfg.auto_learn_commits &&
        (cfg.enable_predict || cfg.enable_grammar || cfg.enable_reranker)) {
      CommitObserverRegistry::instance().EnsureAttachedForEngine(engine);
    }
    if (cfg.enable_grammar) {
      CommitObserverRegistry::instance().EnsureComposeContextHookForEngine(
          engine);
    }
  }
}

void LmFilterRuntimeState::RefreshAndAttach(rime::Engine* engine) {
  const uint64_t cfg_epoch = PredictionService::instance().host_config_epoch();
  if (cfg_epoch != last_config_epoch) {
    cfg = LmConfigManager::instance().ResolveWithCachedYaml(schema_yaml,
                                                            has_schema_yaml);
    last_config_epoch = cfg_epoch;
  }
  if (engine && cfg.enabled) {
    if (cfg.auto_learn_commits &&
        (cfg.enable_predict || cfg.enable_grammar || cfg.enable_reranker)) {
      CommitObserverRegistry::instance().EnsureAttachedForEngine(engine);
    }
    if (cfg.enable_grammar) {
      CommitObserverRegistry::instance().EnsureComposeContextHookForEngine(
          engine);
    }
  }
}

LmRerankerFilter::LmRerankerFilter(const rime::Ticket& ticket)
    : rime::Filter(ticket) {
  rime::Config* config =
      (engine_ && engine_->schema()) ? engine_->schema()->config() : nullptr;
  schema_has_lm3_translator_ = SchemaHasLm3Translator(config);
  state_.Init(engine_);
}

rime::an<rime::Translation> LmRerankerFilter::Apply(
    rime::an<rime::Translation> translation,
    rime::CandidateList* /*candidates*/) {
  state_.RefreshAndAttach(engine_);
  PredictionService::ClearThreadComposePrefix();
  PredictionService::ClearThreadComposeStart();
  if (state_.cfg.enabled) {
    // Translators for this segment have finished; bump turn_epoch so the next
    // segment or keystroke starts with a fresh Stage-1 context budget.
    PredictionService::instance().BumpTurnEpoch();
  }
  const bool skip_for_lm3_translator =
      schema_has_lm3_translator_ && state_.cfg.enable_grammar &&
      PredictionService::instance().IsLm3Active(state_.cfg);
  if (skip_for_lm3_translator || !translation || translation->exhausted() ||
      !state_.cfg.enabled || !state_.cfg.enable_reranker) {
    return translation;
  }
  return rime::New<LmRerankerTranslation>(std::move(translation), engine_,
                                          state_.cfg);
}

LmAwareUniquifier::LmAwareUniquifier(const rime::Ticket& ticket)
    : rime::Uniquifier(ticket) {
  rime::Config* config =
      (engine_ && engine_->schema()) ? engine_->schema()->config() : nullptr;
  explicit_lm_reranker_ = SchemaHasExplicitLmReranker(config);
  schema_has_lm3_translator_ = SchemaHasLm3Translator(config);
  state_.Init(engine_);
}

rime::an<rime::Translation> LmAwareUniquifier::Apply(
    rime::an<rime::Translation> translation,
    rime::CandidateList* candidates) {
  state_.RefreshAndAttach(engine_);
  if (!explicit_lm_reranker_) {
    PredictionService::ClearThreadComposePrefix();
    PredictionService::ClearThreadComposeStart();
  }
  if (state_.cfg.enabled && !explicit_lm_reranker_) {
    PredictionService::instance().BumpTurnEpoch();
  }
  const bool skip_for_lm3_translator =
      schema_has_lm3_translator_ && state_.cfg.enable_grammar &&
      PredictionService::instance().IsLm3Active(state_.cfg);
  if (!explicit_lm_reranker_ && !skip_for_lm3_translator && translation &&
      !translation->exhausted() && state_.cfg.enabled &&
      state_.cfg.enable_reranker) {
    translation = rime::New<LmRerankerTranslation>(std::move(translation),
                                                   engine_, state_.cfg);
  }
  return rime::Uniquifier::Apply(std::move(translation), candidates);
}

}  // namespace rime::lm
