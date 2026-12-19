// Copyright RIME Developers. Distributed under the BSD License.

#include "sentence_reranker.h"

#include <algorithm>
#include <deque>
#include <string>
#include <string_view>
#include <vector>
#include <rime/candidate.h>
#include <rime/commit_history.h>
#include <rime/composition.h>
#include <rime/context.h>
#include <rime/engine.h>
#include <rime/gear/translator_commons.h>
#include <rime/schema.h>
#include <rime/translation.h>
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
    std::string preceding_raw;
    std::string stage1_ctx;
    if (ctx) {
      if (!ctx->commit_history().empty()) {
        preceding_raw = ctx->commit_history().latest_text();
      }
      if (span_start > 0) {
        stage1_ctx = ctx->composition().GetTextBefore(span_start);
        for (const rime::Segment& seg : ctx->composition()) {
          if (seg.end <= span_start) {
            if (auto sel = seg.GetSelectedCandidate()) {
              preceding_raw += sel->text();
            }
          } else {
            break;
          }
        }
      } else {
        stage1_ctx = preceding_raw;
      }
    }
    const std::string preceding_cleaned = CleanContextTail(preceding_raw, 32u);
    const std::string sample_surface =
        preceding_cleaned + (!head->empty() ? (*head)[0]->text() : "");
    const bool traditional =
        PredictionService::instance().DetectTraditional(ctx, sample_surface);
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
                            traditional);
        } else if (IsRerankablePhraseTier(tier)) {
          // Equal-weight shape-code protection: preserve static order for <= 4
          // code table runs when there is no preceding context, even when
          // preceded by a user_table candidate in the same window.
          const bool protect_equal_weight_table =
              (tier == "table" && !dict_weighted && preceding_cleaned.empty() &&
               span_end >= span_start && (span_end - span_start) <= 4u);
          if (!protect_equal_weight_table) {
            RerankPhraseRun(head, i, j, schema, config, preceding_cleaned,
                            stage1_ctx, traditional, dict_weighted,
                            contextual_suggestions);
          }
        }
      }
      i = j;
    }
  }

  void RerankSentenceRun(std::vector<rime::an<rime::Candidate>>* head,
                         size_t begin,
                         size_t end,
                         rime::Schema* schema,
                         rime::Config* config,
                         const std::string& preceding_cleaned,
                         bool traditional) {
    struct ScoredCand {
      rime::an<rime::Candidate> outer;  // Preserves ShadowCandidate verbatim.
      double score = 0.0;
    };
    std::vector<ScoredCand> items;
    items.reserve(end - begin);

    for (size_t idx = begin; idx < end; ++idx) {
      auto outer = (*head)[idx];
      auto genuine = rime::Candidate::GetGenuineCandidate(outer);
      auto sent = rime::As<rime::Sentence>(genuine);
      if (!sent || sent->components().empty()) {
        items.push_back(ScoredCand{std::move(outer), -1e9});
        continue;
      }
      // Strip Stage-1 2-word grammar score by restoring pure lexical weight
      // sum.
      double w_lex = 0.0;
      for (const auto& comp : sent->components()) {
        w_lex += comp.weight;
      }

      const std::string& outer_text = outer->text();
      const bool has_explicit_eos = HasTrailingSentenceBoundary(outer_text);
      const std::string_view outer_clause =
          StripTrailingBoundaryAndSpace(outer_text);

      std::vector<std::string> words;
      words.reserve(sent->components().size());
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
          words.push_back(
              SliceUtf8ByCodepoints(outer_clause, cp_offset, comp_cps));
          cp_offset += comp_cps;
        }
        sliced_shadow = aligned_ok && !words.empty();
      }
      if (!sliced_shadow) {
        words.clear();
        for (const auto& comp : sent->components()) {
          words.push_back(comp.text);
        }
      }

      const double lm_full = PredictionService::instance().ScoreRerankSentence(
          cfg_, schema, config, preceding_cleaned, words, traditional,
          has_explicit_eos);
      const double total =
          w_lex + static_cast<double>(cfg_.rerank_scale) * lm_full;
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

  void RerankPhraseRun(std::vector<rime::an<rime::Candidate>>* head,
                       size_t begin,
                       size_t end,
                       rime::Schema* schema,
                       rime::Config* config,
                       const std::string& preceding_cleaned,
                       const std::string& stage1_ctx,
                       bool traditional,
                       bool dict_weighted,
                       bool contextual_suggestions) {
    struct ScoredCand {
      rime::an<rime::Candidate> outer;
      double score = 0.0;
    };
    std::vector<ScoredCand> items;
    items.reserve(end - begin);

    const bool strip_stage1 = contextual_suggestions && cfg_.enable_grammar &&
                              LmModuleOwnsGrammar() && !stage1_ctx.empty();

    for (size_t idx = begin; idx < end; ++idx) {
      auto outer = (*head)[idx];
      auto genuine = rime::Candidate::GetGenuineCandidate(outer);
      auto phrase = rime::As<rime::Phrase>(genuine);
      double w_base = phrase ? phrase->weight() : outer->quality();
      if (strip_stage1 && phrase) {
        // ContextualTranslation mutated phrase->weight() in-place with Stage-1
        // Grammar::Evaluate(stage1_ctx, genuine->text()). Strip it before
        // adding Stage-2 score to prevent double-counting.
        const double stage1_score =
            PredictionService::instance().ScoreGrammarTransition(
                cfg_, dict_weighted, stage1_ctx, genuine->text(), true,
                nullptr);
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

LmRerankerFilter::LmRerankerFilter(const rime::Ticket& ticket)
    : rime::Filter(ticket) {
  rime::Config* config =
      (engine_ && engine_->schema()) ? engine_->schema()->config() : nullptr;
  cfg_ = LmConfigManager::instance().Resolve(config);
  if (engine_ && cfg_.enabled && cfg_.enable_predict &&
      cfg_.auto_learn_commits) {
    CommitObserverRegistry::instance().EnsureAttachedForEngine(engine_);
  }
}

rime::an<rime::Translation> LmRerankerFilter::Apply(
    rime::an<rime::Translation> translation,
    rime::CandidateList* /*candidates*/) {
  if (!translation || translation->exhausted() || !cfg_.enabled ||
      !cfg_.enable_reranker) {
    return translation;
  }
  return rime::New<LmRerankerTranslation>(std::move(translation), engine_,
                                          cfg_);
}

}  // namespace rime::lm
