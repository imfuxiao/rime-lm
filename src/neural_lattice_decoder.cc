// Copyright RIME Developers. Distributed under the BSD License.

#include "neural_lattice_decoder.h"

#include <boost/algorithm/string/join.hpp>
#include <boost/range/adaptor/reversed.hpp>
#include <rime/algo/syllabifier.h>
#include <rime/candidate.h>
#include <rime/composition.h>
#include <rime/context.h>
#include <rime/dict/corrector.h>
#include <rime/dict/dictionary.h>
#include <rime/dict/table.h>
#include <rime/dict/user_dictionary.h>
#include <rime/engine.h>
#include <rime/gear/poet.h>
#include <rime/gear/translator_commons.h>
#include <rime/registry.h>
#include <rime/schema.h>
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <stack>
#include <unordered_set>
#include "commit_observer.h"
#include "lm_text_utils.h"
#include "prediction_service.h"

namespace rime::lm {

namespace {

struct Lm3SyllabifyTask {
  const rime::Code& code;
  const rime::SyllableGraph& graph;
  size_t target_pos;
  std::function<void(Lm3SyllabifyTask*, size_t, size_t, size_t)> push;
  std::function<void(Lm3SyllabifyTask*, size_t)> pop;
};

bool SyllabifyDfs(Lm3SyllabifyTask* task, size_t depth, size_t current_pos) {
  if (depth == task->code.size()) {
    return current_pos == task->target_pos;
  }
  const rime::SyllableId sid = task->code.at(depth);
  auto z = task->graph.edges.find(current_pos);
  if (z == task->graph.edges.end())
    return false;
  for (const auto& y : boost::adaptors::reverse(z->second)) {
    const size_t end_pos = y.first;
    if (end_pos > task->target_pos)
      continue;
    if (y.second.find(sid) != y.second.end()) {
      task->push(task, depth, current_pos, end_pos);
      if (SyllabifyDfs(task, depth + 1, end_pos))
        return true;
      task->pop(task, depth);
    }
  }
  return false;
}

bool CanSyllabifyCodeInGraph(const rime::Code& code,
                             const rime::SyllableGraph& graph,
                             size_t start_pos,
                             size_t target_pos,
                             bool is_t9,
                             size_t total_len,
                             double* out_best_cred) {
  if (code.empty())
    return false;
  double best_cred = -1e9;
  bool found = false;

  std::function<void(size_t, size_t, double)> dfs =
      [&](size_t depth, size_t cur_pos, double acc_cred) {
        if (found && acc_cred <= best_cred)
          return;
        if (depth == code.size()) {
          if (cur_pos == target_pos) {
            if (!found || acc_cred > best_cred) {
              best_cred = acc_cred;
              found = true;
            }
          }
          return;
        }
        const rime::SyllableId sid = code.at(depth);
        auto z = graph.edges.find(cur_pos);
        if (z == graph.edges.end())
          return;
        for (const auto& y : boost::adaptors::reverse(z->second)) {
          const size_t end_pos = y.first;
          if (end_pos <= cur_pos || end_pos > target_pos)
            continue;
          auto pit = y.second.find(sid);
          if (pit == y.second.end())
            continue;
          double step_cred = std::min(0.0, pit->second.credibility);
          if (pit->second.type == rime::kAbbreviation) {
            step_cred = std::min(step_cred, -4.605);
            if (is_t9 && (end_pos - cur_pos == 1u) && total_len >= 3u) {
              step_cred -= 3.2;  // Never tile multi-digit T9 sentences with 1-digit abbreviations
            }
          } else if (pit->second.type == rime::kCompletion) {
            step_cred = std::min(step_cred, -5.5);
          }
          if (pit->second.is_correction) {
            step_cred = std::min(step_cred, -4.605);
          }
          dfs(depth + 1, end_pos, acc_cred + step_cred);
        }
      };

  dfs(0, start_pos, 0.0);
  if (found && out_best_cred) {
    *out_best_cred = best_cred;
  }
  return found;
}

class Lm3PhraseSyllabifier : public rime::PhraseSyllabifier {
 public:
  Lm3PhraseSyllabifier(rime::ScriptTranslator* translator,
                       rime::Corrector* corrector,
                       const std::string& input,
                       size_t start)
      : translator_(translator),
        input_(input),
        start_(start),
        syllabifier_(translator->delimiters(),
                     translator->enable_completion(),
                     translator->strict_spelling(),
                     translator->canonicalizer()) {
    if (corrector) {
      syllabifier_.EnableCorrection(corrector);
    }
  }

  size_t Build(rime::Prism& prism) {
    return static_cast<size_t>(
        syllabifier_.BuildSyllableGraph(input_, prism, &graph_));
  }

  const rime::SyllableGraph& graph() const { return graph_; }

  rime::Spans Syllabify(const rime::Phrase* phrase) override {
    rime::Spans res;
    if (!phrase || phrase->start() < start_ || phrase->end() < phrase->start())
      return res;
    std::vector<size_t> verts;
    verts.push_back(start_);
    Lm3SyllabifyTask task{
        phrase->code(),
        graph_,
        phrase->end() - start_,
        [&](Lm3SyllabifyTask*, size_t, size_t, size_t next_pos) {
          verts.push_back(start_ + next_pos);
        },
        [&](Lm3SyllabifyTask*, size_t) { verts.pop_back(); }};
    if (SyllabifyDfs(&task, 0, phrase->start() - start_)) {
      res.set_vertices(std::move(verts));
    }
    return res;
  }

  std::string GetPreeditString(const rime::Phrase& cand) const {
    if (cand.start() < start_ || cand.end() < cand.start())
      return {};
    const auto& delimiters = translator_->delimiters();
    std::stack<size_t> lengths;
    std::string output;
    Lm3SyllabifyTask task{
        cand.matching_code(),
        graph_,
        cand.end() - start_,
        [&](Lm3SyllabifyTask*, size_t depth, size_t current_pos, size_t next_pos) {
          const size_t len = output.length();
          if (depth > 0 && len > 0 &&
              delimiters.find(output[len - 1]) == std::string::npos) {
            output += delimiters.at(0);
          }
          output.append(input_, current_pos, next_pos - current_pos);
          lengths.push(len);
        },
        [&](Lm3SyllabifyTask*, size_t) {
          output.resize(lengths.top());
          lengths.pop();
        }};
    if (SyllabifyDfs(&task, 0, cand.start() - start_)) {
      return translator_->FormatPreedit(output);
    }
    const size_t rel_end = std::min(input_.size(), cand.end() - start_);
    return translator_->FormatPreedit(input_.substr(0, rel_end));
  }

  std::string GetOriginalSpelling(const rime::Phrase& cand) const {
    if (translator_ &&
        static_cast<int>(cand.code().size()) <= translator_->spelling_hints()) {
      return translator_->Spell(cand.code());
    }
    return {};
  }

 private:
  rime::ScriptTranslator* translator_;
  std::string input_;
  size_t start_;
  rime::Syllabifier syllabifier_;
  rime::SyllableGraph graph_;
};

bool IsComposedSentenceCandidate(const rime::an<rime::Candidate>& cand) {
  if (!cand)
    return false;
  if (cand->type() == "sentence")
    return true;
  auto gen = rime::Candidate::GetGenuineCandidate(cand);
  return gen && (gen->type() == "sentence" ||
                 static_cast<bool>(rime::As<rime::Sentence>(gen)));
}

bool IsSingleSyllableInput(const rime::SyllableGraph& sg,
                           size_t consumed,
                           bool is_t9) {
  if (consumed == 0)
    return false;
  if (consumed == 1)
    return true;
  if (is_t9)
    return false;
  auto it0 = sg.edges.find(0);
  if (it0 == sg.edges.end())
    return false;
  auto it_end = it0->second.find(consumed);
  if (it_end == it0->second.end())
    return false;
  for (const auto& kv : it_end->second) {
    if (!kv.second.is_correction &&
        (kv.second.type == rime::kNormalSpelling ||
         kv.second.type == rime::kFuzzySpelling)) {
      return true;
    }
  }
  return false;
}

bool HasUncorrectedNormalFullSpan(const rime::SyllableGraph& sg,
                                  size_t consumed,
                                  size_t input_len,
                                  bool is_t9) {
  if (input_len == 0 || consumed != input_len)
    return false;
  std::vector<uint8_t> reach(input_len + 1, 0u);
  reach[0] = 1u;
  for (size_t pos = 0; pos < input_len; ++pos) {
    if (!reach[pos])
      continue;
    auto it = sg.edges.find(pos);
    if (it == sg.edges.end())
      continue;
    for (const auto& end_kv : it->second) {
      const size_t end_pos = end_kv.first;
      if (end_pos <= pos || end_pos > input_len)
        continue;
      for (const auto& syl_kv : end_kv.second) {
        const auto& props = syl_kv.second;
        if (props.is_correction)
          continue;
        const bool ok_type =
            is_t9 ? (props.type < rime::kCompletion)
                  : (props.type == rime::kNormalSpelling ||
                     props.type == rime::kFuzzySpelling);
        if (ok_type) {
          reach[end_pos] = 1u;
          break;
        }
      }
    }
  }
  return reach[input_len] != 0u;
}

bool CanCandidateSyllabifyInGraph(const rime::an<rime::Candidate>& cand,
                                  const rime::SyllableGraph& sg,
                                  size_t seg_start,
                                  bool is_t9,
                                  size_t total_len) {
  if (!cand || cand->start() < seg_start || cand->end() <= cand->start())
    return false;
  const size_t rel_start = cand->start() - seg_start;
  const size_t rel_end = cand->end() - seg_start;
  if (rel_end > total_len)
    return false;
  auto gen = rime::Candidate::GetGenuineCandidate(cand);
  if (auto st = rime::As<rime::Sentence>(gen)) {
    return !st->code().empty() &&
           CanSyllabifyCodeInGraph(st->code(), sg, rel_start, rel_end, is_t9,
                                   total_len, nullptr);
  }
  if (auto ph = rime::As<rime::Phrase>(gen)) {
    if (ph->entry().IsPredictiveMatch() || ph->type() == "completion") {
      const rime::Code& mc = ph->matching_code();
      if (mc.empty())
        return true;
      return CanSyllabifyCodeInGraph(mc, sg, rel_start, rel_end, is_t9,
                                     total_len, nullptr);
    }
    return !ph->code().empty() &&
           CanSyllabifyCodeInGraph(ph->code(), sg, rel_start, rel_end, is_t9,
                                   total_len, nullptr);
  }
  return true;
}

bool LookupUnpenalizedTableWeight(rime::Dictionary* dict,
                                  const std::string& text,
                                  const rime::Code& code,
                                  double* out_raw_weight) {
  if (!dict || code.empty())
    return false;
  constexpr double kTableLogWeightScale = 18.420680743952367;  // log(1e8)
  bool found = false;
  double best = -1e9;
  for (const auto& table : dict->tables()) {
    if (!table || !table->IsOpen())
      continue;
    rime::TableAccessor acc = (code.size() == 1u)
                                  ? table->QueryWords(code[0])
                                  : table->QueryPhrases(code);
    for (; !acc.exhausted(); acc.Next()) {
      if (acc.code() != code)
        continue;
      const auto* e = acc.entry();
      if (!e || table->GetEntryText(*e) != text)
        continue;
      const double w = static_cast<double>(e->weight) - kTableLogWeightScale;
      if (!found || w > best) {
        best = w;
        found = true;
      }
    }
  }
  if (found && out_raw_weight) {
    *out_raw_weight = best;
  }
  return found;
}

bool LookupUnpenalizedUserWeight(rime::UserDictionary* user_dict,
                                 const std::string& text,
                                 const rime::Code& code,
                                 double* out_raw_weight) {
  if (!user_dict || !user_dict->loaded() || code.empty() || code.size() > 16u)
    return false;
  rime::SyllableGraph unit_sg;
  unit_sg.input_length = code.size();
  unit_sg.interpreted_length = code.size();
  for (size_t i = 0; i < code.size(); ++i) {
    rime::EdgeProperties ep;
    ep.type = rime::kNormalSpelling;
    ep.end_pos = i + 1u;
    ep.credibility = 0.0;
    unit_sg.edges[i][i + 1u][code[i]] = ep;
  }
  for (auto& start_kv : unit_sg.edges) {
    for (auto& end_kv : start_kv.second) {
      for (auto& syl_kv : end_kv.second) {
        unit_sg.indices[start_kv.first][syl_kv.first].push_back(&syl_kv.second);
      }
    }
  }
  auto col = user_dict->Lookup(unit_sg, 0, code.size());
  if (!col)
    return false;
  auto it = col->find(code.size());
  if (it == col->end())
    return false;
  bool found = false;
  double best = -1e9;
  while (!it->second.exhausted()) {
    auto ent = it->second.Peek();
    if (ent && ent->text == text && (!found || ent->weight > best)) {
      best = ent->weight;
      found = true;
    }
    if (!it->second.Next())
      break;
  }
  if (found && out_raw_weight) {
    *out_raw_weight = best;
  }
  return found;
}

// Offset aligning Rime UserDictionary log(formula_p) weights (~ -6.0 .. -0.5)
// onto the static Table dictionary log-probability scale (e->weight - log(1e8),
// ~ -15.5 .. -4.0) so routine daily userdb commits never blow up multi-word
// neural sentence composition while preserving calibrated personal habits.
constexpr double kUserToTableScaleOffset = 6.5;

void DecomposeComponentWeight(rime::Dictionary* dict,
                              rime::UserDictionary* user_dict,
                              const std::string& text,
                              const rime::Code& code,
                              double penalized_w,
                              bool force_user_tier,
                              const rime::SyllableGraph* exact_sg,
                              size_t rel_start,
                              size_t rel_end,
                              bool is_t9,
                              size_t total_len,
                              double* out_norm_raw_lex,
                              double* out_cred) {
  double table_w = 0.0;
  const bool has_table =
      LookupUnpenalizedTableWeight(dict, text, code, &table_w);
  double user_w = 0.0;
  bool has_user = false;
  if (user_dict && user_dict->loaded() &&
      (force_user_tier || !has_table || penalized_w > table_w + 0.05)) {
    has_user = LookupUnpenalizedUserWeight(user_dict, text, code, &user_w);
  }
  if (has_user &&
      (force_user_tier || !has_table ||
       (penalized_w <= user_w + 1e-4 &&
        std::abs(penalized_w - user_w) <= std::abs(penalized_w - table_w)))) {
    *out_cred = std::min(0.0, penalized_w - user_w);
    *out_norm_raw_lex =
        has_table ? std::max(table_w, user_w - kUserToTableScaleOffset)
                  : (user_w - kUserToTableScaleOffset);
    return;
  }
  if (has_table) {
    *out_cred = std::min(0.0, penalized_w - table_w);
    *out_norm_raw_lex = table_w;
    return;
  }
  double graph_cred = 0.0;
  if (exact_sg &&
      CanSyllabifyCodeInGraph(code, *exact_sg, rel_start, rel_end, is_t9,
                              total_len, &graph_cred)) {
    *out_cred = std::min(0.0, graph_cred);
    *out_norm_raw_lex = penalized_w - *out_cred;
    return;
  }
  *out_cred = 0.0;
  *out_norm_raw_lex = penalized_w;
}

struct CandidateLexSpatialBreakdown {
  rime::Code full_code;
  std::string genuine_text;
  std::vector<std::string> words;
  double penalized_lex_sum = 0.0;
  double raw_lex_sum = 0.0;
  double spatial_cred_sum = 0.0;
  double worst_edit_cred = 0.0;
  bool has_singleton = false;
  bool is_sentence = false;
  bool valid = false;
};

CandidateLexSpatialBreakdown DecomposeCandidateLexAndSpatial(
    rime::Dictionary* dict,
    rime::UserDictionary* user_dict,
    const rime::an<rime::Candidate>& cand,
    const rime::SyllableGraph* exact_sg = nullptr,
    size_t seg_start = 0,
    bool is_t9 = false,
    size_t total_len = 0) {
  CandidateLexSpatialBreakdown out;
  if (!cand)
    return out;
  auto gen = rime::Candidate::GetGenuineCandidate(cand);
  out.genuine_text = gen ? gen->text() : cand->text();
  if (auto st = rime::As<rime::Sentence>(gen)) {
    if (st->components().empty())
      return out;
    out.is_sentence = true;
    out.full_code = st->code();
    out.words.reserve(st->components().size());
    size_t cur_pos = (cand->start() >= seg_start) ? (cand->start() - seg_start) : 0u;
    const bool has_wlen = (st->word_lengths().size() == st->components().size());
    for (size_t i = 0; i < st->components().size(); ++i) {
      const auto& comp = st->components()[i];
      const size_t next_pos = has_wlen ? (cur_pos + st->word_lengths()[i]) : cur_pos;
      out.words.push_back(comp.text);
      if (st->components().size() >= 2u &&
          CountUtf8Codepoints(comp.text) <= 1u) {
        out.has_singleton = true;
      }
      out.penalized_lex_sum += comp.weight;
      double norm_raw = comp.weight;
      double comp_cred = 0.0;
      DecomposeComponentWeight(
          dict, user_dict, comp.text, comp.code, comp.weight,
          /*force_user_tier=*/false, has_wlen ? exact_sg : nullptr, cur_pos,
          next_pos, is_t9, total_len, &norm_raw, &comp_cred);
      out.raw_lex_sum += norm_raw;
      out.spatial_cred_sum += comp_cred;
      out.worst_edit_cred = std::min(out.worst_edit_cred, comp_cred);
      cur_pos = next_pos;
    }
    out.valid = true;
    return out;
  }
  if (auto ph = rime::As<rime::Phrase>(gen)) {
    if (ph->entry().IsPredictiveMatch() || ph->type() == "completion")
      return out;
    out.is_sentence = false;
    out.full_code = ph->code();
    out.words.push_back(ph->text());
    out.penalized_lex_sum = ph->weight();
    const size_t rel_s =
        (cand->start() >= seg_start) ? (cand->start() - seg_start) : 0u;
    const size_t rel_e =
        (cand->end() >= seg_start) ? (cand->end() - seg_start) : rel_s;
    double norm_raw = ph->weight();
    double comp_cred = 0.0;
    DecomposeComponentWeight(
        dict, user_dict, ph->text(), ph->code(), ph->weight(),
        /*force_user_tier=*/(ph->type() == "user_phrase"), exact_sg, rel_s,
        rel_e, is_t9, total_len, &norm_raw, &comp_cred);
    out.raw_lex_sum = norm_raw;
    out.spatial_cred_sum = comp_cred;
    out.worst_edit_cred = comp_cred;
    out.valid = true;
  }
  return out;
}

// Prepends high-confidence RIMELM03 candidates ahead of a base Translation while
// deduplicating identical surface texts and capping visible multi-word composed
// `rime::Sentence` candidates to the schema's `max_sentences_` (default 1, so only
// Candidate #1 is a full composed sentence and Candidates #2..N are prefix words/chars).
class PrependDedupTranslation : public rime::Translation {
 public:
  using TailFilterFn = std::function<bool(const rime::an<rime::Candidate>&)>;

  PrependDedupTranslation(
      std::vector<rime::an<rime::Candidate>> head,
      rime::an<rime::Translation> tail,
      size_t max_visible_sentences = std::numeric_limits<size_t>::max(),
      bool suppress_sentences_after_non_sentence = false,
      TailFilterFn tail_filter = {})
      : tail_(std::move(tail)),
        max_visible_sentences_(max_visible_sentences),
        suppress_sentences_after_non_sentence_(
            suppress_sentences_after_non_sentence),
        tail_filter_(std::move(tail_filter)) {
    bool saw_non_sentence = false;
    for (auto& c : head) {
      if (!c || c->text().empty())
        continue;
      const bool is_sent = IsComposedSentenceCandidate(c);
      if (is_sent) {
        if (emitted_sentences_ >= max_visible_sentences_ ||
            (suppress_sentences_after_non_sentence_ && saw_non_sentence)) {
          continue;
        }
      }
      if (seen_.insert(c->text()).second) {
        if (is_sent) {
          ++emitted_sentences_;
        } else {
          saw_non_sentence = true;
        }
        head_.push_back(std::move(c));
      }
    }
    if (saw_non_sentence && suppress_sentences_after_non_sentence_) {
      block_tail_sentences_ = true;
    }
    AdvanceTailToUnseen();
    set_exhausted(head_.empty() && (!tail_ || tail_->exhausted()));
  }

  bool Next() override {
    if (exhausted())
      return false;
    if (!head_.empty()) {
      head_.pop_front();
    } else if (tail_ && !tail_->exhausted()) {
      if (auto cur = tail_->Peek()) {
        if (IsComposedSentenceCandidate(cur)) {
          ++emitted_sentences_;
        }
      }
      tail_->Next();
      AdvanceTailToUnseen();
    }
    set_exhausted(head_.empty() && (!tail_ || tail_->exhausted()));
    return !exhausted();
  }

  rime::an<rime::Candidate> Peek() override {
    if (exhausted())
      return nullptr;
    if (!head_.empty())
      return head_.front();
    return (tail_ && !tail_->exhausted()) ? tail_->Peek() : nullptr;
  }

 private:
  void AdvanceTailToUnseen() {
    while (tail_ && !tail_->exhausted()) {
      auto c = tail_->Peek();
      if (c && !c->text().empty() && seen_.find(c->text()) == seen_.end()) {
        if (tail_filter_ && !tail_filter_(c)) {
          if (!tail_->Next())
            break;
          continue;
        }
        if (IsComposedSentenceCandidate(c) &&
            (block_tail_sentences_ ||
             emitted_sentences_ >= max_visible_sentences_)) {
          if (!tail_->Next())
            break;
          continue;
        }
        break;
      }
      if (!tail_->Next())
        break;
    }
  }

  std::deque<rime::an<rime::Candidate>> head_;
  rime::an<rime::Translation> tail_;
  std::unordered_set<std::string> seen_;
  size_t max_visible_sentences_ = std::numeric_limits<size_t>::max();
  size_t emitted_sentences_ = 0;
  bool suppress_sentences_after_non_sentence_ = false;
  bool block_tail_sentences_ = false;
  TailFilterFn tail_filter_;
};

template <class QueryResult>
void EnrollLm3GraphEdges(std::map<int, std::vector<Lm3GraphEdge>>& by_end,
                         const rime::an<QueryResult>& qr,
                         const rime::SyllableGraph& sg,
                         size_t s_pos,
                         bool is_t9,
                         size_t total_len,
                         size_t cap_per_span,
                         double weight_offset = 0.0) {
  if (!qr)
    return;
  for (auto& kv : *qr) {
    const size_t e_pos = static_cast<size_t>(kv.first);
    if (e_pos <= s_pos) continue;
    auto& list = by_end[kv.first];
    const size_t span_cap =
        (!is_t9 && (e_pos - s_pos <= 6u))
            ? std::max<size_t>(cap_per_span, 32u)
            : ((!is_t9 && (e_pos - s_pos <= 12u))
                   ? std::max<size_t>(cap_per_span, 18u)
                   : cap_per_span);
    while (list.size() < span_cap && !kv.second.exhausted()) {
      auto ent = kv.second.Peek();
      if (ent && !ent->text.empty()) {
        if (weight_offset != 0.0) {
          auto adjusted = rime::New<rime::DictEntry>(*ent);
          adjusted->weight += weight_offset;
          ent = std::move(adjusted);
        }
        double cred = 0.0;
        if (!CanSyllabifyCodeInGraph(ent->code, sg, s_pos, e_pos, is_t9,
                                     total_len, &cred)) {
          cred = ent->IsPredictiveMatch() ? -5.5 : 0.0;
        }
        // Deduplicate multi-tone / userdb-vs-table entries sharing identical
        // surface text on the same span (yields max(table_w, user_w - 6.5)).
        bool dup = false;
        for (auto& ex : list) {
          if (ex.entry && ex.entry->text == ent->text) {
            if (ent->weight - cred > ex.entry->weight - ex.spell_cred) {
              ex.entry = ent;
              ex.spell_cred = cred;
            }
            dup = true;
            break;
          }
        }
        if (!dup) {
          list.push_back(Lm3GraphEdge{std::move(ent), cred});
        }
      }
      if (!kv.second.Next())
        break;
    }
  }
}

rime::an<rime::Translation> ChainHeadAndTail(
    std::vector<rime::an<rime::Candidate>> head,
    rime::an<rime::Translation> tail,
    size_t max_visible_sentences = std::numeric_limits<size_t>::max(),
    bool suppress_sentences_after_non_sentence = false,
    PrependDedupTranslation::TailFilterFn tail_filter = {}) {
  if (head.empty() &&
      max_visible_sentences == std::numeric_limits<size_t>::max() &&
      !tail_filter) {
    return tail;
  }
  return rime::New<PrependDedupTranslation>(
      std::move(head), std::move(tail), max_visible_sentences,
      suppress_sentences_after_non_sentence, std::move(tail_filter));
}

}  // namespace

// ============================================================================
// Lm3AwareScriptTranslator
// ============================================================================

Lm3AwareScriptTranslator::Lm3AwareScriptTranslator(const rime::Ticket& ticket)
    : rime::ScriptTranslator(ticket) {
#if defined(RIME_LM3_HAS_TOUCH_BRIDGE)
  if (auto* comp = rime::Registry::instance().Find(
          rime::TouchTranslatorBridge::kRegistryKey)) {
    touch_attachment_ =
        static_cast<rime::TouchTranslatorBridge*>(comp)->AttachScript(this,
                                                                      engine_);
  }
#endif
}

Lm3AwareScriptTranslator::~Lm3AwareScriptTranslator() = default;

rime::an<rime::Translation> Lm3AwareScriptTranslator::Query(
    const rime::string& input,
    const rime::Segment& segment) {
  rime::Context* ctx = engine_ ? engine_->context() : nullptr;
  rime::Schema* schema = engine_ ? engine_->schema() : nullptr;
  rime::Config* config = schema ? schema->config() : nullptr;

  const bool eligible =
      (name_space_ == "translator") && dict_ && dict_->loaded() &&
      (!ctx || !ctx->get_option("ascii_mode")) &&
      !IsSkippableLmSegment(segment);
  EffectiveLmConfig cfg;
  bool lm_grammar_on = false;
  bool is_lm3 = false;
  if (eligible) {
    cfg = LmConfigManager::instance().Resolve(config);
    lm_grammar_on = cfg.enabled && cfg.enable_grammar;
    is_lm3 = lm_grammar_on && PredictionService::instance().IsLm3Active(cfg);
  }

  rime::an<rime::Translation> native;
  {
    struct ScopedPreSeedOptions {
      Lm3AwareScriptTranslator* self;
      int& max_sentences;
      double& cutoff;
      int& max_homophones;
      int saved_max;
      double saved_cutoff;
      int saved_homophones;
      bool saved_contextual;
      bool active;
      ~ScopedPreSeedOptions() {
        if (active) {
          PredictionService::SetThreadInLm3PreSeedPass(false);
          self->set_contextual_suggestions(saved_contextual);
        }
        max_sentences = saved_max;
        cutoff = saved_cutoff;
        max_homophones = saved_homophones;
      }
    } guard{this,
            max_sentences_,
            sentence_cutoff_threshold_,
            max_homophones_,
            max_sentences_,
            sentence_cutoff_threshold_,
            max_homophones_,
            contextual_suggestions(),
            is_lm3};
    if (is_lm3) {
      PredictionService::SetThreadInLm3PreSeedPass(true);
      // Avoid redundant ContextualTranslation weight mutations before QueryWithLm3
      set_contextual_suggestions(false);
      if (input.size() >= 4u && max_homophones_ < 6) {
        max_homophones_ = 6;
      }
      if (guard.saved_max == 1 && poet_ && input.size() >= 4u) {
        max_sentences_ = 3;
        sentence_cutoff_threshold_ = std::max(guard.saved_cutoff, 1.5);
      }
    }
    native = rime::ScriptTranslator::Query(input, segment);
    if (is_lm3) {
      PredictionService::SetThreadInLm3PreSeedPass(false);
      max_sentences_ = guard.saved_max;
      sentence_cutoff_threshold_ = guard.saved_cutoff;
    }

#if defined(RIME_LM3_HAS_TOUCH_BRIDGE)
    if (touch_attachment_) {
      const rime::ScriptTouchRuntime rt{
          poet_.get(),
          is_lm3 ? std::max(max_sentences_, 3) : max_sentences_,
          is_lm3 ? std::max(sentence_cutoff_threshold_, 1.5)
                 : sentence_cutoff_threshold_};
      native = touch_attachment_->WrapQuery(std::move(native), input, segment, rt);
    }
#endif
  }

  if (is_lm3) {
    native = QueryWithLm3(input, segment, cfg, std::move(native));
  }
  return native;
}

rime::an<rime::Translation> Lm3AwareScriptTranslator::QueryWithLm3(
    const rime::string& input,
    const rime::Segment& segment,
    const EffectiveLmConfig& cfg,
    rime::an<rime::Translation> native_base) {
  if (input.empty() || !dict_ || !dict_->prism())
    return native_base;

  rime::Context* ctx = engine_ ? engine_->context() : nullptr;
  rime::Schema* schema = engine_ ? engine_->schema() : nullptr;
  rime::Config* config = schema ? schema->config() : nullptr;

  const std::string preceding_cleaned =
      PredictionService::instance().ResolvePrecedingContextForCompose(
          ctx, segment.start);
  const bool traditional =
      PredictionService::instance().DetectTraditional(ctx, preceding_cleaned);
  const bool dict_weighted =
      PredictionService::instance().ProbeDictionaryWeighted(schema, config, cfg);

  const bool is_t9 =
      !input.empty() && input[0] >= '2' && input[0] <= '9';

  auto syllabifier = rime::New<Lm3PhraseSyllabifier>(
      this, corrector_.get(), input, segment.start);
  const size_t consumed = syllabifier->Build(*dict_->prism());
  const auto& sg = syllabifier->graph();
  const bool has_uncorrected_normal_full_span =
      HasUncorrectedNormalFullSpan(sg, consumed, input.size(), is_t9);

  // When the user's literal keystrokes already form a complete normal-syllable
  // parse across [0, input.size()), filter out partial/unchosen cross-code touch
  // mutations (e.g. "蝗虫式" [0..6), "火车啊" [0..7)) from the tail stream so
  // prefix selection candidates (#2..N) strictly reflect the user's typed syllables.
  PrependDedupTranslation::TailFilterFn clean_tail_filter;
  if (has_uncorrected_normal_full_span) {
    const size_t seg_start_cap = segment.start;
    clean_tail_filter = [syllabifier, seg_start_cap, consumed, is_t9](
                            const rime::an<rime::Candidate>& cand) -> bool {
      return CanCandidateSyllabifyInGraph(cand, syllabifier->graph(),
                                          seg_start_cap, is_t9, consumed);
    };
  }

  // Harvest top full-span (or stalled rescue span >= consumed) candidates from
  // `native_base` without losing ANY consumed candidate: overflow or unchosen
  // completion items go to `harvest_overflow` and rejoin the stream ahead of `native_base`.
  std::vector<rime::an<rime::Candidate>> native_head;
  std::vector<rime::an<rime::Candidate>> touch_rescue_head;
  std::vector<rime::an<rime::Candidate>> harvest_overflow;
  native_head.reserve(12);
  size_t max_native_end = segment.start + consumed;
  size_t harvested_total = 0;
  while (native_base && !native_base->exhausted() && harvested_total < 24) {
    auto c = native_base->Peek();
    if (!c) break;
    if (c->start() != segment.start || c->end() < segment.start + consumed) {
      break;
    }
    ++harvested_total;
    if (c->end() > max_native_end) {
      max_native_end = c->end();
    }
    if (c->end() == segment.start + consumed &&
        CanCandidateSyllabifyInGraph(c, sg, segment.start, is_t9, consumed)) {
      if (native_head.size() < 12) {
        native_head.push_back(c);
      } else {
        harvest_overflow.push_back(c);
      }
    } else {
      auto gn = rime::Candidate::GetGenuineCandidate(c);
      auto pn = rime::As<rime::Phrase>(gn);
      const bool is_pred =
          pn && (pn->entry().IsPredictiveMatch() || pn->type() == "completion");
      if (!is_pred && touch_rescue_head.size() < 10) {
        touch_rescue_head.push_back(c);
      } else {
        harvest_overflow.push_back(c);
      }
    }
    native_base->Next();
  }
  if (!touch_rescue_head.empty()) {
    std::vector<rime::an<rime::Candidate>> kept_rescues;
    kept_rescues.reserve(touch_rescue_head.size());
    for (auto& tr : touch_rescue_head) {
      if (tr && tr->end() == max_native_end) {
        kept_rescues.push_back(std::move(tr));
      } else if (tr) {
        harvest_overflow.push_back(std::move(tr));
      }
    }
    touch_rescue_head = std::move(kept_rescues);
  }

  // Detect Traditional-base dictionaries (e.g. `luna_pinyin` with `simplifier`
  // active, where primary dictionary entries are "火車"/"駛向"/"發" before filters run)
  // so LM3 converts them T2S for scoring without applying stray-Traditional penalties.
  bool eff_traditional = traditional;
  if (!eff_traditional && !native_head.empty() && native_head[0]) {
    auto g0 = rime::Candidate::GetGenuineCandidate(native_head[0]);
    const std::string& t0 = g0 ? g0->text() : native_head[0]->text();
    if (PredictionService::instance().HasStrayTraditionalChars(cfg, t0)) {
      eff_traditional = true;
    }
  }

  auto append_remaining_exact_and_overflow =
      [&](std::vector<rime::an<rime::Candidate>>* dst, size_t start_nh_idx = 0) {
        for (size_t k = start_nh_idx; k < native_head.size(); ++k) {
          if (native_head[k]) {
            dst->push_back(std::move(native_head[k]));
          }
        }
        for (auto& ov : harvest_overflow) {
          if (!ov) continue;
          if (clean_tail_filter && !clean_tail_filter(ov)) continue;
          dst->push_back(std::move(ov));
        }
      };

  const size_t max_visible_sentences =
      (max_sentences_ > 0) ? static_cast<size_t>(max_sentences_) : 0u;

  const double native_top_quality =
      (!native_head.empty() && native_head[0])
          ? native_head[0]->quality()
          : ((!touch_rescue_head.empty() && touch_rescue_head[0])
                 ? touch_rescue_head[0]->quality()
                 : (initial_quality() + 1.0));

  // Per-component spatial edit credibility threshold (-4.55 nats):
  // - Rejects dead-center neighbor noise (cost >= 80 -> <= -5.76 nats under
  //   -4.605 edit scale, and <= -4.625 nats under -3.70 edit scale);
  // - Admits genuine border/off-center/shifted typo rescues (cost <= 60 ->
  //   >= -4.32 nats), including 2-edit sentences where each edited word >= -4.55.
  constexpr double kValidSpanMinPerEditCredibility = -4.55;

  // Helper to interleave eligible full-word touch backups into `native_head[1..N]`
  // strictly by posterior weight (matching TouchCorrectionTranslation::ShouldInterleaveByWeight).
  auto append_exact_with_weighted_backups =
      [&](std::vector<rime::an<rime::Candidate>>* dst,
          size_t start_nh_idx,
          const std::vector<std::pair<rime::an<rime::Candidate>, double>>& backups) {
        size_t b_idx = 0;
        for (size_t k = start_nh_idx; k < native_head.size(); ++k) {
          const auto& nh = native_head[k];
          if (!nh) continue;
          double nh_w = -1e9;
          if (auto ph = rime::As<rime::Phrase>(
                  rime::Candidate::GetGenuineCandidate(nh))) {
            if (!ph->entry().IsPredictiveMatch() && ph->type() != "completion") {
              nh_w = ph->weight();
            }
          }
          while (b_idx < backups.size() && backups[b_idx].second > nh_w) {
            dst->push_back(backups[b_idx].first);
            ++b_idx;
          }
          dst->push_back(nh);
        }
        while (b_idx < backups.size()) {
          dst->push_back(backups[b_idx].first);
          ++b_idx;
        }
        for (auto& ov : harvest_overflow) {
          if (!ov) continue;
          if (clean_tail_filter && !clean_tail_filter(ov)) continue;
          dst->push_back(std::move(ov));
        }
      };

  // Broken-syllable / stalled-prism touch rescue (e.g. "womwnquchifan" ->
  // "我们去吃饭", "hoiwuixl" -> "火车驶向", "hoieiwu" [0..6)):
  // Preserve `CapQualityBelowSecondaryExact` by capping strictly to the max
  // quality among `max_native_end` candidates rather than partial-span prefixes!
  if (!has_uncorrected_normal_full_span && !touch_rescue_head.empty()) {
    std::vector<rime::an<rime::Candidate>> broken_pool;
    broken_pool.reserve(native_head.size() + touch_rescue_head.size());
    double broken_max_quality = -1e9;
    for (const auto& nh : native_head) {
      if (nh && nh->end() == max_native_end) {
        broken_max_quality = std::max(broken_max_quality, nh->quality());
        broken_pool.push_back(nh);
      }
    }
    for (const auto& tr : touch_rescue_head) {
      if (tr) {
        broken_max_quality = std::max(broken_max_quality, tr->quality());
        broken_pool.push_back(tr);
      }
    }
    if (broken_max_quality <= -1e8) {
      broken_max_quality = native_top_quality;
    }
    if (broken_pool.size() >= 2 && cfg.rerank_scale > 0.0f) {
      const double alpha_lex = dict_weighted ? 0.24 : 1.0;
      struct BrokenScored {
        rime::an<rime::Candidate> cand;
        double score = -1e9;
      };
      std::vector<BrokenScored> items;
      items.reserve(broken_pool.size());
      for (const auto& bc : broken_pool) {
        const bool is_exact =
            (bc->end() == segment.start + consumed) &&
            CanCandidateSyllabifyInGraph(bc, sg, segment.start, is_t9, consumed);
        const auto bd = DecomposeCandidateLexAndSpatial(
            dict_.get(), user_dict_.get(), bc, is_exact ? &sg : nullptr,
            segment.start, is_t9, consumed);
        if (!bd.valid) {
          items.push_back({bc, -1e9});
          continue;
        }
        const double lm_p =
            PredictionService::instance().ScoreRerankSentencePoet(
                cfg, preceding_cleaned, bd.words, bd.genuine_text, bd.words,
                eff_traditional, /*has_explicit_eos=*/false,
                /*enable_implicit_clause_end=*/bd.is_sentence);
        const double sc = alpha_lex * bd.raw_lex_sum +
                          1.00 * bd.spatial_cred_sum +
                          static_cast<double>(cfg.rerank_scale) * lm_p;
        items.push_back({bc, sc});
      }
      std::stable_sort(items.begin(), items.end(),
                       [](const BrokenScored& a, const BrokenScored& b) {
                         return a.score > b.score;
                       });
      for (size_t k = 0; k < items.size(); ++k) {
        broken_pool[k] = items[k].cand;
        broken_pool[k]->set_quality(broken_max_quality -
                                    static_cast<double>(k) * 0.002);
      }
    } else if (!broken_pool.empty() && broken_pool[0]) {
      broken_pool[0]->set_quality(broken_max_quality);
    }
    for (auto& nh : native_head) {
      if (nh && nh->end() < max_native_end) {
        broken_pool.push_back(std::move(nh));
      }
    }
    for (auto& ov : harvest_overflow) {
      if (ov) {
        broken_pool.push_back(std::move(ov));
      }
    }
    return ChainHeadAndTail(std::move(broken_pool), std::move(native_base),
                            max_visible_sentences,
                            /*suppress_sentences_after_non_sentence=*/true);
  }

  // Zero-context standalone <=3-char exact phrase fast-exit: preserve calibrated
  // static dictionary unigram Top-1 with 0.00ms extra compute, while interleaving
  // genuine border-tap full-word backups by posterior weight (e.g. 0-ctx "shuhu" -> 1:疏忽 2:数据).
  if (preceding_cleaned.empty() && dict_weighted && !native_head.empty() &&
      input.size() > 2u) {
    auto g0 = rime::Candidate::GetGenuineCandidate(native_head[0]);
    if (auto p0 = rime::As<rime::Phrase>(g0)) {
      const std::string& t0 = p0->type();
      if ((t0 == "phrase" || t0 == "user_phrase") &&
          !p0->entry().IsPredictiveMatch() &&
          CountUtf8Codepoints(native_head[0]->text()) <= 3u) {
        std::vector<std::pair<rime::an<rime::Candidate>, double>> backups;
        for (const auto& tr : touch_rescue_head) {
          const auto bd = DecomposeCandidateLexAndSpatial(
              dict_.get(), user_dict_.get(), tr);
          if (bd.valid && !bd.is_sentence &&
              bd.worst_edit_cred >= kValidSpanMinPerEditCredibility) {
            backups.emplace_back(tr, bd.penalized_lex_sum);
          }
        }
        std::vector<rime::an<rime::Candidate>> fast_head;
        fast_head.reserve(native_head.size() + backups.size() +
                          harvest_overflow.size());
        fast_head.push_back(native_head[0]);
        append_exact_with_weighted_backups(&fast_head, 1u, backups);
        return ChainHeadAndTail(std::move(fast_head), std::move(native_base),
                                max_visible_sentences,
                                /*suppress_sentences_after_non_sentence=*/true,
                                std::move(clean_tail_filter));
      }
    }
  }

  std::vector<rime::an<rime::Candidate>> prepended;

  // 1. Single-Syllable Guard, Contextual 1-Char Homophone Reranking & 1-Syllable Typo Rescue:
  //    Never inject >=2-char predictive completion words ahead of single-character candidates,
  //    while allowing genuine border-tap 1-syllable rescues (e.g. "我想吃" + "gan" -> "饭").
  if (IsSingleSyllableInput(sg, consumed, is_t9)) {
    std::vector<std::pair<rime::an<rime::Candidate>, double>> rescue_1char_backups;
    for (const auto& tr : touch_rescue_head) {
      if (!tr || tr->end() != segment.start + consumed)
        continue;
      const auto bd =
          DecomposeCandidateLexAndSpatial(dict_.get(), user_dict_.get(), tr);
      if (bd.valid && !bd.is_sentence && bd.full_code.size() == 1u &&
          CountUtf8Codepoints(bd.genuine_text) == 1u &&
          bd.worst_edit_cred >= kValidSpanMinPerEditCredibility) {
        rescue_1char_backups.emplace_back(tr, bd.penalized_lex_sum);
      }
    }
    if (!preceding_cleaned.empty() && consumed == input.size() &&
        (native_head.size() + rescue_1char_backups.size()) >= 2 &&
        !native_head.empty() && cfg.rerank_scale > 0.0f) {
      auto g0 = rime::Candidate::GetGenuineCandidate(native_head[0]);
      auto p0 = rime::As<rime::Phrase>(g0);
      if (p0 && !p0->entry().IsPredictiveMatch() &&
          p0->code().size() == 1u &&
          native_head[0]->end() == segment.start + consumed) {
        const size_t target_cps = CountUtf8Codepoints(native_head[0]->text());
        const double alpha_w = dict_weighted ? 0.50 : 0.0;
        struct SingleCharScored {
          rime::an<rime::Candidate> cand;
          double score = -1e9;
          bool is_cross = false;
        };
        std::vector<SingleCharScored> items;
        items.reserve(native_head.size() + rescue_1char_backups.size());
        for (const auto& nc : native_head) {
          if (!nc || nc->end() != segment.start + consumed)
            continue;
          auto gn = rime::Candidate::GetGenuineCandidate(nc);
          auto pn = rime::As<rime::Phrase>(gn);
          if (!pn || pn->entry().IsPredictiveMatch() ||
              pn->code().size() != 1u ||
              CountUtf8Codepoints(nc->text()) != target_cps) {
            continue;
          }
          const std::string& gtxt = gn ? gn->text() : nc->text();
          double cand_lex_w = pn->weight();
          if (user_dict_ && user_dict_->loaded() &&
              (pn->type() == "user_phrase" || pn->entry().commit_count > 0)) {
            const auto bd = DecomposeCandidateLexAndSpatial(
                dict_.get(), user_dict_.get(), nc);
            if (bd.valid) {
              cand_lex_w = bd.raw_lex_sum + bd.spatial_cred_sum;
            } else {
              cand_lex_w -= kUserToTableScaleOffset;
            }
          }
          const double lm_sc = PredictionService::instance().ScoreRerankWord(
              cfg, schema, config, preceding_cleaned, gtxt, eff_traditional);
          const double trad_pen =
              (!eff_traditional &&
               PredictionService::instance().HasStrayTraditionalChars(cfg, gtxt))
                  ? -3.5
                  : 0.0;
          const double tot =
              alpha_w * cand_lex_w +
              static_cast<double>(cfg.rerank_scale) * lm_sc + trad_pen;
          items.push_back({nc, tot, false});
        }
        for (const auto& rb : rescue_1char_backups) {
          const auto bd = DecomposeCandidateLexAndSpatial(
              dict_.get(), user_dict_.get(), rb.first);
          if (!bd.valid || CountUtf8Codepoints(rb.first->text()) != target_cps)
            continue;
          const double lm_sc = PredictionService::instance().ScoreRerankWord(
              cfg, schema, config, preceding_cleaned, bd.genuine_text,
              eff_traditional);
          const double trad_pen =
              (!eff_traditional &&
               PredictionService::instance().HasStrayTraditionalChars(
                   cfg, bd.genuine_text))
                  ? -3.5
                  : 0.0;
          const double tot =
              alpha_w * bd.raw_lex_sum + 1.00 * bd.spatial_cred_sum +
              static_cast<double>(cfg.rerank_scale) * lm_sc + trad_pen;
          items.push_back({rb.first, tot, true});
        }
        if (items.size() >= 2) {
          const double orig_top_sc = items[0].score;
          size_t winner = 0;
          double best_sc = orig_top_sc;
          for (size_t k = 1; k < items.size(); ++k) {
            const double req_margin = items[k].is_cross ? 1.15 : 1.10;
            if (items[k].score > orig_top_sc + req_margin &&
                items[k].score > best_sc) {
              best_sc = items[k].score;
              winner = k;
            }
          }
          prepended.reserve(items.size() + native_head.size() +
                            harvest_overflow.size());
          items[winner].cand->set_quality(native_top_quality + 0.02);
          prepended.push_back(items[winner].cand);
          items.erase(items.begin() + static_cast<ptrdiff_t>(winner));
          std::stable_sort(
              items.begin(), items.end(),
              [](const SingleCharScored& a, const SingleCharScored& b) {
                return a.score > b.score;
              });
          for (size_t k = 0; k < items.size(); ++k) {
            items[k].cand->set_quality(native_top_quality + 0.015 -
                                       static_cast<double>(k) * 0.002);
            prepended.push_back(std::move(items[k].cand));
          }
          append_remaining_exact_and_overflow(&prepended, 0u);
          return ChainHeadAndTail(std::move(prepended), std::move(native_base),
                                  max_visible_sentences,
                                  /*suppress_sentences_after_non_sentence=*/true,
                                  std::move(clean_tail_filter));
        }
      }
    }
    if (!native_head.empty()) {
      prepended.push_back(native_head[0]);
      append_exact_with_weighted_backups(&prepended, 1u, rescue_1char_backups);
    } else {
      append_exact_with_weighted_backups(&prepended, 0u, rescue_1char_backups);
    }
    return ChainHeadAndTail(std::move(prepended), std::move(native_base),
                            max_visible_sentences,
                            /*suppress_sentences_after_non_sentence=*/true,
                            std::move(clean_tail_filter));
  }

  // 2. Non-Markov Diversity Beam + Native Seed Fusion + Single-Pass Tree-Attention
  if (consumed >= 2 && sg.edges.size() >= 1) {
    const bool enable_user =
        user_dict_ && user_dict_->loaded() && !IsUserDictDisabledFor(input);
    const size_t homophone_cap =
        is_t9 ? 10u
              : std::max<size_t>(static_cast<size_t>(std::max(max_homophones_, 1)),
                                 14u);

    std::map<int, std::map<int, std::vector<Lm3GraphEdge>>> word_graph;
    for (const auto& edge_kv : sg.edges) {
      const size_t s_pos = edge_kv.first;
      auto& same_start = word_graph[static_cast<int>(s_pos)];
      if (enable_user) {
        EnrollLm3GraphEdges(same_start, user_dict_->Lookup(sg, s_pos, 6), sg,
                            s_pos, is_t9, sg.interpreted_length, homophone_cap,
                            -kUserToTableScaleOffset);
      }
      EnrollLm3GraphEdges(same_start, dict_->Lookup(sg, s_pos, &blacklist()), sg,
                          s_pos, is_t9, sg.interpreted_length, homophone_cap,
                          0.0);
    }

    auto calibrate_seed_entry = [&](rime::DictEntry* de,
                                    size_t s_p,
                                    size_t e_p,
                                    bool force_user_tier) -> double {
      double c_step = 0.0;
      const bool in_sg = CanSyllabifyCodeInGraph(
          de->code, sg, s_p, e_p, is_t9, sg.interpreted_length, &c_step);
      auto sit = word_graph.find(static_cast<int>(s_p));
      if (sit != word_graph.end()) {
        auto eit = sit->second.find(static_cast<int>(e_p));
        if (eit != sit->second.end()) {
          for (const auto& ed : eit->second) {
            if (ed.entry && ed.entry->text == de->text) {
              de->weight = ed.entry->weight;
              return ed.spell_cred;
            }
          }
        }
      }
      if (enable_user || force_user_tier) {
        double norm_raw = de->weight;
        double dec_cred = 0.0;
        DecomposeComponentWeight(
            dict_.get(), enable_user ? user_dict_.get() : nullptr, de->text,
            de->code, de->weight, force_user_tier, in_sg ? &sg : nullptr, s_p,
            e_p, is_t9, sg.interpreted_length, &norm_raw, &dec_cred);
        de->weight = norm_raw + dec_cred;
        return dec_cred;
      }
      return in_sg ? c_step : 0.0;
    };

    // Build seed hypotheses from `native_head`'s full-span Phrases & Poet Sentences
    std::vector<Lm3SeedHypothesis> seeds;
    seeds.reserve(native_head.size());
    std::string zero_ctx_long_phrase_top1;
    for (size_t ni = 0; ni < native_head.size(); ++ni) {
      const auto& nc = native_head[ni];
      if (!nc || nc->end() != segment.start + sg.interpreted_length)
        continue;
      auto gn = rime::Candidate::GetGenuineCandidate(nc);
      if (auto sent = rime::As<rime::Sentence>(gn)) {
        if (sent->components().empty() ||
            sent->components().size() != sent->word_lengths().size()) {
          continue;
        }
        Lm3SeedHypothesis sh;
        size_t cur_p = 0;
        for (size_t k = 0; k < sent->components().size(); ++k) {
          auto de = rime::New<rime::DictEntry>(sent->components()[k]);
          const size_t next_p = cur_p + sent->word_lengths()[k];
          sh.spell_cred_sum += calibrate_seed_entry(
              de.get(), cur_p, next_p, /*force_user_tier=*/false);
          sh.entries.push_back(std::move(de));
          sh.end_positions.push_back(next_p);
          cur_p = next_p;
        }
        if (cur_p == sg.interpreted_length) {
          seeds.push_back(std::move(sh));
        }
      } else if (auto ph = rime::As<rime::Phrase>(gn)) {
        if (ph->entry().IsPredictiveMatch()) continue;
        if (ni == 0 && preceding_cleaned.empty() && dict_weighted &&
            CountUtf8Codepoints(ph->text()) >= 4u) {
          zero_ctx_long_phrase_top1 = ph->text();
        }
        Lm3SeedHypothesis sh;
        auto de = rime::New<rime::DictEntry>(ph->entry());
        sh.spell_cred_sum = calibrate_seed_entry(
            de.get(), 0, sg.interpreted_length,
            /*force_user_tier=*/(ph->type() == "user_phrase"));
        sh.entries.push_back(std::move(de));
        sh.end_positions.push_back(sg.interpreted_length);
        seeds.push_back(std::move(sh));
      }
    }

    if (!eff_traditional && native_head.empty()) {
      if (auto git0 = word_graph.find(0); git0 != word_graph.end()) {
        for (auto eit = git0->second.rbegin(); eit != git0->second.rend(); ++eit) {
          if (!eit->second.empty() && eit->second[0].entry) {
            if (PredictionService::instance().HasStrayTraditionalChars(
                    cfg, eit->second[0].entry->text)) {
              eff_traditional = true;
            }
            break;
          }
        }
      }
    }

    const bool multi_syllable = sg.edges.size() >= 2;
    if (multi_syllable || !preceding_cleaned.empty()) {
      auto hyps = PredictionService::instance().DecodeLm3WordGraph(
          cfg, word_graph, sg.interpreted_length, preceding_cleaned,
          dict_weighted, eff_traditional, seeds, /*max_hypotheses=*/5);

      // Protect 0-context >=4-char exact dictionary idioms unless challenger wins by +2.0 nats
      if (!zero_ctx_long_phrase_top1.empty() && hyps.size() >= 2) {
        std::string h0_txt;
        for (const auto& e : hyps[0].entries) h0_txt += e->text;
        if (h0_txt != zero_ctx_long_phrase_top1) {
          for (size_t hi = 1; hi < hyps.size(); ++hi) {
            std::string hi_txt;
            for (const auto& e : hyps[hi].entries) hi_txt += e->text;
            if (hi_txt == zero_ctx_long_phrase_top1 &&
                hyps[0].total_score < hyps[hi].total_score + 2.0) {
              auto keep_top = std::move(hyps[hi]);
              hyps.erase(hyps.begin() + static_cast<ptrdiff_t>(hi));
              hyps.insert(hyps.begin(), std::move(keep_top));
              break;
            }
          }
        }
      }

      size_t emitted_hyps_sentences = 0;
      bool emitted_exact_phrase = false;
      for (const auto& hyp : hyps) {
        if (hyp.entries.empty())
          continue;
        if (hyp.entries.size() == 1) {
          emitted_exact_phrase = true;
          auto e_copy = rime::New<rime::DictEntry>(*hyp.entries[0]);
          auto ph = rime::New<rime::Phrase>(
              language(), "phrase", segment.start,
              segment.start + sg.interpreted_length, e_copy);
          ph->set_preedit(syllabifier->GetPreeditString(*ph));
          const auto sp = syllabifier->GetOriginalSpelling(*ph);
          if (!sp.empty() && (always_show_comments() || sp != ph->preedit())) {
            ph->set_comment(sp);
          }
          ph->set_syllabifier(syllabifier);
          ph->set_quality(native_top_quality + 0.05 -
                          static_cast<double>(prepended.size()) * 0.008);
          prepended.push_back(std::move(ph));
        } else {
          // Match native Rime (`max_sentences_`, default 1): emit only the single
          // best composed sentence (and none after an exact full-span dictionary phrase)
          // so Candidates #2..N remain prefix words/chars for step-by-step selection!
          if (emitted_hyps_sentences >= max_visible_sentences ||
              emitted_exact_phrase) {
            continue;
          }
          ++emitted_hyps_sentences;
          auto sent = rime::New<rime::Sentence>(language());
          for (size_t k = 0; k < hyp.entries.size(); ++k) {
            sent->Extend(*hyp.entries[k], hyp.end_positions[k], hyp.total_score);
          }
          sent->Offset(segment.start);
          sent->set_preedit(syllabifier->GetPreeditString(*sent));
          sent->set_syllabifier(syllabifier);
          sent->set_quality(native_top_quality + 0.05 -
                            static_cast<double>(prepended.size()) * 0.008);
          prepended.push_back(std::move(sent));
        }
      }
    }
  }

  // Evaluate genuine border/off-center cross-code touch challengers (`touch_rescue_head`)
  // against the authoritative exact-graph RIMELM03 champion (`exact_top`), while
  // preserving weighted phrase backups on 0-context exact phrases or rerank_scale == 0.
  std::vector<std::pair<rime::an<rime::Candidate>, double>> post_phrase_backups;
  if (!touch_rescue_head.empty()) {
    rime::an<rime::Candidate> exact_top =
        !prepended.empty()
            ? prepended[0]
            : (!native_head.empty() ? native_head[0] : nullptr);
    const auto exact_bd = DecomposeCandidateLexAndSpatial(
        dict_.get(), user_dict_.get(), exact_top, &sg, segment.start, is_t9,
        consumed);
    if (exact_bd.valid && cfg.rerank_scale > 0.0f &&
        (exact_bd.is_sentence || !preceding_cleaned.empty())) {
      const bool use_chunk_neutral = !exact_bd.has_singleton;
      const double alpha_lex = dict_weighted ? 0.24 : 1.0;
      auto score_cross_cand = [&](const CandidateLexSpatialBreakdown& bd) -> double {
        const bool clause_end = bd.is_sentence || exact_bd.is_sentence;
        const double lm_p =
            PredictionService::instance().ScoreRerankSentencePoet(
                cfg, preceding_cleaned, bd.words, bd.genuine_text, bd.words,
                eff_traditional, /*has_explicit_eos=*/false,
                /*enable_implicit_clause_end=*/clause_end);
        const double scaled_lm = static_cast<double>(cfg.rerank_scale) * lm_p;
        if (use_chunk_neutral) {
          return alpha_lex * bd.raw_lex_sum + 1.00 * bd.spatial_cred_sum +
                 scaled_lm;
        }
        double chunk_adj = 0.0;
        if (!bd.is_sentence && exact_bd.words.size() >= 2u) {
          chunk_adj = -5.5 * static_cast<double>(exact_bd.words.size() - 1u);
        }
        return bd.penalized_lex_sum + chunk_adj + scaled_lm;
      };

      const double exact_cross = score_cross_cand(exact_bd);
      double best_rescue_cross = exact_cross;
      rime::an<rime::Candidate> winning_rescue;

      for (const auto& tr : touch_rescue_head) {
        const auto bd = DecomposeCandidateLexAndSpatial(
            dict_.get(), user_dict_.get(), tr);
        if (!bd.valid || bd.worst_edit_cred < kValidSpanMinPerEditCredibility) {
          continue;
        }
        if (!exact_bd.is_sentence && bd.is_sentence) {
          continue;
        }
        const size_t diffs =
            (!exact_bd.full_code.empty() && !bd.full_code.empty())
                ? std::max<size_t>(
                      1u, PredictionService::instance().CountUntonedSyllableDiffs(
                              schema, cfg, bd.full_code, exact_bd.full_code))
                : 1u;
        const double sc = score_cross_cand(bd);
        const double req =
            exact_cross + 1.15 + 2.4 * static_cast<double>(diffs - 1u);
        if (sc > req && sc > best_rescue_cross) {
          best_rescue_cross = sc;
          winning_rescue = tr;
        } else if (!exact_bd.is_sentence && !bd.is_sentence) {
          post_phrase_backups.emplace_back(tr, bd.penalized_lex_sum);
        }
      }

      if (winning_rescue) {
        winning_rescue->set_quality(native_top_quality + 0.06);
        prepended.insert(prepended.begin(), std::move(winning_rescue));
        post_phrase_backups.clear();
      }
    } else if (!exact_bd.valid || !exact_bd.is_sentence) {
      for (const auto& tr : touch_rescue_head) {
        const auto bd = DecomposeCandidateLexAndSpatial(
            dict_.get(), user_dict_.get(), tr);
        if (bd.valid && !bd.is_sentence &&
            bd.worst_edit_cred >= kValidSpanMinPerEditCredibility) {
          post_phrase_backups.emplace_back(tr, bd.penalized_lex_sum);
        }
      }
    }
  }

  if (!post_phrase_backups.empty()) {
    if (prepended.empty() && !native_head.empty()) {
      prepended.push_back(native_head[0]);
      append_exact_with_weighted_backups(&prepended, 1u, post_phrase_backups);
    } else {
      append_exact_with_weighted_backups(&prepended, 0u, post_phrase_backups);
    }
  } else {
    append_remaining_exact_and_overflow(&prepended, 0u);
  }
  return ChainHeadAndTail(std::move(prepended), std::move(native_base),
                          max_visible_sentences,
                          /*suppress_sentences_after_non_sentence=*/true,
                          std::move(clean_tail_filter));
}

// ============================================================================
// Lm3AwareTableTranslator (Wubi / Flypy YinXing / Shape-Code Support)
// ============================================================================

Lm3AwareTableTranslator::Lm3AwareTableTranslator(const rime::Ticket& ticket)
    : rime::TableTranslator(ticket) {
#if defined(RIME_LM3_HAS_TOUCH_BRIDGE)
  if (auto* comp = rime::Registry::instance().Find(
          rime::TouchTranslatorBridge::kRegistryKey)) {
    touch_attachment_ =
        static_cast<rime::TouchTranslatorBridge*>(comp)->AttachTable(this,
                                                                     engine_);
  }
#endif
}

Lm3AwareTableTranslator::~Lm3AwareTableTranslator() = default;

rime::an<rime::Translation> Lm3AwareTableTranslator::Query(
    const rime::string& input,
    const rime::Segment& segment) {
  auto native = rime::TableTranslator::Query(input, segment);

  rime::Context* ctx = engine_ ? engine_->context() : nullptr;
  rime::Schema* schema = engine_ ? engine_->schema() : nullptr;
  rime::Config* config = schema ? schema->config() : nullptr;

  // Never intercept minor sub-translators (reverse_lookup, english, custom_phrase)
  const bool eligible_table =
      (name_space_ == "translator") && dict_ && dict_->loaded() &&
      (!ctx || !ctx->get_option("ascii_mode")) &&
      !IsSkippableLmSegment(segment);

#if defined(RIME_LM3_HAS_TOUCH_BRIDGE)
  if (touch_attachment_) {
    const rime::TableTouchRuntime rt{poet_.get(), enable_charset_filter_,
                                     enable_sentence_, max_homographs_};
    native = touch_attachment_->WrapQuery(std::move(native), input, segment, rt);
  }
#endif

  if (eligible_table) {
    const EffectiveLmConfig cfg = LmConfigManager::instance().Resolve(config);
    if (cfg.enabled && cfg.enable_grammar &&
        PredictionService::instance().IsLm3Active(cfg)) {
      native = QueryTableWithLm3(input, segment, cfg, std::move(native));
    }
  }
  return native;
}

rime::an<rime::Translation> Lm3AwareTableTranslator::QueryTableWithLm3(
    const rime::string& input,
    const rime::Segment& segment,
    const EffectiveLmConfig& cfg,
    rime::an<rime::Translation> native_base) {
  if (input.empty() || !dict_)
    return native_base;

  rime::Context* ctx = engine_ ? engine_->context() : nullptr;
  rime::Schema* schema = engine_ ? engine_->schema() : nullptr;
  int max_code_len = 0;
  if (schema && schema->config()) {
    if (!schema->config()->GetInt("speller/max_code_length", &max_code_len) ||
        max_code_len <= 0) {
      schema->config()->GetInt("translator/max_phrase_length", &max_code_len);
    }
  }
  const size_t max_fixed =
      (max_code_len > 0) ? static_cast<size_t>(max_code_len) : 4u;

  const std::string preceding_cleaned =
      PredictionService::instance().ResolvePrecedingContextForCompose(
          ctx, segment.start);
  const bool traditional =
      PredictionService::instance().DetectTraditional(ctx, preceding_cleaned);

  // 1. Fixed Shape / YinXing Muscle-Memory Guard:
  //    For <= 4-code inputs (e.g. Flypy YinXing `auto_select_pattern: ^\w{4}$`, Wubi 86),
  //    NEVER displace the #1 primary exact table entry! Only rerank #2..K homographs so
  //    4-code blind typing stays 100% deterministic!
  if (input.size() <= max_fixed) {
    if (!native_base || native_base->exhausted() || preceding_cleaned.empty())
      return native_base;

    auto top1 = native_base->Peek();
    if (!top1)
      return native_base;
    auto g_top1 = rime::Candidate::GetGenuineCandidate(top1);
    const std::string& t_top1 = g_top1 ? g_top1->type() : top1->type();
    const size_t full_end = segment.start + input.size();
    if (top1->start() != segment.start || top1->end() != full_end ||
        t_top1 == "completion") {
      return native_base;
    }

    // Preserve #1 verbatim!
    std::vector<rime::an<rime::Candidate>> ordered;
    ordered.push_back(top1);
    native_base->Next();

    // Collect #2..8 exact-span homographs for contextual LM3 reranking
    std::vector<rime::an<rime::Candidate>> homographs;
    while (!native_base->exhausted() && homographs.size() < 7) {
      auto next = native_base->Peek();
      if (!next || next->start() != top1->start() || next->end() != top1->end()) {
        break;
      }
      auto g_next = rime::Candidate::GetGenuineCandidate(next);
      const std::string& t_next = g_next ? g_next->type() : next->type();
      if (t_next != "table") {
        break;
      }
      homographs.push_back(next);
      native_base->Next();
    }

    if (homographs.size() >= 2) {
      const bool dict_weighted =
          PredictionService::instance().ProbeDictionaryWeighted(
              schema, schema ? schema->config() : nullptr, cfg);
      std::vector<std::pair<double, rime::an<rime::Candidate>>> scored;
      scored.reserve(homographs.size());
      for (size_t hi = 0; hi < homographs.size(); ++hi) {
        auto& hc = homographs[hi];
        auto g_hc = rime::Candidate::GetGenuineCandidate(hc);
        auto ph_hc = rime::As<rime::Phrase>(g_hc);
        const double w_base =
            (ph_hc && dict_weighted) ? ph_hc->weight() : (-0.15 * static_cast<double>(hi));
        const double sc = PredictionService::instance().ScoreRerankWord(
            cfg, schema, schema ? schema->config() : nullptr,
            preceding_cleaned, hc->text(), traditional);
        const double tot = w_base + static_cast<double>(cfg.rerank_scale) * sc;
        scored.emplace_back(tot, std::move(hc));
      }
      std::stable_sort(scored.begin(), scored.end(),
                       [](const auto& a, const auto& b) { return a.first > b.first; });
      for (auto& p : scored) {
        ordered.push_back(std::move(p.second));
      }
    } else {
      for (auto& hc : homographs) ordered.push_back(std::move(hc));
    }

    return rime::New<PrependDedupTranslation>(std::move(ordered),
                                              std::move(native_base));
  }

  // 2. Continuous Full-Sentence Table Typing (> 4 codes with enable_sentence_):
  //    Build code-span WordGraph and decode with Bidirectional Span-Pool Lookahead + Tree-Attention!
  if (!enable_sentence_)
    return native_base;

  const bool enable_user =
      user_dict_ && user_dict_->loaded() && !IsUserDictDisabledFor(input);

  std::map<int, std::map<int, rime::DictEntryList>> graph;
  std::unordered_set<size_t> reachable{0};
  const size_t n = input.size();
  for (size_t s_pos = 0; s_pos < n; ++s_pos) {
    if (reachable.find(s_pos) == reachable.end())
      continue;
    std::string_view sub(input.data() + s_pos, n - s_pos);
    std::vector<rime::Prism::Match> matches;
    dict_->prism()->CommonPrefixSearch(std::string(sub), &matches);
    for (const auto& m : matches) {
      if (m.length == 0) continue;
      size_t end_pos = s_pos + m.length;
      while (end_pos < n && delimiters_.find(input[end_pos]) != std::string::npos) {
        ++end_pos;
      }
      auto& list = graph[static_cast<int>(s_pos)][static_cast<int>(end_pos)];
      const std::string code_piece(sub.substr(0, m.length));
      if (enable_user) {
        rime::UserDictEntryIterator udit;
        user_dict_->LookupWords(&udit, code_piece, /*predictive=*/false, 4);
        while (!udit.exhausted() && list.size() < 4) {
          if (auto uent = udit.Peek()) {
            auto adjusted = rime::New<rime::DictEntry>(*uent);
            adjusted->weight -= kUserToTableScaleOffset;
            list.push_back(std::move(adjusted));
            reachable.insert(end_pos);
          }
          if (!udit.Next()) break;
        }
      }
      rime::DictEntryIterator dit;
      dict_->LookupWords(&dit, code_piece, /*predictive=*/false, 0, &blacklist());
      while (!dit.exhausted() && list.size() < 8) {
        auto tent = dit.Peek();
        if (tent) {
          bool dup = false;
          for (auto& ex : list) {
            if (ex && ex->text == tent->text) {
              if (tent->weight > ex->weight) {
                ex = tent;
              }
              dup = true;
              break;
            }
          }
          if (!dup) {
            list.push_back(std::move(tent));
          }
          reachable.insert(end_pos);
        }
        if (!dit.Next()) break;
      }
    }
  }

  if (reachable.find(n) == reachable.end())
    return native_base;

  double native_top_quality = initial_quality() + 1.0;
  if (native_base && !native_base->exhausted()) {
    if (auto top_c = native_base->Peek()) {
      native_top_quality = top_c->quality();
    }
  }

  const bool dict_weighted =
      PredictionService::instance().ProbeDictionaryWeighted(
          schema, schema ? schema->config() : nullptr, cfg);
  auto hyps = PredictionService::instance().DecodeLm3WordGraph(
      cfg, graph, n, preceding_cleaned, dict_weighted, traditional, /*max_hypotheses=*/4);

  std::vector<rime::an<rime::Candidate>> prepended;
  size_t emitted_sentences = 0;
  bool emitted_exact_phrase = false;
  for (const auto& hyp : hyps) {
    if (hyp.entries.empty()) continue;
    if (hyp.entries.size() == 1) {
      emitted_exact_phrase = true;
      auto e_copy = rime::New<rime::DictEntry>(*hyp.entries[0]);
      auto ph = rime::New<rime::Phrase>(
          language(), "table", segment.start, segment.start + n, e_copy);
      std::string pre = input;
      preedit_formatter_.Apply(&pre);
      ph->set_preedit(pre);
      ph->set_quality(native_top_quality + 0.05 -
                      static_cast<double>(prepended.size()) * 0.008);
      prepended.push_back(std::move(ph));
    } else {
      if (emitted_sentences >= 1u || emitted_exact_phrase) {
        continue;
      }
      ++emitted_sentences;
      auto sent = rime::New<rime::Sentence>(language());
      double w_acc = 0.0;
      for (size_t k = 0; k < hyp.entries.size(); ++k) {
        w_acc += hyp.entries[k]->weight;
        sent->Extend(*hyp.entries[k], hyp.end_positions[k], w_acc);
      }
      sent->Offset(segment.start);
      std::string pre = input;
      size_t p_off = 0;
      for (size_t wl : sent->word_lengths()) {
        if (p_off > 0 && p_off < pre.size() &&
            delimiters_.find(pre[p_off - 1]) == std::string::npos) {
          pre.insert(p_off, 1, ' ');
          ++p_off;
        }
        p_off += wl;
      }
      preedit_formatter_.Apply(&pre);
      sent->set_preedit(pre);
      sent->set_quality(native_top_quality + 0.05 -
                        static_cast<double>(prepended.size()) * 0.008);
      prepended.push_back(std::move(sent));
    }
  }

  if (prepended.empty())
    return native_base;
  return rime::New<PrependDedupTranslation>(
      std::move(prepended), std::move(native_base),
      /*max_visible_sentences=*/1u,
      /*suppress_sentences_after_exact_phrase=*/true);
}

}  // namespace rime::lm
