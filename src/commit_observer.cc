// Copyright RIME Developers. Distributed under the BSD License.

#include "commit_observer.h"

#include <string>
#include <string_view>
#include <vector>
#include <rime/candidate.h>
#include <rime/commit_history.h>
#include <rime/composition.h>
#include <rime/gear/translator_commons.h>
#include <rime/schema.h>
#include <rime/service.h>
#include "lm_config.h"
#include "lm_format.h"
#include "lm_text_utils.h"
#include "prediction_service.h"

namespace rime::lm {

namespace {

constexpr size_t kMaxCommitLearnChars = 32u;

bool ShouldSkipSegment(const rime::Segment& seg) {
  return seg.HasTag("reverse_lookup") || seg.HasTag("punct") ||
         seg.HasTag("raw") || seg.HasTag("thru");
}

bool ContainsSentenceBoundary(std::string_view s) {
  size_t pos = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(s, &pos, &cp)) {
    if (IsSentenceBoundaryCodepoint(cp))
      return true;
  }
  return false;
}

std::string_view RawSegmentSlice(const rime::Context* ctx,
                                 const rime::Segment& seg) {
  if (!ctx)
    return {};
  const std::string& input = ctx->input();
  if (seg.start < seg.end && seg.end <= input.size()) {
    return std::string_view(input.data() + seg.start, seg.end - seg.start);
  }
  return {};
}

void HandleCommitEvent(rime::Context* ctx, rime::Schema* schema) {
  if (!ctx)
    return;
  if (ctx->get_option("ascii_mode"))
    return;

  const EffectiveLmConfig cfg =
      LmConfigManager::instance().Resolve(schema ? schema->config() : nullptr);
  if (!cfg.enabled || !cfg.enable_predict || !cfg.auto_learn_commits) {
    return;
  }

  const auto& comp = ctx->composition();
  if (comp.empty())
    return;

  // Reject overly long commits/pastes upfront before learning any clause.
  size_t total_chars = 0;
  for (const rime::Segment& seg : comp) {
    if (ShouldSkipSegment(seg))
      continue;
    auto cand = seg.GetSelectedCandidate();
    if (!cand)
      continue;
    const std::string& surface = cand->text();
    if (surface.empty() || !HasCjkCharacter(surface))
      continue;
    total_chars += CountUtf8Codepoints(surface);
    if (total_chars > kMaxCommitLearnChars) {
      return;
    }
  }
  if (total_chars == 0)
    return;

  // Connected with boost::signals2::at_front, so commit_history() still
  // reflects the true preceding context BEFORE ConcreteEngine::OnCommit pushes
  // this commit!
  std::string clause_ctx = ctx->commit_history().empty()
                               ? std::string()
                               : ctx->commit_history().latest_text();

  std::vector<std::string> words;
  std::string full_surface;
  auto flush_clause = [&]() {
    if (!words.empty()) {
      PredictionService::instance().LearnCommitSequence(cfg, clause_ctx, words,
                                                        full_surface);
      words.clear();
      full_surface.clear();
    }
  };

  for (const rime::Segment& seg : comp) {
    auto cand = seg.GetSelectedCandidate();
    const std::string_view raw_slice = RawSegmentSlice(ctx, seg);
    const bool has_boundary =
        (cand && ContainsSentenceBoundary(cand->text())) ||
        ContainsSentenceBoundary(raw_slice);

    if (ShouldSkipSegment(seg)) {
      if (has_boundary) {
        flush_clause();
        clause_ctx.clear();
      }
      continue;
    }
    if (!cand)
      continue;

    const std::string& surface = cand->text();
    if (surface.empty() || !HasCjkCharacter(surface)) {
      if (has_boundary) {
        flush_clause();
        clause_ctx.clear();
      }
      continue;
    }

    const size_t surface_cps = CountUtf8Codepoints(surface);
    full_surface += surface;

    auto genuine = rime::Candidate::GetGenuineCandidate(cand);
    bool handled = false;
    if (auto sent = rime::As<rime::Sentence>(genuine)) {
      const auto& comps = sent->components();
      if (surface == sent->text()) {
        for (const auto& entry : comps) {
          if (IsValidChineseTargetWord(entry.text, 1, 7, 23)) {
            words.push_back(entry.text);
          }
        }
        handled = true;
      } else if (surface_cps == CountUtf8Codepoints(sent->text())) {
        // ShadowCandidate (e.g. Simplifier traditional output): align by
        // codepoint lengths.
        size_t cp_offset = 0;
        bool aligned_ok = true;
        std::vector<std::string> sliced;
        for (const auto& entry : comps) {
          const size_t comp_cps = CountUtf8Codepoints(entry.text);
          if (cp_offset + comp_cps > surface_cps) {
            aligned_ok = false;
            break;
          }
          std::string piece =
              SliceUtf8ByCodepoints(surface, cp_offset, comp_cps);
          cp_offset += comp_cps;
          if (IsValidChineseTargetWord(piece, 1, 7, 23)) {
            sliced.push_back(std::move(piece));
          }
        }
        if (aligned_ok && !sliced.empty()) {
          for (auto& s : sliced)
            words.push_back(std::move(s));
          handled = true;
        }
      }
    }

    if (!handled) {
      if (surface_cps <= 4 && IsValidChineseTargetWord(surface, 1, 7, 23)) {
        words.push_back(surface);
      } else {
        auto seg_words = PredictionService::instance().SegmentForLearning(
            schema, cfg, surface);
        for (auto& w : seg_words) {
          if (IsValidChineseTargetWord(w, 1, 7, 23)) {
            words.push_back(std::move(w));
          }
        }
      }
    }

    if (HasTrailingSentenceBoundary(surface)) {
      flush_clause();
      clause_ctx.clear();
    }
  }

  flush_clause();
}

}  // namespace

CommitObserverRegistry& CommitObserverRegistry::instance() {
  static CommitObserverRegistry s_instance;
  return s_instance;
}

void CommitObserverRegistry::CleanupDisconnectedLocked() {
  for (auto it = connections_.begin(); it != connections_.end();) {
    if (!it->second.connected()) {
      it = connections_.erase(it);
    } else {
      ++it;
    }
  }
}

void CommitObserverRegistry::EnsureAttachedForEngine(rime::Engine* engine) {
  if (!engine || !engine->context())
    return;
  rime::Context* ctx = engine->context();
  std::lock_guard<std::mutex> lock(mutex_);
  CleanupDisconnectedLocked();
  auto it = connections_.find(ctx);
  if (it != connections_.end() && it->second.connected()) {
    return;
  }
  // CRITICAL: connect(slot, boost::signals2::at_front) — position is 2nd arg!
  connections_[ctx] = ctx->commit_notifier().connect(
      [engine](rime::Context* c) {
        HandleCommitEvent(c, engine ? engine->schema() : nullptr);
      },
      boost::signals2::at_front);
}

void CommitObserverRegistry::EnsureAttachedForSession(
    rime::Context* ctx,
    RimeSessionId session_id) {
  if (!ctx || session_id == 0)
    return;
  std::lock_guard<std::mutex> lock(mutex_);
  CleanupDisconnectedLocked();
  auto it = connections_.find(ctx);
  if (it != connections_.end() && it->second.connected()) {
    return;
  }
  connections_[ctx] = ctx->commit_notifier().connect(
      [session_id](rime::Context* c) {
        auto sess = rime::Service::instance().GetSession(session_id);
        HandleCommitEvent(c, sess ? sess->schema() : nullptr);
      },
      boost::signals2::at_front);
}

void CommitObserverRegistry::DetachAll() {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto& kv : connections_) {
    kv.second.disconnect();
  }
  connections_.clear();
}

LmLearnerProcessor::LmLearnerProcessor(const rime::Ticket& ticket)
    : rime::Processor(ticket) {
  if (!engine_ || !engine_->context())
    return;
  rime::Config* cfg_ptr =
      engine_->schema() ? engine_->schema()->config() : nullptr;
  const EffectiveLmConfig cfg = LmConfigManager::instance().Resolve(cfg_ptr);
  if (cfg.enabled && cfg.enable_predict && cfg.auto_learn_commits) {
    CommitObserverRegistry::instance().EnsureAttachedForEngine(engine_);
  }
}

}  // namespace rime::lm
