// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_COMMIT_OBSERVER_H_
#define RIME_LM_COMMIT_OBSERVER_H_

#include <mutex>
#include <unordered_map>
#include <rime_api.h>
#include <rime/common.h>
#include <rime/context.h>
#include <rime/engine.h>
#include <rime/processor.h>
#include <rime/segmentation.h>

namespace rime::lm {

// Returns true for non-LM segments (reverse lookup, punctuation, raw/thru).
bool IsSkippableLmSegment(const rime::Segment& seg);

class RIME_DLL CommitObserverRegistry {
 public:
  static CommitObserverRegistry& instance();

  // Deduplicates per Context* and connects at_front so commit_history() still
  // holds the true preceding context before ConcreteEngine::OnCommit pushes.
  void EnsureAttachedForEngine(rime::Engine* engine);
  void EnsureAttachedForSession(rime::Context* ctx, RimeSessionId session_id);
  void EnsureComposeContextHookForEngine(rime::Engine* engine);
  void DetachAll();

 private:
  CommitObserverRegistry() = default;
  void CleanupDisconnectedLocked();

  std::mutex mutex_;
  std::unordered_map<rime::Context*, rime::connection> connections_;
  std::unordered_map<rime::Context*, rime::connection> compose_connections_;
  std::unordered_map<rime::Context*, rime::connection> select_connections_;
};

// Pure-observer lightweight processor ("lm_learner") for desktop YAML schemas.
class LmLearnerProcessor : public rime::Processor {
 public:
  explicit LmLearnerProcessor(const rime::Ticket& ticket);
  ~LmLearnerProcessor() override = default;

  rime::ProcessResult ProcessKeyEvent(const rime::KeyEvent&) override {
    return rime::kNoop;
  }
};

}  // namespace rime::lm

#endif  // RIME_LM_COMMIT_OBSERVER_H_
