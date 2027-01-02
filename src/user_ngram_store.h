// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_USER_NGRAM_STORE_H_
#define RIME_LM_USER_NGRAM_STORE_H_

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#if !defined(_WIN32)
#include <sys/types.h>
#endif
#include <rime_api.h>
#include <rime/common.h>
#include "lm_format.h"
#include "lm_predict_api.h"

namespace rime::lm {

struct UserCandidateInfo {
  std::string text;
  float habit_score = 0.0f;
  float manual_bias = 0.0f;
  bool is_pinned = false;
  bool is_blocked = false;
  uint8_t best_order = 0;
};

struct UserContextLookupResult {
  std::vector<UserCandidateInfo> candidates;
  std::vector<std::string> blocked_words;
};

class RIME_DLL UserNgramStore {
 public:
  UserNgramStore() = default;
  ~UserNgramStore();

  UserNgramStore(const UserNgramStore&) = delete;
  UserNgramStore& operator=(const UserNgramStore&) = delete;

  bool Open(const rime::path& db_path);
  void Close();
  bool IsOpen() const { return base_ != nullptr; }
  bool HasActiveEntries() const;
  const rime::path& db_path() const { return db_path_; }

  bool Flush();

  bool LearnTransition(std::string_view cleaned_context,
                       std::string_view word,
                       bool from_prediction);

  bool ApplyAction(std::string_view cleaned_context,
                   std::string_view candidate,
                   RimeLmPredictAction action);

  UserContextLookupResult LookupBackoff(std::string_view cleaned_context) const;
  bool IsGloballyBlocked(std::string_view word) const;
  float ComputeUserBigramGain(std::string_view cleaned_context,
                              std::string_view word) const;

  bool ExportTsv(const rime::path& tsv_path) const;
  bool ImportTsv(const rime::path& tsv_path);

  uint32_t global_tick() const;
  uint8_t* raw_mapping_for_testing() const { return base_; }

 private:
  bool InitHeaderUnderLock();
  void RebuildGlobalBloom();
  void SyncGlobalBloomToHeaderUnderLock();
  void AddGlobalBloom(std::string_view word);
  void AddGlobalBloomToHeaderUnderLock(std::string_view word);
  bool MayBeGloballyBlocked(std::string_view word) const;

  UserLmHeader* header() const {
    return reinterpret_cast<UserLmHeader*>(base_);
  }
  UserNgramBucket* buckets() const {
    return reinterpret_cast<UserNgramBucket*>(base_ + sizeof(UserLmHeader));
  }

  static bool ValidateSlot(const UserNgramSlot& slot);
  bool ReadSlotSnapshot(size_t bucket_idx,
                        size_t way,
                        UserNgramSlot* out) const;
  bool FindSlotSnapshot(uint8_t order,
                        std::string_view ctx,
                        UserNgramSlot* out) const;
  void RepairSlotUnderLock(UserNgramSlot* slot);
  void WriteSlotUnderLock(UserNgramSlot* dst, const UserNgramSlot& next);
  uint32_t AdvanceTickUnderLock();
  bool UpsertUnderLock(uint8_t order,
                       std::string_view ctx_text,
                       std::string_view word,
                       double delta,
                       bool increment_commit,
                       uint32_t now_tick,
                       std::optional<RimeLmPredictAction> action_override);
  bool UpdateExistingActionUnderLock(uint8_t order,
                                     std::string_view ctx_text,
                                     std::string_view word,
                                     uint32_t now_tick,
                                     RimeLmPredictAction action);
  bool ClearOverridesUnderLock(uint8_t order,
                               std::string_view ctx_text,
                               std::string_view word,
                               bool* removed_global_block);

  rime::path db_path_;
#if defined(_WIN32)
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#else
  int fd_ = -1;
  dev_t mapped_dev_ = 0;
  ino_t mapped_ino_ = 0;
#endif
  uint8_t* base_ = nullptr;
  std::array<uint64_t, 4> global_bloom_{};
};

}  // namespace rime::lm

#endif  // RIME_LM_USER_NGRAM_STORE_H_
