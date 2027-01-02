// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_DICT_PREFIX_RECALL_H_
#define RIME_LM_DICT_PREFIX_RECALL_H_

#include <marisa.h>
#include <rime/common.h>
#include <rime/config.h>
#include <rime/dict/table.h>
#include <rime/schema.h>
#include <rime_api.h>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include "lm_config.h"

namespace rime::lm {

struct DictPrefixCandidate {
  std::string text;
  float score = 0.0f;
  uint8_t order = 0;
};

class RIME_DLL DictPrefixRecall {
 public:
  DictPrefixRecall() = default;
  ~DictPrefixRecall() = default;

  DictPrefixRecall(const DictPrefixRecall&) = delete;
  DictPrefixRecall& operator=(const DictPrefixRecall&) = delete;

  std::vector<DictPrefixCandidate> Recall(rime::Schema* schema,
                                          const EffectiveLmConfig& cfg,
                                          std::string_view cleaned_context,
                                          bool has_neural_model);

  std::vector<std::string> SegmentByFmm(rime::Schema* schema,
                                        const EffectiveLmConfig& cfg,
                                        std::string_view text);

  bool ProbeDictionaryWeighted(rime::Schema* schema,
                               rime::Config* config,
                               const EffectiveLmConfig& cfg);

  // Count untoned syllable differences between two Rime Code vectors ignoring
  // tone marks/digits and auxiliary-code suffixes (e.g. "zhèng" == "zhěng" ->
  // 0, while "mèng...mèng" vs "néng...néng" -> 2).
  size_t CountUntonedSyllableDiffs(rime::Schema* schema,
                                   const EffectiveLmConfig& cfg,
                                   const rime::Code& a,
                                   const rime::Code& b);

  static bool ProbeTableWeighted(const rime::Table* table);

  static bool ResolveDictionaryTarget(rime::Config* config,
                                      const EffectiveLmConfig& cfg,
                                      std::string* out_ns,
                                      std::string* out_dict_name);

  void TrimMemory();

 private:
  bool AcquireTable(rime::Schema* schema,
                    const EffectiveLmConfig& cfg,
                    rime::an<rime::Table>* out_table);

  bool AcquireMappedTable(rime::Schema* schema,
                          const EffectiveLmConfig& cfg,
                          rime::an<rime::Table>* out_table);

  std::string cached_schema_id_;
  std::string cached_dict_name_;
  rime::weak<rime::Table> cached_table_;
  rime::an<rime::Table> fallback_override_table_;
  const char* mapped_ptr_ = nullptr;
  size_t mapped_size_ = 0;
  marisa::Trie mapped_trie_;
  marisa::Agent dict_agent_;
  std::unordered_map<std::string, bool> weighted_cache_;
};

}  // namespace rime::lm

#endif  // RIME_LM_DICT_PREFIX_RECALL_H_
