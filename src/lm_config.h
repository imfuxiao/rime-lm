// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_CONFIG_H_
#define RIME_LM_CONFIG_H_

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <rime_api.h>
#include <rime/common.h>
#include <rime/config.h>
#include "lm_predict_api.h"

namespace rime::lm {

enum class DictWeightedMode {
  kAuto,
  kTrue,
  kFalse,
};

struct EffectiveLmConfig {
  bool enabled = false;
  bool enable_predict = false;
  bool enable_grammar = false;
  bool enable_reranker = false;
  bool auto_learn_commits = false;

  uint8_t max_predictions = 8;
  uint8_t rerank_top_k = 6;
  float user_weight = 1.5f;
  float dict_prefix_weight = 0.8f;
  float grammar_scale = 1.0f;
  float rerank_scale = 1.0f;

  DictWeightedMode dict_weighted = DictWeightedMode::kAuto;
  std::string dictionary_override;
  std::string model_spec = "lm.bin";
  std::string user_db_spec = "user_lm.bin";

  rime::path resolved_model_path;
  rime::path resolved_user_db_path;
};

struct PartialYamlLmConfig {
  std::optional<bool> enabled;
  std::optional<bool> enable_predict;
  std::optional<bool> enable_grammar;
  std::optional<bool> enable_reranker;
  std::optional<bool> auto_learn_commits;
  std::optional<int> max_predictions;
  std::optional<int> rerank_top_k;
  std::optional<double> user_weight;
  std::optional<double> dict_prefix_weight;
  std::optional<double> grammar_scale;
  std::optional<double> rerank_scale;
  std::optional<DictWeightedMode> dict_weighted;
  std::optional<std::string> dictionary;
  std::optional<std::string> model;
  std::optional<std::string> user_db;
};

class RIME_DLL LmConfigManager {
 public:
  static LmConfigManager& instance();

  bool ConfigureFromHost(const RimeLmRuntimeOptions* options);
  bool IsGloballyEnabled() const;
  EffectiveLmConfig Resolve(rime::Config* schema_config) const;

  void ResetForTesting();
  void InvalidateYamlCacheForTesting();

  static rime::path ResolveModelPath(const std::string& spec);
  static rime::path ResolveUserDbPath(const std::string& spec);

 private:
  LmConfigManager() = default;

  PartialYamlLmConfig GetFallbackGlobalYaml() const;

  struct HostOverride {
    bool active = false;
    bool enabled = false;
    bool enable_predict = true;
    bool enable_grammar = true;
    bool enable_reranker = true;
    bool auto_learn_commits = false;
    uint8_t max_predictions = 0;
    uint8_t rerank_top_k = 0;
    float user_weight = -1.0f;
    float dict_prefix_weight = -1.0f;
    float grammar_scale = -1.0f;
    float rerank_scale = -1.0f;
    std::string model_path;
    std::string user_db_path;
  };

  struct FallbackYamlCache {
    bool valid = false;
    std::string dir_key;
    uint64_t mtime_fingerprint = 0;
    PartialYamlLmConfig yaml;
  };

  mutable std::mutex mutex_;
  HostOverride host_;
  mutable FallbackYamlCache yaml_cache_;
};

}  // namespace rime::lm

#endif  // RIME_LM_CONFIG_H_
