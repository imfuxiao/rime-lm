// Copyright RIME Developers. Distributed under the BSD License.

#include "lm_config.h"

#include <algorithm>
#include <filesystem>
#include <rime/deployer.h>
#include <rime/service.h>
#include "lm_format.h"

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace rime::lm {

namespace {

void MergeFromConfig(rime::Config* cfg, PartialYamlLmConfig* out) {
  if (!cfg || !out)
    return;
  bool b = false;
  int iv = 0;
  double dv = 0.0;
  std::string sv;

  if (cfg->GetBool("lm/enabled", &b))
    out->enabled = b;
  if (cfg->GetBool("lm/enable_predict", &b))
    out->enable_predict = b;
  if (cfg->GetBool("lm/enable_grammar", &b))
    out->enable_grammar = b;
  if (cfg->GetBool("lm/enable_reranker", &b))
    out->enable_reranker = b;
  if (cfg->GetBool("lm/auto_learn_commits", &b))
    out->auto_learn_commits = b;
  if (cfg->GetInt("lm/max_predictions", &iv))
    out->max_predictions = iv;
  if (cfg->GetInt("lm/rerank_top_k", &iv))
    out->rerank_top_k = iv;
  if (cfg->GetDouble("lm/user_weight", &dv))
    out->user_weight = dv;
  if (cfg->GetDouble("lm/dict_prefix_weight", &dv)) {
    out->dict_prefix_weight = dv;
  }
  if (cfg->GetDouble("lm/grammar_scale", &dv))
    out->grammar_scale = dv;
  if (cfg->GetDouble("lm/rerank_scale", &dv))
    out->rerank_scale = dv;
  if (cfg->GetString("lm/dict_weighted", &sv)) {
    if (sv == "true" || sv == "1") {
      out->dict_weighted = DictWeightedMode::kTrue;
    } else if (sv == "false" || sv == "0") {
      out->dict_weighted = DictWeightedMode::kFalse;
    } else if (sv == "auto") {
      out->dict_weighted = DictWeightedMode::kAuto;
    }
  } else if (cfg->GetBool("lm/dict_weighted", &b)) {
    out->dict_weighted = b ? DictWeightedMode::kTrue : DictWeightedMode::kFalse;
  }
  if (cfg->GetString("lm/dictionary", &sv))
    out->dictionary = sv;
  if (cfg->GetString("lm/model", &sv) && !sv.empty())
    out->model = sv;
  if (cfg->GetString("lm/user_db", &sv) && !sv.empty())
    out->user_db = sv;
}

uint64_t FileStatFingerprint(const rime::path& p) {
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
  uint64_t data[3] = {static_cast<uint64_t>(st.st_mtimespec.tv_sec),
                      static_cast<uint64_t>(st.st_mtimespec.tv_nsec),
                      static_cast<uint64_t>(st.st_size)};
#else
  uint64_t data[3] = {static_cast<uint64_t>(st.st_mtim.tv_sec),
                      static_cast<uint64_t>(st.st_mtim.tv_nsec),
                      static_cast<uint64_t>(st.st_size)};
#endif
  return Fnv1a64(data, sizeof(data));
#endif
}

void BuildFallbackKey(std::string* out_dir_key, uint64_t* out_fingerprint) {
  const auto& d = rime::Service::instance().deployer();
  out_dir_key->clear();
  *out_dir_key += d.user_data_dir.to_utf8_string();
  out_dir_key->push_back('|');
  *out_dir_key += d.shared_data_dir.to_utf8_string();
  out_dir_key->push_back('|');
  *out_dir_key += d.prebuilt_data_dir.to_utf8_string();
  out_dir_key->push_back('|');
  *out_dir_key += d.staging_dir.to_utf8_string();

  uint64_t fp = 14695981039346656037ULL;
  auto mix = [&](const rime::path& p) {
    uint64_t v = FileStatFingerprint(p);
    fp = Fnv1a64(&v, sizeof(v), fp);
  };
  if (!d.user_data_dir.empty()) {
    mix(d.user_data_dir / "default.yaml");
    mix(d.user_data_dir / "build" / "default.yaml");
    mix(d.user_data_dir / "user.yaml");
  }
  if (!d.shared_data_dir.empty()) {
    mix(d.shared_data_dir / "default.yaml");
  }
  if (!d.prebuilt_data_dir.empty()) {
    mix(d.prebuilt_data_dir / "default.yaml");
  }
  if (!d.staging_dir.empty()) {
    mix(d.staging_dir / "default.yaml");
  }
  *out_fingerprint = fp;
}

void LoadFallbackGlobalYamlUncached(PartialYamlLmConfig* out) {
  if (auto* cfg_comp = rime::Config::Require("config")) {
    if (rime::the<rime::Config> def_cfg{cfg_comp->Create("default")}) {
      MergeFromConfig(def_cfg.get(), out);
    }
  }
  if (auto* user_comp = rime::Config::Require("user_config")) {
    if (rime::the<rime::Config> user_cfg{user_comp->Create("user")}) {
      MergeFromConfig(user_cfg.get(), out);
    }
  }
}

uint8_t ClampPredictions(int v) {
  if (v <= 0)
    return 8;
  return static_cast<uint8_t>(std::clamp(v, 1, 32));
}

uint8_t ClampRerankTopK(int v) {
  if (v <= 0)
    return 6;
  return static_cast<uint8_t>(std::clamp(v, 2, 12));
}

}  // namespace

LmConfigManager& LmConfigManager::instance() {
  static LmConfigManager s_instance;
  return s_instance;
}

PartialYamlLmConfig LmConfigManager::GetFallbackGlobalYaml() const {
  std::string dir_key;
  uint64_t fp = 0;
  BuildFallbackKey(&dir_key, &fp);

  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (yaml_cache_.valid && yaml_cache_.dir_key == dir_key &&
        yaml_cache_.mtime_fingerprint == fp) {
      return yaml_cache_.yaml;
    }
  }

  PartialYamlLmConfig loaded;
  LoadFallbackGlobalYamlUncached(&loaded);

  {
    std::lock_guard<std::mutex> lock(mutex_);
    yaml_cache_.valid = true;
    yaml_cache_.dir_key = std::move(dir_key);
    yaml_cache_.mtime_fingerprint = fp;
    yaml_cache_.yaml = loaded;
  }
  return loaded;
}

bool LmConfigManager::ConfigureFromHost(const RimeLmRuntimeOptions* options) {
  if (!options || !RIME_STRUCT_HAS_MEMBER(*options, options->enabled)) {
    return false;
  }
  HostOverride next;
  next.active = true;
  next.enabled = (options->enabled != 0);
  if (RIME_STRUCT_HAS_MEMBER(*options, options->enable_predict)) {
    next.enable_predict = (options->enable_predict != 0);
  }
  if (RIME_STRUCT_HAS_MEMBER(*options, options->enable_grammar)) {
    next.enable_grammar = (options->enable_grammar != 0);
  }
  if (RIME_STRUCT_HAS_MEMBER(*options, options->enable_reranker)) {
    next.enable_reranker = (options->enable_reranker != 0);
  }
  if (RIME_STRUCT_HAS_MEMBER(*options, options->auto_learn_commits)) {
    next.auto_learn_commits = (options->auto_learn_commits != 0);
  }
  if (RIME_STRUCT_HAS_MEMBER(*options, options->max_predictions)) {
    next.max_predictions = options->max_predictions;
  }
  if (RIME_STRUCT_HAS_MEMBER(*options, options->rerank_top_k)) {
    next.rerank_top_k = options->rerank_top_k;
  }
  if (RIME_STRUCT_HAS_MEMBER(*options, options->user_weight)) {
    next.user_weight = options->user_weight;
  }
  if (RIME_STRUCT_HAS_MEMBER(*options, options->dict_prefix_weight)) {
    next.dict_prefix_weight = options->dict_prefix_weight;
  }
  if (RIME_STRUCT_HAS_MEMBER(*options, options->grammar_scale)) {
    next.grammar_scale = options->grammar_scale;
  }
  if (RIME_STRUCT_HAS_MEMBER(*options, options->rerank_scale)) {
    next.rerank_scale = options->rerank_scale;
  }
  if (RIME_PROVIDED(options, model_path)) {
    next.model_path = options->model_path;
  }
  if (RIME_PROVIDED(options, user_db_path)) {
    next.user_db_path = options->user_db_path;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  const int8_t host_state = next.enabled ? 1 : 0;
  host_ = std::move(next);
  yaml_cache_.valid = false;
  reset_epoch_.fetch_add(1, std::memory_order_acq_rel);
  fast_host_enabled_.store(host_state, std::memory_order_release);
  return true;
}

bool LmConfigManager::IsGloballyEnabled() const {
  const int8_t fast = fast_host_enabled_.load(std::memory_order_acquire);
  if (fast >= 0) {
    return fast != 0;
  }
  const PartialYamlLmConfig fallback = GetFallbackGlobalYaml();
  return fallback.enabled.value_or(false);
}

PartialYamlLmConfig LmConfigManager::ExtractSchemaYaml(
    rime::Config* schema_config) const {
  PartialYamlLmConfig schema_yaml;
  if (schema_config) {
    MergeFromConfig(schema_config, &schema_yaml);
  }
  return schema_yaml;
}

EffectiveLmConfig LmConfigManager::ResolveWithCachedYaml(
    const PartialYamlLmConfig& schema_yaml,
    bool has_schema_yaml) const {
  HostOverride snap;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    snap = host_;
  }

  EffectiveLmConfig eff;
  if (snap.active) {
    if (!snap.enabled) {
      // Global force OFF overrides all YAML.
      eff.enabled = false;
      eff.enable_predict = false;
      eff.enable_grammar = false;
      eff.enable_reranker = false;
      eff.auto_learn_commits = false;
      return eff;
    }

    eff.enabled = true;
    eff.enable_predict = snap.enable_predict;
    eff.enable_grammar = snap.enable_grammar;
    eff.enable_reranker = snap.enable_reranker;
    eff.auto_learn_commits = snap.auto_learn_commits;
    eff.max_predictions = ClampPredictions(snap.max_predictions);
    eff.rerank_top_k = ClampRerankTopK(snap.rerank_top_k);
    eff.user_weight = snap.user_weight >= 0.0f ? snap.user_weight : 1.5f;
    eff.dict_prefix_weight =
        snap.dict_prefix_weight >= 0.0f ? snap.dict_prefix_weight : 0.8f;
    eff.grammar_scale = snap.grammar_scale >= 0.0f ? snap.grammar_scale : 1.5f;
    eff.rerank_scale = snap.rerank_scale >= 0.0f ? snap.rerank_scale : 1.5f;
    eff.model_spec =
        snap.model_path.empty() ? "lm.bin" : snap.model_path;
    eff.user_db_spec =
        snap.user_db_path.empty() ? "user_lm.bin" : snap.user_db_path;

    // Respect per-schema explicit opt-out and schema-specific dictionary/weight
    // settings.
    if (has_schema_yaml) {
      if (schema_yaml.enabled.has_value() && !*schema_yaml.enabled) {
        eff.enabled = false;
        eff.enable_predict = false;
        eff.enable_grammar = false;
        eff.enable_reranker = false;
        eff.auto_learn_commits = false;
        return eff;
      }
      if (schema_yaml.enable_predict.has_value() &&
          !*schema_yaml.enable_predict) {
        eff.enable_predict = false;
      }
      if (schema_yaml.enable_grammar.has_value() &&
          !*schema_yaml.enable_grammar) {
        eff.enable_grammar = false;
      }
      if (schema_yaml.enable_reranker.has_value() &&
          !*schema_yaml.enable_reranker) {
        eff.enable_reranker = false;
      }
      if (schema_yaml.auto_learn_commits.has_value() &&
          !*schema_yaml.auto_learn_commits) {
        eff.auto_learn_commits = false;
      }
      if (schema_yaml.dict_weighted.has_value()) {
        eff.dict_weighted = *schema_yaml.dict_weighted;
      }
      if (schema_yaml.dictionary.has_value()) {
        eff.dictionary_override = *schema_yaml.dictionary;
      }
    }
  } else {
    PartialYamlLmConfig yaml = GetFallbackGlobalYaml();
    if (has_schema_yaml) {
      auto merge_opt = [](const auto& src, auto* dst) {
        if (src.has_value())
          *dst = src;
      };
      merge_opt(schema_yaml.enabled, &yaml.enabled);
      merge_opt(schema_yaml.enable_predict, &yaml.enable_predict);
      merge_opt(schema_yaml.enable_grammar, &yaml.enable_grammar);
      merge_opt(schema_yaml.enable_reranker, &yaml.enable_reranker);
      merge_opt(schema_yaml.auto_learn_commits, &yaml.auto_learn_commits);
      merge_opt(schema_yaml.max_predictions, &yaml.max_predictions);
      merge_opt(schema_yaml.rerank_top_k, &yaml.rerank_top_k);
      merge_opt(schema_yaml.user_weight, &yaml.user_weight);
      merge_opt(schema_yaml.dict_prefix_weight, &yaml.dict_prefix_weight);
      merge_opt(schema_yaml.grammar_scale, &yaml.grammar_scale);
      merge_opt(schema_yaml.rerank_scale, &yaml.rerank_scale);
      merge_opt(schema_yaml.dict_weighted, &yaml.dict_weighted);
      merge_opt(schema_yaml.dictionary, &yaml.dictionary);
      merge_opt(schema_yaml.model, &yaml.model);
      merge_opt(schema_yaml.user_db, &yaml.user_db);
    }
    if (!yaml.enabled.value_or(false)) {
      eff.enabled = false;
      eff.enable_predict = false;
      eff.enable_grammar = false;
      eff.enable_reranker = false;
      eff.auto_learn_commits = false;
      return eff;
    }

    eff.enabled = true;
    eff.enable_predict = yaml.enable_predict.value_or(true);
    eff.enable_grammar = yaml.enable_grammar.value_or(true);
    eff.enable_reranker = yaml.enable_reranker.value_or(true);
    eff.auto_learn_commits = yaml.auto_learn_commits.value_or(true);
    eff.max_predictions = ClampPredictions(yaml.max_predictions.value_or(8));
    eff.rerank_top_k = ClampRerankTopK(yaml.rerank_top_k.value_or(6));
    eff.user_weight =
        yaml.user_weight.has_value()
            ? std::max(0.0f, static_cast<float>(*yaml.user_weight))
            : 1.5f;
    eff.dict_prefix_weight =
        yaml.dict_prefix_weight.has_value()
            ? std::max(0.0f, static_cast<float>(*yaml.dict_prefix_weight))
            : 0.8f;
    eff.grammar_scale =
        yaml.grammar_scale.has_value()
            ? std::max(0.0f, static_cast<float>(*yaml.grammar_scale))
            : 1.5f;
    eff.rerank_scale =
        yaml.rerank_scale.has_value()
            ? std::max(0.0f, static_cast<float>(*yaml.rerank_scale))
            : 1.5f;
    if (yaml.dict_weighted.has_value()) {
      eff.dict_weighted = *yaml.dict_weighted;
    }
    if (yaml.dictionary.has_value()) {
      eff.dictionary_override = *yaml.dictionary;
    }
    if (yaml.model.has_value()) {
      eff.model_spec = *yaml.model;
    }
    if (yaml.user_db.has_value()) {
      eff.user_db_spec = *yaml.user_db;
    }
  }

  eff.resolved_model_path = ResolveModelPath(eff.model_spec);
  eff.resolved_user_db_path = ResolveUserDbPath(eff.user_db_spec);
  return eff;
}

EffectiveLmConfig LmConfigManager::Resolve(rime::Config* schema_config) const {
  if (schema_config) {
    return ResolveWithCachedYaml(ExtractSchemaYaml(schema_config), true);
  }
  return ResolveWithCachedYaml(PartialYamlLmConfig{}, false);
}

void LmConfigManager::ResetForTesting() {
  std::lock_guard<std::mutex> lock(mutex_);
  host_ = HostOverride{};
  yaml_cache_ = FallbackYamlCache{};
  reset_epoch_.fetch_add(1, std::memory_order_acq_rel);
  fast_host_enabled_.store(-1, std::memory_order_release);
}

void LmConfigManager::InvalidateYamlCacheForTesting() {
  std::lock_guard<std::mutex> lock(mutex_);
  yaml_cache_.valid = false;
}

rime::path LmConfigManager::ResolveModelPath(const std::string& spec) {
  if (spec.empty())
    return {};
  rime::path p(spec);
  if (p.is_absolute()) {
    return p;
  }
  const auto& deployer = rime::Service::instance().deployer();
  const rime::path dirs[] = {
      deployer.shared_data_dir,
      deployer.user_data_dir,
      deployer.prebuilt_data_dir,
      deployer.staging_dir,
  };
  std::error_code ec;
  for (const auto& dir : dirs) {
    if (dir.empty())
      continue;
    rime::path candidate = dir / spec;
    if (std::filesystem::is_regular_file(candidate, ec)) {
      return candidate;
    }
  }
  if (!deployer.shared_data_dir.empty()) {
    return deployer.shared_data_dir / spec;
  }
  return p;
}

rime::path LmConfigManager::ResolveUserDbPath(const std::string& spec) {
  const std::string effective_spec = spec.empty() ? "user_lm.bin" : spec;
  rime::path p(effective_spec);
  if (p.is_absolute()) {
    return p;
  }
  const auto& deployer = rime::Service::instance().deployer();
  if (!deployer.user_data_dir.empty()) {
    return deployer.user_data_dir / effective_spec;
  }
  return p;
}

}  // namespace rime::lm
