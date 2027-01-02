// Copyright RIME Developers. Distributed under the BSD License.

#include "dict_prefix_recall.h"

#include <rime/dict/dictionary.h>
#include <rime/resource.h>
#include <rime/service.h>
#include <rime/ticket.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include "lm_format.h"
#include "lm_text_utils.h"

namespace rime::lm {

namespace {

constexpr size_t kMaxDictPrefixMatches = 24u;
constexpr size_t kMaxS1BucketMatches = 4u;
constexpr size_t kMaxWeightedProbeNodes = 256u;
constexpr float kUnweightedSentinelThreshold = -35.0f;

}  // namespace

bool DictPrefixRecall::ResolveDictionaryTarget(rime::Config* config,
                                               const EffectiveLmConfig& cfg,
                                               std::string* out_ns,
                                               std::string* out_dict_name) {
  if (!config || !out_ns || !out_dict_name)
    return false;
  if (!cfg.dictionary_override.empty()) {
    *out_ns = "lm";
    *out_dict_name = cfg.dictionary_override;
    return true;
  }
  std::string dict_name;
  if (config->GetString("translator/dictionary", &dict_name) &&
      !dict_name.empty()) {
    *out_ns = "translator";
    *out_dict_name = std::move(dict_name);
    return true;
  }
  if (auto translators = config->GetList("engine/translators")) {
    for (auto it = translators->begin(); it != translators->end(); ++it) {
      auto val = rime::As<rime::ConfigValue>(*it);
      if (!val)
        continue;
      const std::string& spec = val->str();
      std::string ns = "translator";
      const size_t at = spec.find('@');
      if (at != std::string::npos && at + 1 < spec.size()) {
        ns = spec.substr(at + 1);
      }
      if (config->GetString(ns + "/dictionary", &dict_name) &&
          !dict_name.empty()) {
        *out_ns = std::move(ns);
        *out_dict_name = std::move(dict_name);
        return true;
      }
    }
  }
  // Fallback for Lua-wrapped primary script translators (e.g. moran's
  // `lua_translator@*moran_express_translator` which instantiates
  // `script_translator@smart` dynamically without listing it directly under
  // `engine/translators`).
  if (config->GetString("smart/dictionary", &dict_name) && !dict_name.empty()) {
    *out_ns = "smart";
    *out_dict_name = std::move(dict_name);
    return true;
  }
  return false;
}

bool DictPrefixRecall::AcquireTable(rime::Schema* schema,
                                    const EffectiveLmConfig& cfg,
                                    rime::an<rime::Table>* out_table) {
  if (!schema || !schema->config() || !out_table)
    return false;
  std::string ns;
  std::string dict_name;
  if (!ResolveDictionaryTarget(schema->config(), cfg, &ns, &dict_name)) {
    return false;
  }

  rime::an<rime::Table> tbl;
  if (cached_schema_id_ == schema->schema_id() &&
      cached_dict_name_ == dict_name) {
    tbl = cached_table_.lock();
  }

  if (!tbl || !tbl->IsOpen()) {
    auto* dict_comp = rime::Dictionary::Require("dictionary");
    if (!dict_comp)
      return false;

    // Try DictionaryComponent::Create(Ticket(schema, ns)) first for all
    // namespaces (including "lm") so schema-defined dictionaries share
    // DictionaryComponent::table_map_ with zero duplicate mmap.
    rime::the<rime::Dictionary> dict(
        dict_comp->Create(rime::Ticket(schema, ns)));
    if (dict && (dict->loaded() || dict->Load()) && !dict->tables().empty()) {
      tbl = dict->primary_table();
      fallback_override_table_.reset();
    } else if (ns == "lm") {
      // Fallback when lm/dictionary came from global YAML rather than
      // schema->config(): load once via ResourceResolver and retain strong ref
      // until schema/dict change or TrimMemory().
      static const rime::ResourceType kTableResType = {"table", "",
                                                       ".table.bin"};
      rime::the<rime::ResourceResolver> resolver(
          rime::Service::instance().CreateDeployedResourceResolver(
              kTableResType));
      rime::path tpath = resolver ? resolver->ResolvePath(dict_name)
                                  : rime::path(dict_name + ".table.bin");
      std::error_code ec;
      if (!std::filesystem::exists(tpath, ec)) {
        tpath = rime::path(dict_name + ".table.bin");
      }
      auto direct = rime::New<rime::Table>(tpath);
      if (direct && direct->Load()) {
        fallback_override_table_ = direct;
        tbl = std::move(direct);
      }
    }

    if (!tbl || !tbl->IsOpen()) {
      return false;
    }
    cached_schema_id_ = schema->schema_id();
    cached_dict_name_ = dict_name;
    cached_table_ = tbl;
  }

  *out_table = std::move(tbl);
  return true;
}

bool DictPrefixRecall::AcquireMappedTable(rime::Schema* schema,
                                          const EffectiveLmConfig& cfg,
                                          rime::an<rime::Table>* out_table) {
  rime::an<rime::Table> tbl;
  if (!AcquireTable(schema, cfg, &tbl))
    return false;

  auto* meta = tbl->metadata();
  if (!meta || !meta->string_table || meta->string_table_size == 0) {
    return false;
  }
  const char* ptr = meta->string_table.get();
  const size_t sz = meta->string_table_size;
  if (!ptr)
    return false;

  if (ptr != mapped_ptr_ || sz != mapped_size_) {
    try {
      mapped_trie_.map(ptr, sz);
      mapped_ptr_ = ptr;
      mapped_size_ = sz;
    } catch (const std::exception&) {
      mapped_trie_.clear();
      mapped_ptr_ = nullptr;
      mapped_size_ = 0;
      return false;
    }
  }
  *out_table = std::move(tbl);
  return true;
}

std::vector<DictPrefixCandidate> DictPrefixRecall::Recall(
    rime::Schema* schema,
    const EffectiveLmConfig& cfg,
    std::string_view cleaned_context,
    bool has_neural_model) {
  std::vector<DictPrefixCandidate> results;
  if (!schema || cleaned_context.empty())
    return results;
  const CjkSuffixViews suf = ExtractCjkSuffixViews1To3(cleaned_context);
  if (suf.max_order == 0)
    return results;

  rime::an<rime::Table> table_guard;
  if (!AcquireMappedTable(schema, cfg, &table_guard)) {
    return results;
  }

  results.reserve(48);
  auto record = [&](std::string_view suffix, float score, uint8_t order) {
    for (auto& existing : results) {
      if (existing.text == suffix) {
        if (score > existing.score) {
          existing.score = score;
          existing.order = order;
        }
        return;
      }
    }
    results.push_back(DictPrefixCandidate{std::string(suffix), score, order});
  };

  // S3 and S2 bounded predictive search (<= 24 matches per order).
  for (int order = static_cast<int>(suf.max_order); order >= 2; --order) {
    const std::string_view prefix = suf.s[order - 1];
    const float base_score = (order == 3) ? 2.4f : 1.6f;
    dict_agent_.set_query(prefix.data(), prefix.size());
    size_t matched = 0;
    try {
      while (matched < kMaxDictPrefixMatches &&
             mapped_trie_.predictive_search(dict_agent_)) {
        std::string_view key(dict_agent_.key().ptr(),
                             dict_agent_.key().length());
        if (key.size() <= prefix.size())
          continue;
        std::string_view suffix = key.substr(prefix.size());
        if (!IsValidChineseTargetWord(suffix, 1, 4, 23))
          continue;
        const float score = base_score - 0.04f * static_cast<float>(matched);
        record(suffix, score, static_cast<uint8_t>(order));
        ++matched;
      }
    } catch (const std::exception&) {
      break;
    }
  }

  // S1: run in no-model fallback, or on 1-char contexts where S2/S3 don't
  // exist (PredictionService rescores every dict-only match with GRU so rare
  // UTF-8-order entries cannot hijack Top-K).
  if ((!has_neural_model || suf.max_order == 1) && suf.max_order >= 1) {
    const std::string_view s1 = suf.s[0];
    static constexpr uint8_t kCjkLeadBytes[6] = {0xE4u, 0xE5u, 0xE6u,
                                                 0xE7u, 0xE8u, 0xE9u};
    char query_buf[40];
    if (s1.size() + 1u <= sizeof(query_buf)) {
      std::memcpy(query_buf, s1.data(), s1.size());
      for (uint8_t lead : kCjkLeadBytes) {
        query_buf[s1.size()] = static_cast<char>(lead);
        dict_agent_.set_query(query_buf, s1.size() + 1u);
        size_t bucket_matched = 0;
        try {
          while (bucket_matched < kMaxS1BucketMatches &&
                 mapped_trie_.predictive_search(dict_agent_)) {
            std::string_view key(dict_agent_.key().ptr(),
                                 dict_agent_.key().length());
            if (key.size() <= s1.size())
              continue;
            std::string_view suffix = key.substr(s1.size());
            if (!IsValidChineseTargetWord(suffix, 1, 3, 23))
              continue;
            const float score =
                0.8f - 0.04f * static_cast<float>(bucket_matched);
            record(suffix, score, 1u);
            ++bucket_matched;
          }
        } catch (const std::exception&) {
          continue;
        }
      }
    }
  }

  return results;
}

std::vector<std::string> DictPrefixRecall::SegmentByFmm(
    rime::Schema* schema,
    const EffectiveLmConfig& cfg,
    std::string_view text) {
  std::vector<std::string> words;
  if (text.empty())
    return words;

  rime::an<rime::Table> table_guard;
  const bool has_trie = schema && AcquireMappedTable(schema, cfg, &table_guard);

  size_t pos = 0;
  while (pos < text.size()) {
    size_t best_len = 0;
    if (has_trie) {
      std::string_view rem = text.substr(pos);
      dict_agent_.set_query(rem.data(), rem.size());
      try {
        while (mapped_trie_.common_prefix_search(dict_agent_)) {
          const size_t len = dict_agent_.key().length();
          if (len > best_len) {
            std::string_view cand = rem.substr(0, len);
            if (IsValidChineseTargetWord(cand, 1, 7, 23)) {
              best_len = len;
            }
          }
        }
      } catch (const std::exception&) {
        best_len = 0;
      }
    }
    if (best_len > 0) {
      words.emplace_back(text.substr(pos, best_len));
      pos += best_len;
    } else {
      size_t next = pos;
      uint32_t cp = 0;
      DecodeNextUtf8(text, &next, &cp);
      if (IsCjkCodepoint(cp)) {
        words.emplace_back(text.substr(pos, next - pos));
      }
      pos = next;
    }
  }
  return words;
}

bool DictPrefixRecall::ProbeTableWeighted(const rime::Table* table) {
  if (!table || !table->IsOpen())
    return false;
  auto* meta = table->metadata();
  if (!meta || !meta->index)
    return false;
  const auto* head_index = meta->index.get();
  if (!head_index || head_index->size == 0)
    return false;

  // Collect candidate indices of HeadIndexNode with entries.size >= 2.
  std::vector<uint32_t> multi_nodes;
  multi_nodes.reserve(std::min<size_t>(head_index->size, 1024u));
  for (uint32_t i = 0; i < head_index->size; ++i) {
    if (head_index->at[i].entries.size >= 2u && head_index->at[i].entries.at) {
      multi_nodes.push_back(i);
    }
  }
  if (multi_nodes.empty())
    return false;

  const size_t sample_count =
      std::min(multi_nodes.size(), kMaxWeightedProbeNodes);
  size_t total_entries = 0;
  size_t valid_entries = 0;
  double sum_within_sq = 0.0;
  size_t dof = 0;

  std::vector<double> weights;
  for (size_t s = 0; s < sample_count; ++s) {
    const size_t pick = (sample_count == multi_nodes.size())
                            ? s
                            : (s * multi_nodes.size()) / sample_count;
    const auto& node = head_index->at[multi_nodes[pick]];
    const uint32_t n = node.entries.size;
    const auto* entries = node.entries.at.get();
    if (!entries || n < 2u)
      continue;

    weights.clear();
    weights.reserve(n);
    total_entries += n;
    for (uint32_t j = 0; j < n; ++j) {
      const float w = entries[j].weight;
      if (std::isfinite(w) && w > kUnweightedSentinelThreshold) {
        weights.push_back(static_cast<double>(w));
      }
    }
    valid_entries += weights.size();
    if (weights.size() >= 2u) {
      double mean = 0.0;
      for (double w : weights)
        mean += w;
      mean /= static_cast<double>(weights.size());
      for (double w : weights) {
        const double d = w - mean;
        sum_within_sq += d * d;
      }
      dof += (weights.size() - 1u);
    }
  }

  if (total_entries == 0 || valid_entries * 100u < total_entries * 30u ||
      dof == 0) {
    return false;
  }
  const double sigma_w = std::sqrt(sum_within_sq / static_cast<double>(dof));
  return sigma_w >= 0.5;
}

bool DictPrefixRecall::ProbeDictionaryWeighted(rime::Schema* schema,
                                               rime::Config* config,
                                               const EffectiveLmConfig& cfg) {
  if (cfg.dict_weighted == DictWeightedMode::kTrue)
    return true;
  if (cfg.dict_weighted == DictWeightedMode::kFalse)
    return false;

  rime::Config* effective_cfg =
      config ? config : (schema ? schema->config() : nullptr);
  if (!effective_cfg)
    return false;

  std::string ns;
  std::string dict_name;
  if (!ResolveDictionaryTarget(effective_cfg, cfg, &ns, &dict_name)) {
    return false;
  }

  auto it = weighted_cache_.find(dict_name);
  if (it != weighted_cache_.end()) {
    return it->second;
  }

  bool weighted = false;
  rime::an<rime::Table> table_guard;
  if (schema && AcquireMappedTable(schema, cfg, &table_guard)) {
    weighted = ProbeTableWeighted(table_guard.get());
  } else {
    static const rime::ResourceType kTableResType = {"table", "", ".table.bin"};
    rime::the<rime::ResourceResolver> resolver(
        rime::Service::instance().CreateDeployedResourceResolver(
            kTableResType));
    rime::path tpath = resolver ? resolver->ResolvePath(dict_name)
                                : rime::path(dict_name + ".table.bin");
    std::error_code ec;
    if (!std::filesystem::exists(tpath, ec)) {
      rime::path local_path(dict_name + ".table.bin");
      if (std::filesystem::exists(local_path, ec)) {
        tpath = local_path;
      }
    }
    if (std::filesystem::exists(tpath, ec)) {
      rime::Table temp_table(tpath);
      if (temp_table.Load()) {
        weighted = ProbeTableWeighted(&temp_table);
      }
    }
  }

  weighted_cache_[dict_name] = weighted;
  return weighted;
}

namespace {

std::string NormalizeUntonedSyllable(std::string_view raw) {
  // Drop auxiliary code suffix (e.g. "zhěng;xx" -> "zhěng").
  const size_t semi = raw.find(';');
  if (semi != std::string_view::npos) {
    raw = raw.substr(0, semi);
  }
  std::string out;
  out.reserve(raw.size());
  size_t pos = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(raw, &pos, &cp)) {
    if (cp >= 'A' && cp <= 'Z') {
      out.push_back(static_cast<char>(cp - 'A' + 'a'));
    } else if (cp >= 'a' && cp <= 'z') {
      out.push_back(static_cast<char>(cp));
    } else if (cp >= '0' && cp <= '9') {
      // Ignore tone digits (e.g. wanxiang 7/8/9/0 or standard 1..5).
      continue;
    } else {
      switch (cp) {
        case 0x0101u:
        case 0x00E1u:
        case 0x01CEu:
        case 0x00E0u:  // ā á ǎ à
          out.push_back('a');
          break;
        case 0x0113u:
        case 0x00E9u:
        case 0x011Bu:
        case 0x00E8u:  // ē é ě è
          out.push_back('e');
          break;
        case 0x012Bu:
        case 0x00EDu:
        case 0x01D0u:
        case 0x00ECu:  // ī í ǐ ì
          out.push_back('i');
          break;
        case 0x014Du:
        case 0x00F3u:
        case 0x01D2u:
        case 0x00F2u:  // ō ó ǒ ò
          out.push_back('o');
          break;
        case 0x016Bu:
        case 0x00FAu:
        case 0x01D4u:
        case 0x00F9u:  // ū ú ǔ ù
          out.push_back('u');
          break;
        case 0x00FCu:
        case 0x01D6u:
        case 0x01D8u:
        case 0x01DAu:
        case 0x01DCu:
          // ü ǖ ǘ ǚ ǜ
          out.push_back('v');
          break;
        case 0x0144u:
        case 0x0148u:
        case 0x01F9u:  // ń ň ǹ
          out.push_back('n');
          break;
        case 0x1E3Fu:  // ḿ
          out.push_back('m');
          break;
        default:
          // Ignore combining tone marks (U+0300..U+036F) & circled tone
          // markers.
          if ((cp >= 0x0300u && cp <= 0x036Fu) ||
              (cp >= 0x2460u && cp <= 0x2469u)) {
            continue;
          }
          break;
      }
    }
  }
  return out;
}

}  // namespace

size_t DictPrefixRecall::CountUntonedSyllableDiffs(rime::Schema* schema,
                                                   const EffectiveLmConfig& cfg,
                                                   const rime::Code& a,
                                                   const rime::Code& b) {
  if (a == b)
    return 0u;
  if (a.size() != b.size()) {
    const size_t diff =
        a.size() > b.size() ? (a.size() - b.size()) : (b.size() - a.size());
    return std::max<size_t>(1u, diff);
  }
  rime::an<rime::Table> tbl;
  if (!schema || !AcquireTable(schema, cfg, &tbl)) {
    size_t raw_diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i] != b[i])
        ++raw_diffs;
    }
    return raw_diffs;
  }
  size_t diffs = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] == b[i])
      continue;
    const std::string sa = NormalizeUntonedSyllable(tbl->GetSyllableById(a[i]));
    const std::string sb = NormalizeUntonedSyllable(tbl->GetSyllableById(b[i]));
    if (sa.empty() || sb.empty() || sa != sb) {
      ++diffs;
    }
  }
  return diffs;
}

void DictPrefixRecall::TrimMemory() {
  dict_agent_.clear();
  mapped_trie_.clear();
  mapped_ptr_ = nullptr;
  mapped_size_ = 0;
  cached_table_.reset();
  fallback_override_table_.reset();
  cached_schema_id_.clear();
  cached_dict_name_.clear();
  weighted_cache_.clear();
}

}  // namespace rime::lm
