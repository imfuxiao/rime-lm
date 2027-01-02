// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_TEST_HELPERS_H_
#define RIME_LM_TEST_HELPERS_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <marisa.h>
#include <rime/dict/vocabulary.h>
#include "lm3_format.h"
#include "lm_format.h"

namespace rime::lm::test_util {

inline bool AddTestVocabEntry(rime::Vocabulary* vocabulary,
                              std::string_view text,
                              const std::vector<rime::SyllableId>& code,
                              double weight = 0.0) {
  return vocabulary &&
         vocabulary->AddEntry(text, code.data(), code.size(), weight);
}

inline void SortTestVocabulary(rime::Vocabulary* vocabulary,
                               bool sort_by_weight = true) {
  if (!vocabulary)
    return;
  std::stable_sort(
      vocabulary->entries.begin(), vocabulary->entries.end(),
      [&, sort_by_weight](const rime::Vocabulary::Entry& a,
                          const rime::Vocabulary::Entry& b) {
        const rime::SyllableId* a_code = vocabulary->code_of(a);
        const rime::SyllableId* b_code = vocabulary->code_of(b);
        const size_t a_prefix =
            std::min<size_t>(a.code_length, rime::Code::kIndexCodeMaxLength);
        const size_t b_prefix =
            std::min<size_t>(b.code_length, rime::Code::kIndexCodeMaxLength);
        if (std::lexicographical_compare(a_code, a_code + a_prefix, b_code,
                                         b_code + b_prefix)) {
          return true;
        }
        if (std::lexicographical_compare(b_code, b_code + b_prefix, a_code,
                                         a_code + a_prefix)) {
          return false;
        }
        const bool a_exact = a.code_length == a_prefix;
        const bool b_exact = b.code_length == b_prefix;
        if (a_exact != b_exact) {
          return a_exact;
        }
        if (sort_by_weight && a.weight != b.weight) {
          return a.weight > b.weight;
        }
        return false;
      });
}

inline void Pad64(std::vector<uint8_t>* buf) {
  const size_t rem = buf->size() & 63u;
  if (rem != 0) {
    buf->insert(buf->end(), 64u - rem, 0u);
  }
}

inline void AppendBytes(std::vector<uint8_t>* buf, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  buf->insert(buf->end(), b, b + n);
}

// Builds a valid self-contained pure-neural RIMELM03 `lm.bin` with deterministic
// weights, embedded Marisa trie, and S2T/T2S char & phrase override tables.
inline bool WriteSyntheticLmBinFull(
    const std::filesystem::path& out_path,
    const std::vector<std::string>& extra_words = {},
    const std::vector<std::pair<std::string, float>>& bias_overrides = {},
    const std::vector<std::pair<std::string, float>>& unigram_overrides = {},
    const std::vector<std::pair<std::string, std::pair<float, uint8_t>>>&
        utility_overrides = {},
    float vocab_scale = 0.0001f,
    const std::vector<std::pair<std::string, float>>& semantic_channel0 = {}) {
  std::vector<std::string> tokens = {
      "<PAD>",    "<BOS>",    "<EOS>",    "<UNK>",  "，",     "我",
      "你",       "他",       "的",       "了",     "是",     "在",
      "个",       "今",       "天",       "气",     "真",     "好",
      "中",       "国",       "文",       "北",     "京",     "大",
      "学",       "吃",       "面",       "头",     "发",     "后",
      "干",       "净",       "机",       "场",     "去",     "看",
      "书",       "电",       "影",       "今天",   "天气",   "天汽",
      "真好",     "我们",     "散步",     "中国",   "中文",   "北京",
      "大学",     "头发",     "后面",     "吃面",   "干净",   "你好",
      "工作",     "时间",     "大家",     "一起",   "开心",   "故宫",
      "长城",     "出发",     "里面",     "皇后",   "机场",   "机长",
      "电影",     "好天气",   "昨天",     "不早了", "没问题", "周末愉快",
      "不好意思", "打扰",     "一下",     "自己",   "经常",   "在梦里",
      "就像",     "想到",     "响到",     "新质",   "A股",    "大涨",
      "阿古",     "大长",
  };
  for (const auto& w : extra_words) {
    if (std::find(tokens.begin(), tokens.end(), w) == tokens.end()) {
      tokens.push_back(w);
    }
  }

  marisa::Keyset ks;
  for (const auto& t : tokens) {
    ks.push_back(t.data(), t.size(), t == "，" ? 100.0f : 1.0f);
  }
  marisa::Trie trie;
  trie.build(ks);

  std::stringstream ss;
  ss << trie;
  const std::string trie_bytes = ss.str();

  auto lookup_id = [&](const std::string& s) -> int64_t {
    marisa::Agent ag;
    ag.set_query(s.data(), s.size());
    if (!trie.lookup(ag))
      return -1;
    return static_cast<int64_t>(ag.key().id());
  };

  const uint32_t V = static_cast<uint32_t>(trie.size());
  const uint32_t E = 32u;
  const uint32_t D_ple = 16u;
  const uint32_t D = 64u;
  const uint32_t L = 4u;
  const uint32_t L1 = 2u;
  const uint32_t H_q = 4u;
  const uint32_t H_kv = 2u;
  const uint32_t kv_dim = H_kv * (D / H_q);
  const uint32_t F_sh = 64u;
  const uint32_t N_exp = 4u;
  const uint32_t F_exp = 32u;
  const uint32_t D_span = 64u;
  const uint32_t SpanL = 2u;
  const bool rank1_attn = !semantic_channel0.empty();

  uint32_t rng = 0x20261227u;
  auto next_i8 = [&]() -> int8_t {
    rng = rng * 1664525u + 1013904223u;
    int v = static_cast<int>((rng >> 24) & 0x7Fu) - 64;
    return static_cast<int8_t>(std::clamp(v, -127, 127));
  };

  std::vector<uint8_t> buf(sizeof(Lm3ModelHeader), 0u);

  auto write_f32_vec = [&](const std::vector<float>& vec) {
    Pad64(&buf);
    AppendBytes(&buf, vec.data(), vec.size() * sizeof(float));
    Pad64(&buf);
  };

  auto write_qmat_custom = [&](uint32_t rows,
                               uint32_t cols,
                               const std::vector<int8_t>& q,
                               const std::vector<uint16_t>& s) {
    Pad64(&buf);
    AppendBytes(&buf, q.data(), static_cast<size_t>(rows) * cols);
    Pad64(&buf);
    AppendBytes(&buf, s.data(), rows * sizeof(uint16_t));
    Pad64(&buf);
  };

  auto write_qmat = [&](uint32_t rows, uint32_t cols, float scale = 0.01f,
                        bool zero_fill = false, bool diag0 = false) {
    std::vector<int8_t> q(static_cast<size_t>(rows) * cols, 0);
    if (!zero_fill && !diag0) {
      for (auto& x : q) x = next_i8();
    } else if (diag0) {
      q[0] = 127;
    }
    std::vector<uint16_t> s(rows, Fp32ToFp16(zero_fill ? 0.0f : scale));
    write_qmat_custom(rows, cols, q, s);
  };

  auto write_layer = [&]() {
    write_f32_vec(std::vector<float>(D, 1.0f));
    if (rank1_attn) {
      // Uniform attention across full KV sequence + identity pass-through on channel 0!
      write_qmat(D, D, 0.0f, /*zero_fill=*/true);
      write_qmat(kv_dim, D, 0.0f, /*zero_fill=*/true);
      write_qmat(kv_dim, D, 0.02f, /*zero_fill=*/false, /*diag0=*/true);
      write_qmat(D, D, 0.02f, /*zero_fill=*/false, /*diag0=*/true);
      write_f32_vec(std::vector<float>(D, 1.0f));
      write_qmat(F_sh, D, 0.0f, /*zero_fill=*/true);
      write_qmat(F_sh, D, 0.0f, /*zero_fill=*/true);
      write_qmat(D, F_sh, 0.0f, /*zero_fill=*/true);
      write_f32_vec(std::vector<float>(N_exp * D, 0.0f));
      for (uint32_t e = 0; e < N_exp; ++e) {
        write_qmat(F_exp, D, 0.0f, /*zero_fill=*/true);
        write_qmat(F_exp, D, 0.0f, /*zero_fill=*/true);
        write_qmat(D, F_exp, 0.0f, /*zero_fill=*/true);
      }
    } else {
      write_qmat(D, D);
      write_qmat(kv_dim, D);
      write_qmat(kv_dim, D);
      write_qmat(D, D);
      write_f32_vec(std::vector<float>(D, 1.0f));
      write_qmat(F_sh, D);
      write_qmat(F_sh, D);
      write_qmat(D, F_sh);
      std::vector<float> rw(N_exp * D, 0.05f);
      for (size_t i = 0; i < rw.size(); ++i) {
        rw[i] = ((i % 4) == 0) ? 0.15f : -0.05f;
      }
      write_f32_vec(rw);
      for (uint32_t e = 0; e < N_exp; ++e) {
        write_qmat(F_exp, D);
        write_qmat(F_exp, D);
        write_qmat(D, F_exp);
      }
    }
  };

  // 1. Trie
  Pad64(&buf);
  const uint64_t trie_off = buf.size();
  const uint64_t trie_sz = trie_bytes.size();
  AppendBytes(&buf, trie_bytes.data(), trie_bytes.size());
  Pad64(&buf);

  // 2. Hot Backbone Prefix + Bidirectional Span Encoder
  const uint64_t hot_off = buf.size();
  write_qmat(D, E + D_ple, rank1_attn ? 0.05f : 0.01f, false, rank1_attn);
  for (uint32_t l = 0; l < L1; ++l)
    write_layer();
  write_f32_vec(std::vector<float>(D, 1.0f));
  write_qmat(E, D, rank1_attn ? 0.05f : 0.01f, false, rank1_attn);
  write_f32_vec(std::vector<float>(E, 1.0f));

  write_qmat(D_span, E);
  for (uint32_t sl = 0; sl < SpanL; ++sl) {
    write_f32_vec(std::vector<float>(D_span, 1.0f));
    write_qmat(D_span, D_span);
    write_qmat(D_span, D_span);
    write_qmat(D_span, D_span);
    write_qmat(D_span, D_span);
    write_f32_vec(std::vector<float>(D_span, 1.0f));
    write_qmat(2 * D_span, D_span);
    write_qmat(2 * D_span, D_span);
    write_qmat(D_span, 2 * D_span);
  }
  write_f32_vec(std::vector<float>(D_span, 1.0f));
  write_qmat(E, D_span);
  write_f32_vec(std::vector<float>(E, 1.0f));
  const uint64_t hot_bytes = buf.size() - hot_off;

  // 3. Tier-2 Backbone
  Pad64(&buf);
  const uint64_t tier2_off = buf.size();
  for (uint32_t l = L1; l < L; ++l)
    write_layer();
  write_f32_vec(std::vector<float>(D, 1.0f));
  write_qmat(E, D, rank1_attn ? 0.05f : 0.01f, false, rank1_attn);
  write_f32_vec(std::vector<float>(E, 1.0f));

  // 4. Vocab stats
  std::vector<uint16_t> v_bias(V, Fp32ToFp16(-4.5f));
  std::vector<uint16_t> v_ulogp(V, Fp32ToFp16(-6.5f));
  std::vector<uint16_t> v_util(V, Fp32ToFp16(0.0f));
  std::vector<uint8_t> v_flags(V, 0u);
  if (const int64_t unk_id = lookup_id("<UNK>"); unk_id >= 0) {
    v_ulogp[static_cast<size_t>(unk_id)] = Fp32ToFp16(-12.5f);
  }
  for (const auto& kv : bias_overrides) {
    if (const int64_t id = lookup_id(kv.first); id >= 0) {
      v_bias[static_cast<size_t>(id)] = Fp32ToFp16(kv.second);
    }
  }
  for (const auto& kv : unigram_overrides) {
    if (const int64_t id = lookup_id(kv.first); id >= 0) {
      v_ulogp[static_cast<size_t>(id)] = Fp32ToFp16(kv.second);
    }
  }
  for (const auto& kv : utility_overrides) {
    if (const int64_t id = lookup_id(kv.first); id >= 0) {
      v_util[static_cast<size_t>(id)] = Fp32ToFp16(kv.second.first);
      v_flags[static_cast<size_t>(id)] = kv.second.second;
    }
  }

  Pad64(&buf);
  const uint64_t stats_off = buf.size();
  AppendBytes(&buf, v_bias.data(), v_bias.size() * sizeof(uint16_t));
  Pad64(&buf);
  AppendBytes(&buf, v_ulogp.data(), v_ulogp.size() * sizeof(uint16_t));
  Pad64(&buf);
  AppendBytes(&buf, v_util.data(), v_util.size() * sizeof(uint16_t));
  Pad64(&buf);
  AppendBytes(&buf, v_flags.data(), v_flags.size() * sizeof(uint8_t));
  Pad64(&buf);

  // 5 & 6. Vocab & PLE matrices
  const uint64_t vocab_mat_off = buf.size();
  if (rank1_attn) {
    std::vector<int8_t> vq(static_cast<size_t>(V) * E, 0);
    std::vector<uint16_t> vs(V, Fp32ToFp16(0.0f));
    for (const auto& [w, sign] : semantic_channel0) {
      if (const int64_t id = lookup_id(w); id >= 0) {
        vq[static_cast<size_t>(id) * E + 0] = (sign >= 0.0f) ? 127 : -127;
        vs[static_cast<size_t>(id)] = Fp32ToFp16(std::fabs(sign));
      }
    }
    write_qmat_custom(V, E, vq, vs);
    const uint64_t ple_mat_off = buf.size();
    write_qmat(V, D_ple, 0.0f, /*zero_fill=*/true);
    // Store ple_mat_off via outer variable below
    (void)ple_mat_off;
  }
  const uint64_t ple_mat_off = [&]() -> uint64_t {
    if (!rank1_attn) {
      write_qmat(V, E, vocab_scale);
      const uint64_t poff = buf.size();
      write_qmat(V, D_ple, 0.015f);
      return poff;
    }
    // Already wrote V*E + scales + PLE above; compute exact offset after V*E + scales!
    uint64_t p = vocab_mat_off;
    p = (p + 63u) & ~63ULL;
    p += static_cast<uint64_t>(V) * E;
    p = (p + 63u) & ~63ULL;
    p += static_cast<uint64_t>(V) * sizeof(uint16_t);
    p = (p + 63u) & ~63ULL;
    return p;
  }();

  // 7. Embedded BMP S2T / T2S tables & phrase overrides
  std::vector<LmCharMapPair> s2t_pairs = {
      {0x53D1u /* 发 */, 0x767Cu /* 發 */},
      {0x540Eu /* 后 */, 0x5F8Cu /* 後 */},
      {0x56FDu /* 国 */, 0x570Bu /* 國 */},
      {0x5934u /* 头 */, 0x982Du /* 頭 */},
      {0x5B66u /* 学 */, 0x5B78u /* 學 */},
      {0x5E72u /* 干 */, 0x4E7Eu /* 乾 */},
      {0x6C14u /* 气 */, 0x6C23u /* 氣 */},
  };
  std::sort(s2t_pairs.begin(), s2t_pairs.end(),
            [](const LmCharMapPair& a, const LmCharMapPair& b) {
              return a.src_bmp < b.src_bmp;
            });

  std::vector<LmCharMapPair> t2s_pairs = {
      {0x4E7Eu /* 乾 */, 0x5E72u /* 干 */},
      {0x570Bu /* 國 */, 0x56FDu /* 国 */},
      {0x5B78u /* 學 */, 0x5B66u /* 学 */},
      {0x5F8Cu /* 後 */, 0x540Eu /* 后 */},
      {0x6C23u /* 氣 */, 0x6C14u /* 气 */},
      {0x767Cu /* 發 */, 0x53D1u /* 发 */},
      {0x982Du /* 頭 */, 0x5934u /* 头 */},
      {0x9AEEu /* 髮 */, 0x53D1u /* 发 */},
      {0x9EB5u /* 麵 */, 0x9762u /* 面 */},
  };
  std::sort(t2s_pairs.begin(), t2s_pairs.end(),
            [](const LmCharMapPair& a, const LmCharMapPair& b) {
              return a.src_bmp < b.src_bmp;
            });

  std::vector<LmS2tPhraseEntry> s2t_phrases = {
      {{0x5403u, 0x9762u, 0, 0}, {0x5403u, 0x9EB5u, 0, 0}},  // 吃面 -> 吃麵
      {{0x540Eu, 0x9762u, 0, 0}, {0x5F8Cu, 0x9762u, 0, 0}},  // 后面 -> 後面
      {{0x5934u, 0x53D1u, 0, 0}, {0x982Du, 0x9AEEu, 0, 0}},  // 头发 -> 頭髮
      {{0x5E72u, 0x51C0u, 0, 0}, {0x4E7Eu, 0x6DE8u, 0, 0}},  // 干净 -> 乾淨
  };
  std::sort(s2t_phrases.begin(), s2t_phrases.end(),
            [](const LmS2tPhraseEntry& a, const LmS2tPhraseEntry& b) {
              for (int i = 0; i < 4; ++i) {
                if (a.src_bmp[i] != b.src_bmp[i])
                  return a.src_bmp[i] < b.src_bmp[i];
              }
              return false;
            });

  Pad64(&buf);
  const uint64_t s2t_off = buf.size();
  const uint16_t s2t_counts[4] = {
      static_cast<uint16_t>(s2t_pairs.size()),
      static_cast<uint16_t>(t2s_pairs.size()),
      static_cast<uint16_t>(s2t_phrases.size()),
      0u,
  };
  AppendBytes(&buf, s2t_counts, sizeof(s2t_counts));
  Pad64(&buf);
  AppendBytes(&buf, s2t_pairs.data(), s2t_pairs.size() * sizeof(LmCharMapPair));
  Pad64(&buf);
  AppendBytes(&buf, t2s_pairs.data(), t2s_pairs.size() * sizeof(LmCharMapPair));
  Pad64(&buf);
  AppendBytes(&buf, s2t_phrases.data(),
              s2t_phrases.size() * sizeof(LmS2tPhraseEntry));
  Pad64(&buf);

  // 8. Ranker weights
  const uint64_t rw_off = buf.size();
  Lm3RankerWeights rw{1.35f, 0.85f, 0.42f, 0.22f, 1.85f,
                      1.60f, 1.00f, 1.25f, 1.75f, 0.14f, {}};
  AppendBytes(&buf, &rw, sizeof(rw));
  Pad64(&buf);

  Lm3ModelHeader hdr{};
  std::memcpy(hdr.magic, kLmModelMagicV3, sizeof(kLmModelMagicV3));
  hdr.version = kLmModelVersionV3;
  hdr.endian = kLmModelEndian;
  hdr.flags = kLm3FlagSelfNormalized | kLm3FlagHasS2tTable |
              kLm3FlagHasSpanLookahead | kLm3FlagHasMatFormerTier1 |
              kLm3FlagHasPleTable |
              (!utility_overrides.empty() ? kLm3FlagHasAssocUtility : 0u);
  hdr.vocab_size = V;
  hdr.embed_dim = E;
  hdr.ple_dim = D_ple;
  hdr.d_model = D;
  hdr.num_layers = L;
  hdr.tier1_layers = L1;
  hdr.n_heads = H_q;
  hdr.n_kv_heads = H_kv;
  hdr.d_ff_shared = F_sh;
  hdr.num_experts = N_exp;
  hdr.d_ff_expert = F_exp;
  hdr.d_span = D_span;
  hdr.pad_id = static_cast<uint32_t>(lookup_id("<PAD>"));
  hdr.bos_id = static_cast<uint32_t>(lookup_id("<BOS>"));
  hdr.eos_id = static_cast<uint32_t>(lookup_id("<EOS>"));
  hdr.unk_id = static_cast<uint32_t>(lookup_id("<UNK>"));
  hdr.comma_id = static_cast<uint32_t>(lookup_id("，"));
  hdr.assoc_scan_vocab_size = V;
  hdr.span_layers = SpanL;
  hdr.split_penalty = 0.35f;
  hdr.kappa_cohesion = 1.66f;
  hdr.rope_theta = 10000.0f;
  hdr.rms_eps = 1e-5f;
  hdr.trie_offset = trie_off;
  hdr.trie_size = trie_sz;
  hdr.hot_backbone_offset = hot_off;
  hdr.hot_backbone_bytes = hot_bytes;
  hdr.tier2_backbone_offset = tier2_off;
  hdr.vocab_stats_offset = stats_off;
  hdr.vocab_matrix_offset = vocab_mat_off;
  hdr.ple_matrix_offset = ple_mat_off;
  hdr.s2t_offset = s2t_off;
  hdr.ranker_weights_offset = rw_off;
  hdr.total_file_size = buf.size();
  hdr.file_crc32 = Crc32Ieee(buf.data() + sizeof(Lm3ModelHeader),
                             buf.size() - sizeof(Lm3ModelHeader));
  std::memcpy(buf.data(), &hdr, sizeof(Lm3ModelHeader));

  std::ofstream out(out_path,
                    std::ios::out | std::ios::binary | std::ios::trunc);
  if (!out.is_open())
    return false;
  out.write(reinterpret_cast<const char*>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
  return out.good();
}

inline bool WriteSyntheticLmBin(
    const std::filesystem::path& out_path,
    const std::vector<std::string>& extra_words = {},
    const std::vector<std::pair<std::string, float>>& bias_overrides = {},
    const std::vector<std::pair<std::string, float>>& unigram_overrides = {},
    float vocab_scale = 0.0001f) {
  return WriteSyntheticLmBinFull(out_path, extra_words, bias_overrides,
                                 unigram_overrides, {}, vocab_scale);
}

inline bool WriteSyntheticLmBinV2(
    const std::filesystem::path& out_path,
    const std::vector<std::string>& extra_words = {},
    const std::vector<std::pair<std::string, float>>& bias_overrides = {},
    const std::vector<std::pair<std::string, std::pair<float, uint8_t>>>&
        utility_overrides = {},
    uint32_t /*unused_embed_dim*/ = 0u,
    uint32_t /*unused_hidden_dim*/ = 0u,
    uint32_t /*unused_num_layers*/ = 0u,
    uint32_t /*unused_assoc_scan*/ = 0u,
    float vocab_scale = 0.0001f) {
  return WriteSyntheticLmBinFull(out_path, extra_words, bias_overrides, {},
                                 utility_overrides, vocab_scale);
}

}  // namespace rime::lm::test_util

#endif  // RIME_LM_TEST_HELPERS_H_
