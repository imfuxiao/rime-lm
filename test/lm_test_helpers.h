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
#include "lm_format.h"

namespace rime::lm::test_util {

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

// Builds a valid self-contained lm.bin with deterministic non-trivial weights,
// embedded Marisa trie, and S2T/T2S char & phrase override tables.
inline bool WriteSyntheticLmBin(
    const std::filesystem::path& out_path,
    const std::vector<std::string>& extra_words = {},
    const std::vector<std::pair<std::string, float>>& bias_overrides = {}) {
  std::vector<std::string> tokens = {
      "<PAD>", "<BOS>", "<EOS>", "<UNK>",  "，",   "我",   "你",   "他",
      "今",    "天",    "气",    "真",     "好",   "中",   "国",   "文",
      "北",    "京",    "大",    "学",     "吃",   "面",   "头",   "发",
      "后",    "干",    "净",    "今天",   "天气", "中国", "中文", "北京",
      "大学",  "头发",  "后面",  "吃面",   "干净", "你好", "工作", "时间",
      "大家",  "一起",  "开心",  "故宫",   "长城", "出发", "里面", "皇后",
      "机",    "场",    "机场",  "去",     "看",   "书",   "电",   "影",
      "电影",  "是",    "个",    "好天气",
  };
  for (const auto& w : extra_words) {
    if (std::find(tokens.begin(), tokens.end(), w) == tokens.end()) {
      tokens.push_back(w);
    }
  }

  marisa::Keyset ks;
  for (const auto& t : tokens) {
    ks.push_back(t.data(), t.size());
  }
  marisa::Trie trie;
  trie.build(ks);

  std::stringstream ss;
  ss << trie;
  const std::string trie_bytes = ss.str();

  const uint32_t V = static_cast<uint32_t>(trie.size());
  const uint32_t E = kLmEmbedDim;
  const uint32_t H = kLmHiddenDim;
  const uint32_t L = kLmNumLayers;

  auto lookup_id = [&](const std::string& s) -> int {
    marisa::Agent ag;
    ag.set_query(s.data(), s.size());
    if (!trie.lookup(ag))
      return -1;
    return static_cast<int>(ag.key().id());
  };

  std::vector<uint16_t> vocab_bias(V, Fp32ToFp16(-4.5f));
  std::vector<uint16_t> unigram(V, Fp32ToFp16(-6.0f));
  const int unk_id = lookup_id("<UNK>");
  if (unk_id >= 0) {
    unigram[unk_id] = Fp32ToFp16(-12.5f);
  }
  for (const auto& kv : bias_overrides) {
    int id = lookup_id(kv.first);
    if (id >= 0) {
      vocab_bias[id] = Fp32ToFp16(kv.second);
    }
  }

  // Deterministic pseudo-random INT8 weights so DotProd/NEON/Scalar exercise
  // full range.
  uint32_t rng = 0x12345678u;
  auto next_i8 = [&]() -> int8_t {
    rng = rng * 1664525u + 1013904223u;
    int v = static_cast<int>((rng >> 24) & 0xFFu) - 128;
    if (v == -128)
      v = -127;
    return static_cast<int8_t>(v);
  };

  std::vector<int8_t> vocab_q(V * E);
  for (auto& x : vocab_q)
    x = next_i8();
  std::vector<uint16_t> vocab_s(V, Fp32ToFp16(0.004f));

  // Embedded BMP S2T / T2S tables & phrase overrides.
  std::vector<LmCharMapPair> s2t_pairs = {
      {0x53D1u /* 发 */, 0x767Cu /* 發 */},
      {0x540Eu /* 后 */, 0x5F8Cu /* 後 */},
      {0x56FDu /* 国 */, 0x570Bu /* 國 */},
      {0x5934u /* 头 */, 0x982Du /* 頭 */},
      {0x5B66u /* 学 */, 0x5B78u /* 學 */},
      {0x5E72u /* 干 */, 0x4E7Eu /* 乾 */},
      {0x6C14u /* 气 */, 0x6C23u /* 氣 */},
      {0x9762u /* 面 */, 0x9762u /* 面 */},  // skip identity below
  };
  s2t_pairs.erase(std::remove_if(s2t_pairs.begin(), s2t_pairs.end(),
                                 [](const LmCharMapPair& p) {
                                   return p.src_bmp == p.dst_bmp;
                                 }),
                  s2t_pairs.end());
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

  std::vector<uint8_t> buf(sizeof(LmModelHeader), 0u);

  Pad64(&buf);
  const uint64_t trie_off = buf.size();
  AppendBytes(&buf, trie_bytes.data(), trie_bytes.size());

  Pad64(&buf);
  const uint64_t stats_off = buf.size();
  AppendBytes(&buf, vocab_bias.data(), vocab_bias.size() * sizeof(uint16_t));
  Pad64(&buf);
  AppendBytes(&buf, unigram.data(), unigram.size() * sizeof(uint16_t));

  Pad64(&buf);
  const uint64_t vocab_off = buf.size();
  AppendBytes(&buf, vocab_q.data(), vocab_q.size());
  Pad64(&buf);
  AppendBytes(&buf, vocab_s.data(), vocab_s.size() * sizeof(uint16_t));

  Pad64(&buf);
  const uint64_t gru_off = buf.size();
  for (uint32_t l = 0; l < L; ++l) {
    const uint32_t in_d = (l == 0) ? E : H;
    const uint32_t out_d = 3 * H;
    std::vector<int8_t> wih_q(out_d * in_d);
    for (auto& x : wih_q)
      x = next_i8();
    std::vector<uint16_t> wih_s(out_d, Fp32ToFp16(0.002f));
    std::vector<float> bih(out_d, 0.01f);

    std::vector<int8_t> whh_q(out_d * H);
    for (auto& x : whh_q)
      x = next_i8();
    std::vector<uint16_t> whh_s(out_d, Fp32ToFp16(0.002f));
    std::vector<float> bhh(out_d, -0.01f);

    Pad64(&buf);
    AppendBytes(&buf, wih_q.data(), wih_q.size());
    Pad64(&buf);
    AppendBytes(&buf, wih_s.data(), wih_s.size() * sizeof(uint16_t));
    Pad64(&buf);
    AppendBytes(&buf, bih.data(), bih.size() * sizeof(float));
    Pad64(&buf);
    AppendBytes(&buf, whh_q.data(), whh_q.size());
    Pad64(&buf);
    AppendBytes(&buf, whh_s.data(), whh_s.size() * sizeof(uint16_t));
    Pad64(&buf);
    AppendBytes(&buf, bhh.data(), bhh.size() * sizeof(float));
  }

  Pad64(&buf);
  const uint64_t proj_off = buf.size();
  std::vector<int8_t> proj_q(E * H);
  for (auto& x : proj_q)
    x = next_i8();
  std::vector<uint16_t> proj_s(E, Fp32ToFp16(0.003f));
  AppendBytes(&buf, proj_q.data(), proj_q.size());
  Pad64(&buf);
  AppendBytes(&buf, proj_s.data(), proj_s.size() * sizeof(uint16_t));

  Pad64(&buf);
  const uint64_t norm_off = buf.size();
  std::vector<float> norm_w(E, 1.0f);
  AppendBytes(&buf, norm_w.data(), norm_w.size() * sizeof(float));

  Pad64(&buf);
  const uint64_t s2t_off = buf.size();
  AppendBytes(&buf, s2t_pairs.data(), s2t_pairs.size() * sizeof(LmCharMapPair));
  Pad64(&buf);
  AppendBytes(&buf, t2s_pairs.data(), t2s_pairs.size() * sizeof(LmCharMapPair));

  Pad64(&buf);
  const uint64_t phrase_off = buf.size();
  AppendBytes(&buf, s2t_phrases.data(),
              s2t_phrases.size() * sizeof(LmS2tPhraseEntry));

  Pad64(&buf);

  LmModelHeader hdr{};
  std::memcpy(hdr.magic, kLmModelMagic, sizeof(kLmModelMagic));
  hdr.version = kLmModelVersion;
  hdr.endian = kLmModelEndian;
  hdr.flags = kLmFlagSelfNormalized | kLmFlagWeightTied |
              kLmFlagPerChannelInt8 | kLmFlagHasS2tTable;
  hdr.file_crc32 = Crc32Ieee(buf.data() + sizeof(LmModelHeader),
                             buf.size() - sizeof(LmModelHeader));
  hdr.vocab_size = V;
  hdr.embed_dim = E;
  hdr.hidden_dim = H;
  hdr.num_layers = L;
  hdr.trie_offset = trie_off;
  hdr.trie_size = trie_bytes.size();
  hdr.vocab_stats_offset = stats_off;
  hdr.vocab_matrix_offset = vocab_off;
  hdr.gru_layers_offset = gru_off;
  hdr.proj_out_offset = proj_off;
  hdr.norm_offset = norm_off;
  hdr.s2t_table_offset = s2t_off;
  hdr.s2t_phrase_offset = phrase_off;
  hdr.total_file_size = buf.size();
  hdr.s2t_pair_count = static_cast<uint16_t>(s2t_pairs.size());
  hdr.t2s_pair_count = static_cast<uint16_t>(t2s_pairs.size());
  hdr.s2t_phrase_count = static_cast<uint16_t>(s2t_phrases.size());
  std::memcpy(buf.data(), &hdr, sizeof(LmModelHeader));

  std::ofstream out(out_path,
                    std::ios::out | std::ios::binary | std::ios::trunc);
  if (!out.is_open())
    return false;
  out.write(reinterpret_cast<const char*>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
  return out.good();
}

}  // namespace rime::lm::test_util

#endif  // RIME_LM_TEST_HELPERS_H_
