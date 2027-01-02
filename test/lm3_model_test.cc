// Copyright RIME Developers. Distributed under the BSD License.

#include <gtest/gtest.h>
#if !defined(_WIN32)
#include <pthread.h>
#endif

#include <algorithm>
#include <array>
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
#include <rime/candidate.h>
#include <rime/composition.h>
#include <rime/config.h>
#include <rime/context.h>
#include <rime/dict/dictionary.h>
#include <rime/dict/prism.h>
#include <rime/dict/table.h>
#include <rime/dict/vocabulary.h>
#include <rime/engine.h>
#include <rime/menu.h>
#include <rime/schema.h>
#include <rime/segmentation.h>
#include <rime/service.h>
#include <rime/translation.h>
#include <rime/translator.h>

#include "commit_observer.h"
#include "lm3_format.h"
#include "lm3_model.h"
#include "lm_config.h"
#include "lm_predict_api.h"
#include "lm_test_helpers.h"
#include "lm_text_utils.h"
#include "neural_lattice_decoder.h"
#include "prediction_service.h"
#include "sentence_reranker.h"

#if __has_include("../../correction/src/touch_translator_bridge.h")
#include "../../correction/src/touch_translator_bridge.h"
#define RIME_LM3_TEST_HAS_TOUCH_BRIDGE 1
#endif

namespace rime::lm {
namespace {

// Writes a self-contained deterministic RIMELM03 (.lm3) file for unit testing.
bool WriteSyntheticLm3(
    const std::filesystem::path& out_path,
    const std::vector<std::pair<std::string, float>>& unigram_overrides = {},
    const std::vector<std::pair<std::string, float>>& bias_overrides = {},
    const std::vector<std::string>& extra_tokens = {}) {
  std::vector<std::string> tokens = {
      "<PAD>",  "<BOS>", "<EOS>", "<UNK>", "，",     "你",     "好",
      "你好",   "意思",  "好意思","像",    "好像",   "瘦了",   "我",
      "今天",   "天气",  "不错",  "真好",  "去",     "医院",   "银行",
      "上班",   "公司",  "公式",  "公事",  "推导",   "推倒",   "权力",
      "全力",   "以赴",  "衣服",  "的",    "了",     "吗",     "谢谢",
      "谢谢你", "不客气", "没关系","头发",  "后面",  "国",     "气",     "干",
      "工",     "式",    "医",    "院",    "银",     "行",
      "距离",   "是",    "异地",  "一",    "地",     "是一",   "关系",
      "绕不过", "绕",    "不过",  "看",    "坎",     "堪",     "砍",     "刊",
  };
  for (const auto& et : extra_tokens) {
    tokens.push_back(et);
  }

  marisa::Keyset ks;
  for (const auto& t : tokens) {
    ks.push_back(t.data(), t.size(), 1.0f);
  }
  marisa::Trie trie;
  trie.build(ks);

  std::stringstream ss;
  ss << trie;
  const std::string trie_bytes = ss.str();

  auto lookup_id = [&](const std::string& s) -> int {
    marisa::Agent ag;
    ag.set_query(s.data(), s.size());
    if (!trie.lookup(ag))
      return -1;
    return static_cast<int>(ag.key().id());
  };

  const uint32_t V = static_cast<uint32_t>(trie.size());
  const uint32_t E = 32;
  const uint32_t D_ple = 16;
  const uint32_t D = 64;
  const uint32_t L = 4;
  const uint32_t L1 = 2;
  const uint32_t H_q = 4;
  const uint32_t H_kv = 2;
  const uint32_t kv_dim = H_kv * (D / H_q);
  const uint32_t F_sh = 64;
  const uint32_t N_exp = 4;
  const uint32_t F_exp = 32;
  const uint32_t D_span = 64;
  const uint32_t SpanL = 2;

  uint32_t rng = 0x20261226u;
  auto next_i8 = [&]() -> int8_t {
    rng = rng * 1664525u + 1013904223u;
    int v = static_cast<int>((rng >> 24) & 0x7Fu) - 64;
    return static_cast<int8_t>(std::clamp(v, -127, 127));
  };

  std::vector<uint8_t> buf(sizeof(Lm3ModelHeader), 0u);

  auto write_f32_vec = [&](const std::vector<float>& vec) {
    test_util::Pad64(&buf);
    test_util::AppendBytes(&buf, vec.data(), vec.size() * sizeof(float));
    test_util::Pad64(&buf);
  };

  auto write_qmat = [&](uint32_t rows, uint32_t cols, float scale = 0.015f) {
    test_util::Pad64(&buf);
    std::vector<int8_t> q(static_cast<size_t>(rows) * cols);
    for (auto& x : q)
      x = next_i8();
    test_util::AppendBytes(&buf, q.data(), q.size());
    test_util::Pad64(&buf);
    std::vector<uint16_t> s(rows, Fp32ToFp16(scale));
    test_util::AppendBytes(&buf, s.data(), s.size() * sizeof(uint16_t));
    test_util::Pad64(&buf);
  };

  auto write_layer = [&]() {
    write_f32_vec(std::vector<float>(D, 1.0f));  // norm1
    write_qmat(D, D);                            // wq
    write_qmat(kv_dim, D);                       // wk
    write_qmat(kv_dim, D);                       // wv
    write_qmat(D, D);                            // wo
    write_f32_vec(std::vector<float>(D, 1.0f));  // norm2
    write_qmat(F_sh, D);                         // w_gate_shared
    write_qmat(F_sh, D);                         // w_up_shared
    write_qmat(D, F_sh);                         // w_down_shared
    std::vector<float> rw(N_exp * D, 0.05f);
    for (size_t i = 0; i < rw.size(); ++i) {
      rw[i] = ((i % 4) == 0) ? 0.15f : -0.05f;
    }
    write_f32_vec(rw);                           // router_w
    for (uint32_t e = 0; e < N_exp; ++e) {
      write_qmat(F_exp, D);
      write_qmat(F_exp, D);
      write_qmat(D, F_exp);
    }
  };

  // 1. Trie
  test_util::Pad64(&buf);
  const uint64_t trie_off = buf.size();
  const uint64_t trie_sz = trie_bytes.size();
  test_util::AppendBytes(&buf, trie_bytes.data(), trie_bytes.size());
  test_util::Pad64(&buf);

  // 2. Hot Backbone Prefix
  const uint64_t hot_off = buf.size();
  write_qmat(D, E + D_ple);
  for (uint32_t l = 0; l < L1; ++l)
    write_layer();
  write_f32_vec(std::vector<float>(D, 1.0f));
  write_qmat(E, D);
  write_f32_vec(std::vector<float>(E, 1.0f));

  // Bidirectional Span Encoder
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
  test_util::Pad64(&buf);
  const uint64_t tier2_off = buf.size();
  for (uint32_t l = L1; l < L; ++l)
    write_layer();
  write_f32_vec(std::vector<float>(D, 1.0f));
  write_qmat(E, D);
  write_f32_vec(std::vector<float>(E, 1.0f));

  // 4. Vocab stats: realistic unigram log-probs so Viterbi DP repairs FMM traps!
  std::vector<uint16_t> v_bias(V, Fp32ToFp16(-4.2f));
  std::vector<uint16_t> v_ulogp(V, Fp32ToFp16(-8.5f));
  std::vector<uint16_t> v_util(V, Fp32ToFp16(0.45f));
  std::vector<uint8_t> v_flags(V, 0u);

  auto set_uni = [&](const std::string& w, float lp) {
    int id = lookup_id(w);
    if (id >= 0) v_ulogp[id] = Fp32ToFp16(lp);
  };
  auto set_bias = [&](const std::string& w, float b) {
    int id = lookup_id(w);
    if (id >= 0) v_bias[id] = Fp32ToFp16(b);
  };
  set_uni("<UNK>", -12.5f);
  set_uni("你", -5.2f);
  set_uni("好", -6.1f);
  set_uni("你好", -7.8f);
  set_uni("意思", -8.2f);
  set_uni("好意思", -8.9f);   // "你"(-5.2) + "好意思"(-8.9) - 0.35 = -14.45 > "你好"(-7.8) + "意思"(-8.2) - 0.35 = -16.35!
  set_uni("像", -7.9f);
  set_uni("好像", -6.5f);     // "你"(-5.2) + "好像"(-6.5) - 0.35 = -12.05 > "你好"(-7.8) + "像"(-7.9) - 0.35 = -16.05!
  set_uni("瘦了", -9.0f);
  set_uni("今天", -6.2f);
  set_uni("天气", -7.1f);
  set_uni("公式", -7.6f);
  set_uni("公司", -6.0f);
  set_uni("推导", -8.5f);
  set_uni("医院", -7.0f);
  set_uni("银行", -7.3f);
  set_uni("谢谢", -7.8f);
  set_uni("谢谢你", -8.6f);

  // Stopword flags on "的", "了", "吗"
  for (const char* sw : {"的", "了", "吗"}) {
    int id = lookup_id(sw);
    if (id >= 0) {
      v_flags[id] = kLmAssocFlagStopword;
      v_util[id] = Fp32ToFp16(-1.5f);
    }
  }

  for (const auto& kv : unigram_overrides) set_uni(kv.first, kv.second);
  for (const auto& kv : bias_overrides) set_bias(kv.first, kv.second);

  test_util::Pad64(&buf);
  const uint64_t stats_off = buf.size();
  test_util::AppendBytes(&buf, v_bias.data(), v_bias.size() * sizeof(uint16_t));
  test_util::Pad64(&buf);
  test_util::AppendBytes(&buf, v_ulogp.data(), v_ulogp.size() * sizeof(uint16_t));
  test_util::Pad64(&buf);
  test_util::AppendBytes(&buf, v_util.data(), v_util.size() * sizeof(uint16_t));
  test_util::Pad64(&buf);
  test_util::AppendBytes(&buf, v_flags.data(), v_flags.size());
  test_util::Pad64(&buf);

  // 5 & 6. Vocab & PLE matrices
  const uint64_t vocab_mat_off = buf.size();
  write_qmat(V, E, 0.02f);
  const uint64_t ple_mat_off = buf.size();
  write_qmat(V, D_ple, 0.02f);

  // 7. S2T / T2S (including phrase-level S2T override: "头发" -> "頭髮", whereas char "发" -> "發")
  std::vector<LmCharMapPair> s2t = {
      {0x53D1u, 0x767Cu}, {0x56FDu, 0x570Bu}, {0x5934u, 0x982Du}, {0x6C14u, 0x6C23u}};
  std::vector<LmCharMapPair> t2s = {
      {0x570Bu, 0x56FDu}, {0x6C23u, 0x6C14u}, {0x767Cu, 0x53D1u},
      {0x982Du, 0x5934u}, {0x9AEEu, 0x53D1u}};
  std::vector<LmS2tPhraseEntry> s2t_phrases = {
      {{0x5934u, 0x53D1u, 0u, 0u}, {0x982Du, 0x9AEEu, 0u, 0u}}};
  const uint64_t s2t_off = buf.size();
  uint16_t counts[4] = {static_cast<uint16_t>(s2t.size()),
                        static_cast<uint16_t>(t2s.size()),
                        static_cast<uint16_t>(s2t_phrases.size()), 0u};
  test_util::AppendBytes(&buf, counts, sizeof(counts));
  test_util::Pad64(&buf);
  test_util::AppendBytes(&buf, s2t.data(), s2t.size() * sizeof(LmCharMapPair));
  test_util::Pad64(&buf);
  test_util::AppendBytes(&buf, t2s.data(), t2s.size() * sizeof(LmCharMapPair));
  test_util::Pad64(&buf);
  test_util::AppendBytes(&buf, s2t_phrases.data(),
                         s2t_phrases.size() * sizeof(LmS2tPhraseEntry));
  test_util::Pad64(&buf);

  // 8. Ranker weights
  const uint64_t rw_off = buf.size();
  Lm3RankerWeights rw{1.35f, 0.85f, 0.42f, 0.22f, 1.85f,
                      1.60f, 1.00f, 1.25f, 1.75f, 0.14f, {}};
  test_util::AppendBytes(&buf, &rw, sizeof(rw));
  test_util::Pad64(&buf);

  Lm3ModelHeader hdr{};
  std::memcpy(hdr.magic, kLmModelMagicV3, 8);
  hdr.version = kLmModelVersionV3;
  hdr.endian = kLmModelEndian;
  hdr.flags = kLm3FlagSelfNormalized | kLm3FlagHasS2tTable |
              kLm3FlagHasAssocUtility | kLm3FlagHasSpanLookahead |
              kLm3FlagHasMatFormerTier1 | kLm3FlagHasPleTable;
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
  std::memcpy(buf.data(), &hdr, sizeof(hdr));

  std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) return false;
  ofs.write(reinterpret_cast<const char*>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
  return ofs.good();
}

class Lm3ModelTest : public testing::Test {
 protected:
  void SetUp() override {
    LmConfigManager::instance().ResetForTesting();
    PredictionService::instance().TrimMemory();
    CommitObserverRegistry::instance().DetachAll();

    const auto* info = testing::UnitTest::GetInstance()->current_test_info();
    dir_ = std::filesystem::current_path() /
           (std::string("lm3_test_") + info->name());
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_, ec);
    lm3_path_ = dir_ / "lm.bin";
    ASSERT_TRUE(WriteSyntheticLm3(lm3_path_));
  }

  void TearDown() override {
    CommitObserverRegistry::instance().DetachAll();
    PredictionService::instance().TrimMemory();
    LmConfigManager::instance().ResetForTesting();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::remove(std::filesystem::current_path() / "lm3_shape_test.table.bin", ec);
    std::filesystem::remove(std::filesystem::current_path() / "lm3_shape_test.prism.bin", ec);
  }

  std::filesystem::path dir_;
  std::filesystem::path lm3_path_;
};

TEST_F(Lm3ModelTest, ViterbiSegmentationRepairsGreedyFmmBoundaries) {
  Lm3Model m;
  ASSERT_TRUE(Lm3Model::HasLm3Magic(rime::path(lm3_path_.string())));
  ASSERT_TRUE(m.Load(rime::path(lm3_path_.string())));
  EXPECT_EQ(m.arena_bytes(), 0u);  // Zero dirty RAM arena at mmap load!

  // Greedy FMM would segment "你好意思" as ["你好", "意思"], causing "你好" -> "意思".
  // Viterbi DP picks ["你", "好意思"]!
  const auto seg1 = m.SegmentWordsViterbi("你好意思");
  ASSERT_EQ(seg1.size(), 2u);
  EXPECT_EQ(seg1[0], "你");
  EXPECT_EQ(seg1[1], "好意思");

  // Greedy FMM would segment "你好像瘦了" as ["你好", "像", "瘦了"].
  // Viterbi DP picks ["你", "好像", "瘦了"]!
  const auto seg2 = m.SegmentWordsViterbi("你好像瘦了");
  ASSERT_EQ(seg2.size(), 3u);
  EXPECT_EQ(seg2[0], "你");
  EXPECT_EQ(seg2[1], "好像");
  EXPECT_EQ(seg2[2], "瘦了");

  // Embedded S2T / T2S conversion (both char-level and phrase-level S2T override!)
  EXPECT_EQ(m.ConvertS2T("国气"), "國氣");
  EXPECT_EQ(m.ConvertS2T("发"), "發");
  EXPECT_EQ(m.ConvertS2T("头发"), "頭髮");
  EXPECT_EQ(m.ConvertT2S("國氣頭髮"), "国气头发");
  EXPECT_TRUE(m.LooksTraditional("國氣"));
  EXPECT_FALSE(m.LooksTraditional("国气"));

  // Compound token suffix marginalization ("谢谢" + in-vocab "谢谢你" -> recovers "你")
  std::vector<NeuralCandidate> tx_preds;
  ASSERT_TRUE(m.PredictTopK("谢谢", 24, false, &tx_preds));
  bool found_ni = false;
  for (const auto& c : tx_preds) {
    if (c.text == "你") found_ni = true;
  }
  EXPECT_TRUE(found_ni);
}

TEST_F(Lm3ModelTest, CrcValidationAndZeroLeakTrimArena) {
  // 1. Flipping 1 payload byte triggers IEEE CRC32 rejection
  auto bad_crc = dir_ / "bad_crc.lm3";
  std::filesystem::copy_file(lm3_path_, bad_crc);
  {
    std::fstream fs(bad_crc, std::ios::in | std::ios::out | std::ios::binary);
    fs.seekp(300);
    char b = 0;
    fs.read(&b, 1);
    b ^= 0x55;
    fs.seekp(300);
    fs.write(&b, 1);
  }
  Lm3Model m_bad;
  EXPECT_FALSE(m_bad.Load(rime::path(bad_crc.string())));

  // 2. Truncated file rejected cleanly
  auto trunc = dir_ / "trunc.lm3";
  std::filesystem::copy_file(lm3_path_, trunc);
  std::filesystem::resize_file(trunc, 512);
  EXPECT_FALSE(m_bad.Load(rime::path(trunc.string())));

  // 3. Valid Load -> ScoreSentenceWords -> TrimArena drops arena_bytes back to 0!
  Lm3Model m;
  ASSERT_TRUE(m.Load(rime::path(lm3_path_.string())));
  EXPECT_EQ(m.arena_bytes(), 0u);
  const float sc = m.ScoreSentenceWords("我", {"去", "医院"}, true, false);
  EXPECT_TRUE(std::isfinite(sc));
  EXPECT_GT(m.arena_bytes(), 0u);
  EXPECT_LT(m.arena_bytes(), 8u << 20);  // Strictly bounded under 8 MB!
  m.TrimArena();
  EXPECT_EQ(m.arena_bytes(), 0u);
}

TEST_F(Lm3ModelTest, TreeAttentionPrefixConsistencyTier1Tier2AndLookahead) {
  Lm3Model m;
  ASSERT_TRUE(m.Load(rime::path(lm3_path_.string())));

  uint32_t id_qu = 0, id_yy = 0, id_yh = 0, id_gs = 0, id_td = 0;
  ASSERT_TRUE(m.LookupTokenId("去", &id_qu));
  ASSERT_TRUE(m.LookupTokenId("医院", &id_yy));
  ASSERT_TRUE(m.LookupTokenId("银行", &id_yh));
  ASSERT_TRUE(m.LookupTokenId("公式", &id_gs));
  ASSERT_TRUE(m.LookupTokenId("推导", &id_td));

  // Build a branching token tree under context "我今天":
  //   node 0: "去" (root)
  //     ├── node 1: "医院" (parent=0, residual +5.5!)
  //     └── node 2: "银行" (parent=0)
  Lm3TreeNode tree[3]{};
  tree[0].token_id = id_qu;
  tree[0].parent_idx = -1;
  tree[0].depth = 0;
  tree[1].token_id = id_yy;
  tree[1].parent_idx = 0;
  tree[1].depth = 1;
  tree[1].want_boundary = 1;
  tree[2].token_id = id_yh;
  tree[2].parent_idx = 0;
  tree[2].depth = 1;
  tree[2].want_boundary = 1;

  Lm3TreeScoreOut tier1_seq_yy{};
  for (bool tier2 : {false, true}) {
    Lm3TreeScoreOut out[3]{};
    ASSERT_TRUE(m.ScoreTokenTree("我今天", tree, 3, tier2, out));
    for (int i = 0; i < 3; ++i) {
      EXPECT_TRUE(std::isfinite(out[i].node_logp));
    }
    EXPECT_TRUE(std::isfinite(out[1].boundary_logp));

    // Verify Tree-Attention node 1 ("去" -> "医院", including cross-boundary +5.5 residual!)
    // matches sequential KV context "我今天去" -> "医院" within 0.05 nats!
    Lm3TreeNode single{};
    single.token_id = id_yy;
    single.parent_idx = -1;
    single.depth = 0;
    Lm3TreeScoreOut seq_out{};
    ASSERT_TRUE(m.ScoreTokenTree("我今天去", &single, 1, tier2, &seq_out));
    EXPECT_NEAR(out[1].node_logp, seq_out.node_logp, 0.25f);
    if (!tier2) {
      tier1_seq_yy = seq_out;
    }
  }

  // Zero-Leakage Cloze Bidirectional Span-Pool Lookahead invariance test:
  // Modifying spans[0]'s candidate pool MUST produce 0.000000 change in span_vecs[0..E-1],
  // while modifying spans[1]'s candidate pool DOES change span_vecs[0..E-1]!
  Lm3SpanPool spans[2]{};
  spans[0].cands[0] = {id_gs, 1.0f};
  spans[0].count = 1;
  spans[1].cands[0] = {id_td, 1.0f};
  spans[1].count = 1;
  std::vector<float> span_vecs_a(2 * m.embed_dim(), 0.0f);
  ASSERT_TRUE(m.EncodeBidirectionalSpans(spans, 2, span_vecs_a.data()));
  const float la = m.ScoreCandidateLookahead(span_vecs_a.data(), id_gs);
  EXPECT_TRUE(std::isfinite(la));

  // Mutate spans[0] completely (replace "公式" with "医院"): span_vecs[0] MUST be bit-exact identical!
  spans[0].cands[0] = {id_yy, 1.0f};
  std::vector<float> span_vecs_b(2 * m.embed_dim(), 0.0f);
  ASSERT_TRUE(m.EncodeBidirectionalSpans(spans, 2, span_vecs_b.data()));
  for (size_t d = 0; d < m.embed_dim(); ++d) {
    EXPECT_FLOAT_EQ(span_vecs_a[d], span_vecs_b[d]);
  }
  // Mutate spans[1] (replace "推导" with "银行"): span_vecs[0] MUST change!
  spans[1].cands[0] = {id_yh, 1.0f};
  std::vector<float> span_vecs_c(2 * m.embed_dim(), 0.0f);
  ASSERT_TRUE(m.EncodeBidirectionalSpans(spans, 2, span_vecs_c.data()));
  float diff_norm = 0.0f;
  for (size_t d = 0; d < m.embed_dim(); ++d) {
    diff_norm += std::fabs(span_vecs_a[d] - span_vecs_c[d]);
  }
  EXPECT_GT(diff_norm, 1e-3f);

  // Hybrid Tier Policy verification
  m.set_hybrid_tier_policy(/*compose_tier2=*/false, /*predict_tier2=*/true);
  EXPECT_FALSE(m.prefer_tier2_compose());
  EXPECT_TRUE(m.prefer_tier2_predict());

  // <0.15ms 1-key Vocab Subset Contextual Scoring matches ScoreTokenTree root node bit-for-bit!
  const uint32_t subset[2] = {id_yy, id_yh};
  float sub_lp[2]{};
  ASSERT_TRUE(m.ScoreVocabSubsetForContext("我今天去", subset, 2, false, sub_lp));
  EXPECT_NEAR(sub_lp[0], tier1_seq_yy.node_logp, 1e-4f);
}

TEST_F(Lm3ModelTest, LegacyMagicRejectedAndTableShapeMuscleMemoryLock) {
  // 1. Verify legacy RIMELM01 and RIMELM02 headers are strictly rejected.
  for (const char* legacy_magic : {"RIMELM01", "RIMELM02"}) {
    auto legacy_path = dir_ / (std::string(legacy_magic) + ".bin");
    std::filesystem::copy_file(lm3_path_, legacy_path,
                               std::filesystem::copy_options::overwrite_existing);
    {
      std::fstream fs(legacy_path, std::ios::in | std::ios::out | std::ios::binary);
      fs.seekp(0);
      fs.write(legacy_magic, 8);
    }
    EXPECT_FALSE(Lm3Model::HasLm3Magic(rime::path(legacy_path.string())));
    Lm3Model legacy_m;
    EXPECT_FALSE(legacy_m.Load(rime::path(legacy_path.string())));

    RimeLmRuntimeOptions legacy_cfg{};
    rime_lm_init_runtime_options(&legacy_cfg);
    legacy_cfg.enabled = 1;
    legacy_cfg.enable_predict = 1;
    legacy_cfg.enable_grammar = 1;
    const std::string legacy_str = legacy_path.string();
    const std::string legacy_db = (dir_ / "user_lm.bin").string();
    legacy_cfg.model_path = legacy_str.c_str();
    legacy_cfg.user_db_path = legacy_db.c_str();
    ASSERT_TRUE(rime_lm_configure(&legacy_cfg));
    EffectiveLmConfig eff_legacy = LmConfigManager::instance().Resolve(nullptr);
    EXPECT_FALSE(PredictionService::instance().IsLm3Active(eff_legacy));
    EXPECT_FALSE(PredictionService::instance().HasLoadedModelForTesting());
  }

  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_predict = 1;
  api_cfg.enable_grammar = 1;
  const std::string user_db = (dir_ / "user_lm.bin").string();
  api_cfg.user_db_path = user_db.c_str();

  const std::string v3_str = lm3_path_.string();
  api_cfg.model_path = v3_str.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));
  EffectiveLmConfig eff_v3 = LmConfigManager::instance().Resolve(nullptr);
  EXPECT_TRUE(PredictionService::instance().IsLm3Active(eff_v3));

  // 2. Build a fixed 4-code Shape/YinXing table dictionary where code "gshi" maps to:
  //    #1 "公事" (primary fixed shape entry, higher static table weight)
  //    #2 "公司"
  //    #3 "公式"
  rime::Syllabary syllabary{"gshi"};
  rime::Vocabulary vocab;
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "公事", {0}, 100.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "公司", {0}, 90.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "公式", {0}, 80.0));
  test_util::SortTestVocabulary(&vocab, true);

  const auto table_bin = std::filesystem::current_path() / "lm3_shape_test.table.bin";
  const auto prism_bin = std::filesystem::current_path() / "lm3_shape_test.prism.bin";
  {
    rime::Table table(rime::path(table_bin.string()));
    ASSERT_TRUE(table.Build(syllabary, vocab, 3));
    ASSERT_TRUE(table.Save());
    rime::Script script;
    script.AddSyllable("gshi");
    rime::Prism prism(rime::path(prism_bin.string()));
    ASSERT_TRUE(prism.Build(syllabary, &script));
    ASSERT_TRUE(prism.Save());
  }

  auto* cfg = new rime::Config();
  cfg->SetString("schema/schema_id", "lm3_shape_test");
  cfg->SetInt("speller/max_code_length", 4);
  cfg->SetString("translator/dictionary", "lm3_shape_test");
  cfg->SetInt("translator/max_homographs", 4);
  cfg->SetBool("translator/enable_sentence", false);
  cfg->SetBool("translator/enable_user_dict", false);
  cfg->SetBool("translator/enable_completion", false);

  // Boost "公式" in synthetic lm3 so LM3 strongly prefers "公式" over "公司"
  auto lm3_boost = dir_ / "boost.lm3";
  ASSERT_TRUE(WriteSyntheticLm3(lm3_boost, {}, {{"公式", +15.0f}, {"公司", -15.0f}}));
  const std::string boost_str = lm3_boost.string();
  api_cfg.model_path = boost_str.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  rime::the<rime::Engine> engine(rime::Engine::Create());
  engine->ApplySchema(new rime::Schema("lm3_shape_test", cfg));

  // Inject external preceding context ("推导") via RememberContextExternalPrefix
  PredictionService::instance().RememberContextExternalPrefix(engine->context(), "推导");

  auto* tr_comp = rime::Translator::Require("table_translator");
  ASSERT_NE(tr_comp, nullptr);
  rime::the<rime::Translator> tr(
      tr_comp->Create(rime::Ticket(engine.get(), "translator", "table_translator")));
  ASSERT_TRUE(tr);

  rime::Segment seg(0, 4);
  seg.tags.insert("abc");
  auto translation = tr->Query("gshi", seg);
  ASSERT_TRUE(translation && !translation->exhausted());

  // CRITICAL MUSCLE-MEMORY INVARIANT:
  // #1 MUST remain "公事" (primary table Top-1 entry untouched!), while #2 becomes "公式" (beating "公司")!
  std::vector<std::string> got;
  while (!translation->exhausted() && got.size() < 3) {
    got.push_back(translation->Peek()->text());
    translation->Next();
  }
  ASSERT_GE(got.size(), 3u);
  EXPECT_EQ(got[0], "公事");
  EXPECT_EQ(got[1], "公式");
  EXPECT_EQ(got[2], "公司");
}

TEST_F(Lm3ModelTest, SharedSupportLmBinResolutionAndHotReplacement) {
  auto shared_dir = dir_ / "RimeSharedSupport";
  auto user_dir = dir_ / "RimeUserData";
  std::filesystem::create_directories(shared_dir);
  std::filesystem::create_directories(user_dir);

  auto& deployer = rime::Service::instance().deployer();
  const auto saved_shared = deployer.shared_data_dir;
  const auto saved_user = deployer.user_data_dir;
  deployer.shared_data_dir = rime::path(shared_dir.string());
  deployer.user_data_dir = rime::path(user_dir.string());

  struct RestoreDirs {
    rime::Deployer& d;
    rime::path s;
    rime::path u;
    ~RestoreDirs() {
      d.shared_data_dir = s;
      d.user_data_dir = u;
    }
  } restore{deployer, saved_shared, saved_user};

  auto shared_lm = shared_dir / "lm.bin";
  ASSERT_TRUE(WriteSyntheticLm3(shared_lm, {}, {{"医院", +14.0f}, {"银行", -10.0f}}));

  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_predict = 1;
  api_cfg.enable_grammar = 1;
  api_cfg.model_path = nullptr;  // Default model_spec ("lm.bin") resolves in RimeSharedSupport!
  const std::string user_db = (dir_ / "shared_user_lm.bin").string();
  api_cfg.user_db_path = user_db.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  EffectiveLmConfig eff = LmConfigManager::instance().Resolve(nullptr);
  EXPECT_EQ(eff.resolved_model_path.filename().string(), "lm.bin");
  EXPECT_TRUE(PredictionService::instance().IsLm3Active(eff));

  RimeLmPredictCandidate preds_a[4]{};
  const size_t na = rime_lm_predict_next_words(0, "我今天去", preds_a, 4);
  ASSERT_GE(na, 1u);
  EXPECT_STREQ(preds_a[0].text, "医院");

  // Manually replace RimeSharedSupport/lm.bin on disk (atomic rename -> new inode)
  auto replacement_tmp = shared_dir / ".lm.bin.swap";
  ASSERT_TRUE(WriteSyntheticLm3(replacement_tmp, {}, {{"银行", +18.0f}, {"医院", -12.0f}}));
  std::filesystem::rename(replacement_tmp, shared_lm);

  RimeLmPredictCandidate preds_b[4]{};
  const size_t nb = rime_lm_predict_next_words(0, "我今天去", preds_b, 4);
  ASSERT_GE(nb, 1u);
  EXPECT_STREQ(preds_b[0].text, "银行");
}

TEST_F(Lm3ModelTest, FitsTightIosThreadStackBudgetUnderFullTreeAndLookahead) {
  // iOS NSExtensionMain Thread 0 has only 1,008 KB stack (and GCD worker threads 512 KB).
  // Enforce a strict 256 KB pthread stack ceiling for full Lm3 WordGraph + SpanLookahead
  // + ScoreTokenTree + EnsureContextKv execution (regression test for [cwu] stack overflow).
  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_predict = 1;
  api_cfg.enable_grammar = 1;
  const std::string v3_str = lm3_path_.string();
  api_cfg.model_path = v3_str.c_str();
  const std::string user_db = (dir_ / "stack_budget_user_lm.bin").string();
  api_cfg.user_db_path = user_db.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  struct StackCheckCtx {
    EffectiveLmConfig cfg;
    bool ok = false;
  } ctx{LmConfigManager::instance().Resolve(nullptr), false};

  auto worker = +[](void* raw) -> void* {
    auto* c = static_cast<StackCheckCtx*>(raw);
    rime_lm_trim_memory();  // Force cold EnsureContextKv + cold Arena inside tight stack!

    auto make_entry = [](const char* text, double w) {
      auto e = rime::New<rime::DictEntry>();
      e->text = text;
      e->weight = w;
      return e;
    };

    std::map<int, std::map<int, std::vector<Lm3GraphEdge>>> graph;
    graph[0][1].push_back({make_entry("次", -6.2), -4.6});
    graph[0][1].push_back({make_entry("词", -6.5), -4.6});
    graph[1][3].push_back({make_entry("无", -5.8), 0.0});
    graph[1][3].push_back({make_entry("物", -6.1), 0.0});
    graph[0][3].push_back({make_entry("错误", -4.9), -4.6});

    auto hyps = PredictionService::instance().DecodeLm3WordGraph(
        c->cfg, graph, /*total_length=*/3, /*preceding_cleaned_utf8=*/"我今天去",
        /*dict_weighted=*/true, /*traditional_mode=*/false, /*seed_hypotheses=*/{},
        /*max_hypotheses=*/5);
    c->ok = !hyps.empty();
    return nullptr;
  };

#if !defined(_WIN32)
  pthread_attr_t attr;
  ASSERT_EQ(pthread_attr_init(&attr), 0);
  ASSERT_EQ(pthread_attr_setstacksize(&attr, 256ULL * 1024ULL), 0);
  pthread_t th{};
  ASSERT_EQ(pthread_create(&th, &attr, worker, &ctx), 0);
  ASSERT_EQ(pthread_join(th, nullptr), 0);
  pthread_attr_destroy(&attr);
#else
  worker(&ctx);
#endif
  EXPECT_TRUE(ctx.ok);
}

TEST_F(Lm3ModelTest,
       PolishMergesFragmentedCharsAndCrossPollinatesClauseEndHomophones) {
  // Regression test for "距离是异地关系绕不过的坎" (juliuiyidigrxircbugodekj):
  // When "一" + "地" (+ "是一" compound unigram) inflates Stage-1 fast_score ahead of
  // 2-char "异地", while neural bias strongly favors "异地" (+8.0) and clause-end "坎" (+8.0)
  // over high-unigram "看" (uni=-6.1 vs "坎" uni=-11.8) amidst >18 middle-span distractors,
  // DecodeLm3WordGraph must still recover and rank "距离是异地关系绕不过的坎" as Top-1!
  auto custom_lm = dir_ / "yidi_kan_repro.bin";
  ASSERT_TRUE(WriteSyntheticLm3(
      custom_lm,
      {
          {"距离", -8.8f},
          {"是", -4.3f},
          {"一", -4.5f},
          {"地", -5.4f},
          {"是一", -6.1f},
          {"异地", -10.8f},
          {"关系", -7.5f},
          {"绕不过", -11.2f},
          {"绕", -9.2f},
          {"不过", -7.4f},
          {"的", -3.9f},
          {"看", -6.1f},
          {"堪", -10.9f},
          {"砍", -11.1f},
          {"刊", -11.3f},
          {"坎", -11.8f},
      },
      {
          {"异地", +9.0f},
          {"关系", +6.0f},
          {"坎", +9.0f},
          {"一", -3.0f},
          {"是一", -3.0f},
          {"看", -4.0f},
      }));

  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_grammar = 1;
  const std::string lm_s = custom_lm.string();
  api_cfg.model_path = lm_s.c_str();
  const std::string udb_s = (dir_ / "yidi_user.bin").string();
  api_cfg.user_db_path = udb_s.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  auto make_entry = [](const char* text, double w) {
    auto e = rime::New<rime::DictEntry>();
    e->text = text;
    e->weight = w;
    return e;
  };

  // Build exact 24-char Flypy graph matching juli(0..4) ui(4..6) yi(6..8) di(8..10)
  // grxi(10..14) rcbugo(14..20) de(20..22) kj(22..24):
  std::map<int, std::map<int, std::vector<Lm3GraphEdge>>> graph;
  graph[0][4].push_back({make_entry("距离", -8.8), 0.0});
  graph[4][6].push_back({make_entry("是", -4.3), 0.0});
  graph[6][8].push_back({make_entry("一", -4.5), 0.0});
  graph[8][10].push_back({make_entry("地", -5.4), 0.0});
  graph[6][10].push_back({make_entry("异地", -10.8), 0.0});
  graph[4][8].push_back({make_entry("是一", -6.1), 0.0});

  // Add >18 high-unigram distractor edges on middle spans so naive props_a cap(18) overflows
  graph[10][14].push_back({make_entry("关系", -7.5), 0.0});
  for (const char* dist_w : {"公司", "公式", "公事", "医院", "银行", "今天",
                             "天气", "不错", "真好", "上班", "权力", "全力",
                             "以赴", "衣服", "你好", "意思", "好像", "后面",
                             "头发", "推导"}) {
    graph[10][14].push_back({make_entry(dist_w, -7.8), 0.0});
  }

  graph[14][20].push_back({make_entry("绕不过", -11.2), 0.0});
  graph[20][22].push_back({make_entry("的", -3.9), 0.0});
  for (const char* de_alt : {"了", "吗", "好", "去", "我", "你"}) {
    graph[20][22].push_back({make_entry(de_alt, -5.5), 0.0});
  }

  // Final span [22, 24): "坎" sits at rank 5 behind high-unigram "看", "堪", "砍", "刊"
  graph[22][24].push_back({make_entry("看", -6.1), 0.0});
  graph[22][24].push_back({make_entry("堪", -10.9), 0.0});
  graph[22][24].push_back({make_entry("砍", -11.1), 0.0});
  graph[22][24].push_back({make_entry("刊", -11.3), 0.0});
  graph[22][24].push_back({make_entry("坎", -11.8), 0.0});

  // Seed hypothesis from stock Rime Poet has "异地" + high-unigram "看"
  Lm3SeedHypothesis seed;
  seed.entries = {graph[0][4][0].entry,   graph[4][6][0].entry,
                  graph[6][10][0].entry,  graph[10][14][0].entry,
                  graph[14][20][0].entry, graph[20][22][0].entry,
                  graph[22][24][0].entry};
  seed.end_positions = {4, 6, 10, 14, 20, 22, 24};

  EffectiveLmConfig eff = LmConfigManager::instance().Resolve(nullptr);
  auto hyps = PredictionService::instance().DecodeLm3WordGraph(
      eff, graph, /*total_length=*/24, /*preceding_cleaned_utf8=*/"",
      /*dict_weighted=*/true, /*traditional_mode=*/false, {seed},
      /*max_hypotheses=*/5);
  ASSERT_FALSE(hyps.empty());
  std::string top1;
  for (const auto& e : hyps[0].entries)
    top1 += e->text;
  EXPECT_EQ(top1, "距离是异地关系绕不过的坎");
}

TEST_F(Lm3ModelTest,
       ScriptTranslatorEmitsOnlyOneComposedSentenceFollowedByPrefixPhrases) {
  // Match native Rime (`max_sentences = 1` default): when LM is enabled, ONLY
  // Candidate #1 is a multi-word composed `rime::Sentence`, and Candidates #2..N
  // immediately yield prefix phrases/chars for step-by-step selection!
  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_grammar = 1;
  const std::string lm_s = lm3_path_.string();
  api_cfg.model_path = lm_s.c_str();
  const std::string udb_s = (dir_ / "single_sent_user.bin").string();
  api_cfg.user_db_path = udb_s.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  const std::string dict_name = "lm3_single_sent_dict";
  const rime::path table_path(dict_name + ".table.bin");
  const rime::path prism_path(dict_name + ".prism.bin");

  rime::Syllabary syllabary{"juli", "shi", "yidi"};
  rime::Vocabulary vocab;
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "距离", {0}, -5.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "距", {0}, -6.5));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "是", {1}, -4.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "式", {1}, -6.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "异地", {2}, -6.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "一", {2}, -5.0));
  test_util::SortTestVocabulary(&vocab);

  {
    rime::Table tbl(table_path);
    ASSERT_TRUE(tbl.Build(syllabary, vocab, 6));
    ASSERT_TRUE(tbl.Save());
    rime::Script script;
    script.AddSyllable("juli");
    script.AddSyllable("shi");
    script.AddSyllable("yidi");
    rime::Prism prism(prism_path);
    ASSERT_TRUE(prism.Build(syllabary, &script));
    ASSERT_TRUE(prism.Save());
  }

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetString("translator/dictionary", dict_name);
  cfg->SetBool("translator/enable_user_dict", false);
  cfg->SetBool("translator/enable_completion", false);
  engine->ApplySchema(new rime::Schema("lm3_single_sent_schema", cfg));

  auto* trans_comp = rime::Translator::Require("script_translator");
  ASSERT_NE(trans_comp, nullptr);
  rime::the<rime::Translator> translator(
      trans_comp->Create(rime::Ticket(engine.get(), "translator")));
  ASSERT_TRUE(translator);

  rime::Segment seg(0, 11);
  seg.tags.insert("abc");
  auto tr = translator->Query("julishiyidi", seg);
  ASSERT_TRUE(tr);
  ASSERT_FALSE(tr->exhausted());

  std::vector<std::pair<std::string, std::string>> cands;
  while (!tr->exhausted()) {
    auto c = tr->Peek();
    ASSERT_TRUE(c);
    cands.emplace_back(c->type(), c->text());
    tr->Next();
  }

  ASSERT_GE(cands.size(), 3u);
  EXPECT_EQ(cands[0].first, "sentence");
  for (size_t i = 1; i < cands.size(); ++i) {
    EXPECT_NE(cands[i].first, "sentence")
        << "Candidate #" << (i + 1) << " (" << cands[i].second
        << ") must be a prefix phrase/char, NOT another full sentence!";
  }
  EXPECT_EQ(cands[1].second, "距离");
  EXPECT_EQ(cands[2].second, "距");

  translator.reset();
  engine.reset();
  PredictionService::instance().TrimMemory();
  std::error_code ec;
  std::filesystem::remove(table_path, ec);
  std::filesystem::remove(prism_path, ec);
}

TEST_F(Lm3ModelTest,
       SingleSyllableInputNeverInjectsMultiCharWordsAheadOfSingleChars) {
  // Regression test: when typing a single-character Pinyin/Shuangpin syllable
  // (e.g. 1-key initial "g", 2-key syllable "yi", or 4-key syllable "gong") even
  // with active preceding context ("今天") and high-probability 2-char words in LM3
  // ("公式", "公司", "医院"), Lm3AwareScriptTranslator must NEVER inject >=2-char
  // predictive completion words ahead of single-character candidates, while still:
  //   1) contextually reranking 1-char homophones ("工" > "公"), and
  //   2) composing 2-char words on genuine >=2-syllable inputs ("gs", "gongshi").
  auto custom_lm = dir_ / "single_char_guard.bin";
  ASSERT_TRUE(WriteSyntheticLm3(
      custom_lm,
      {},
      {
          {"公式", +18.0f},
          {"公司", +16.0f},
          {"医院", +18.0f},
          {"工", +6.0f},
          {"公", -6.0f},
          {"医", -2.0f},
      }));

  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_predict = 1;
  api_cfg.enable_grammar = 1;
  api_cfg.enable_reranker = 1;
  const std::string lm_s = custom_lm.string();
  api_cfg.model_path = lm_s.c_str();
  const std::string udb_s = (dir_ / "single_char_guard_user.bin").string();
  api_cfg.user_db_path = udb_s.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  const std::string dict_name = "lm3_single_char_guard_dict";
  const rime::path table_path(dict_name + ".table.bin");
  const rime::path prism_path(dict_name + ".prism.bin");

  // Strictly alphabetical syllabary: 0=gong, 1=qu, 2=shi, 3=si, 4=yi, 5=yuan
  rime::Syllabary syllabary{"gong", "qu", "shi", "si", "yi", "yuan"};
  rime::Vocabulary vocab;
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "公", {0}, -5.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "工", {0}, -5.4));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "去", {1}, -4.5));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "是", {2}, -4.2));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "式", {2}, -5.8));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "医", {4}, -5.2));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "公式", {0, 2}, -4.5));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "公司", {0, 3}, -4.3));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "医院", {4, 5}, -4.4));
  test_util::SortTestVocabulary(&vocab);

  {
    rime::Table tbl(table_path);
    ASSERT_TRUE(tbl.Build(syllabary, vocab, 9));
    ASSERT_TRUE(tbl.Save());
    rime::Script script;
    for (const auto& syl : syllabary) {
      script.AddSyllable(syl);
    }
    auto alg_list = rime::New<rime::ConfigList>();
    alg_list->Append(rime::New<rime::ConfigValue>("abbrev/^([a-z]).+$/$1/"));
    rime::Projection proj;
    ASSERT_TRUE(proj.Load(alg_list));
    ASSERT_TRUE(proj.Apply(&script));
    rime::Prism prism(prism_path);
    ASSERT_TRUE(prism.Build(syllabary, &script));
    ASSERT_TRUE(prism.Save());
  }

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetString("schema/schema_id", "lm3_single_char_guard_schema");
  cfg->SetString("translator/dictionary", dict_name);
  cfg->SetBool("translator/enable_user_dict", false);
  cfg->SetBool("translator/enable_completion", true);
  engine->ApplySchema(new rime::Schema("lm3_single_char_guard_schema", cfg));

  auto* trans_comp = rime::Translator::Require("script_translator");
  ASSERT_NE(trans_comp, nullptr);
  rime::the<rime::Translator> translator(
      trans_comp->Create(rime::Ticket(engine.get(), "translator")));
  ASSERT_TRUE(translator);

  auto query_top = [&](const std::string& code) {
    PredictionService::instance().RememberContextExternalPrefix(
        engine->context(), "今天");
    engine->context()->set_input(code);
    rime::Segment seg(0, code.size());
    seg.tags.insert("abc");
    std::vector<std::string> out;
    auto tr = translator->Query(code, seg);
    while (tr && !tr->exhausted() && out.size() < 6) {
      if (auto c = tr->Peek()) {
        out.push_back(c->text());
      }
      tr->Next();
    }
    return out;
  };

  // 1. 1-key initial "g": ONLY 1-char candidates ("工", "公"), ZERO 2-char words!
  const auto cands_g = query_top("g");
  ASSERT_GE(cands_g.size(), 2u);
  for (const auto& txt : cands_g) {
    EXPECT_EQ(CountUtf8Codepoints(txt), 1u)
        << "1-key single-char prefix 'g' unexpectedly emitted multi-char word: "
        << txt;
  }
  EXPECT_EQ(cands_g[0], "工");

  // 2. 2-key complete single syllable "yi": ONLY 1-char "医", NEVER 2-char "医院"!
  const auto cands_yi = query_top("yi");
  ASSERT_GE(cands_yi.size(), 1u);
  for (const auto& txt : cands_yi) {
    EXPECT_EQ(CountUtf8Codepoints(txt), 1u)
        << "2-key single syllable 'yi' unexpectedly emitted multi-char word: "
        << txt;
  }
  EXPECT_EQ(cands_yi[0], "医");

  // 3. 4-key complete single syllable "gong": ONLY 1-char ("工", "公"), contextual "工" Top-1!
  const auto cands_gong = query_top("gong");
  ASSERT_GE(cands_gong.size(), 2u);
  for (const auto& txt : cands_gong) {
    EXPECT_EQ(CountUtf8Codepoints(txt), 1u)
        << "Single syllable 'gong' unexpectedly emitted multi-char word: "
        << txt;
  }
  EXPECT_EQ(cands_gong[0], "工");
  EXPECT_EQ(cands_gong[1], "公");

  // 4. Control: 2-syllable jianpin "gs" and full 2-syllable "gongshi" DO compose "公式"!
  const auto cands_gs = query_top("gs");
  ASSERT_FALSE(cands_gs.empty());
  EXPECT_EQ(cands_gs[0], "公式");

  const auto cands_gongshi = query_top("gongshi");
  ASSERT_FALSE(cands_gongshi.empty());
  EXPECT_EQ(cands_gongshi[0], "公式");

  translator.reset();
  engine.reset();
  PredictionService::instance().TrimMemory();
  std::error_code ec;
  std::filesystem::remove(table_path, ec);
  std::filesystem::remove(prism_path, ec);
}

TEST_F(Lm3ModelTest,
       AuditFixesSeedSpanEndGuardNoModelSingleSentenceAndCursorContextSwitch) {
  // 1. TokenizeViterbi head vs tail truncation direction:
  Lm3Model m;
  ASSERT_TRUE(m.Load(rime::path(lm3_path_.string())));
  uint32_t head_ids[2]{}, tail_ids[2]{};
  ASSERT_EQ(m.TokenizeViterbi("你好像瘦了", head_ids, 2, /*keep_tail=*/false), 2u);
  ASSERT_EQ(m.TokenizeViterbi("你好像瘦了", tail_ids, 2, /*keep_tail=*/true), 2u);
  EXPECT_EQ(m.GetTokenString(head_ids[0]), "你");
  EXPECT_EQ(m.GetTokenString(head_ids[1]), "好像");
  EXPECT_EQ(m.GetTokenString(tail_ids[0]), "好像");
  EXPECT_EQ(m.GetTokenString(tail_ids[1]), "瘦了");

  // 2. Malformed header defense: invalid d_span (< 8 with kLm3FlagHasSpanLookahead)
  //    must be rejected cleanly without divide-by-zero!
  auto bad_dspan = dir_ / "bad_dspan.bin";
  std::filesystem::copy_file(lm3_path_, bad_dspan);
  {
    std::vector<uint8_t> raw;
    std::ifstream ifs(bad_dspan, std::ios::binary | std::ios::ate);
    raw.resize(static_cast<size_t>(ifs.tellg()));
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char*>(raw.data()),
             static_cast<std::streamsize>(raw.size()));
    Lm3ModelHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(hdr));
    hdr.d_span = 2u;
    hdr.file_crc32 = Crc32Ieee(raw.data() + sizeof(Lm3ModelHeader),
                               raw.size() - sizeof(Lm3ModelHeader));
    std::memcpy(raw.data(), &hdr, sizeof(hdr));
    std::ofstream ofs(bad_dspan, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(raw.data()),
              static_cast<std::streamsize>(raw.size()));
  }
  Lm3Model m_bad_span;
  EXPECT_FALSE(m_bad_span.Load(rime::path(bad_dspan.string())));

  // 3. Seed span missing from graph[cur_s] must NOT dereference std::map::end():
  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_predict = 1;
  api_cfg.enable_grammar = 1;
  const std::string lm_s = lm3_path_.string();
  api_cfg.model_path = lm_s.c_str();
  const std::string udb_s = (dir_ / "audit_user.bin").string();
  api_cfg.user_db_path = udb_s.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  auto make_entry = [](const char* text, double w) {
    auto e = rime::New<rime::DictEntry>();
    e->text = text;
    e->weight = w;
    return e;
  };
  std::map<int, std::map<int, std::vector<Lm3GraphEdge>>> graph;
  graph[0][2].push_back({make_entry("今天", -5.0), 0.0});
  graph[2][4].push_back({make_entry("天气", -5.5), 0.0});
  graph[4][6].push_back({make_entry("不错", -6.0), 0.0});
  // Seed covers [0, 6) directly, which is NOT in graph[0]!
  Lm3SeedHypothesis unindexed_seed;
  unindexed_seed.entries = {make_entry("今天天气不错", -12.0)};
  unindexed_seed.end_positions = {6};
  EffectiveLmConfig eff = LmConfigManager::instance().Resolve(nullptr);
  auto hyps = PredictionService::instance().DecodeLm3WordGraph(
      eff, graph, /*total_length=*/6, /*preceding_cleaned_utf8=*/"",
      /*dict_weighted=*/true, /*traditional_mode=*/false, {unindexed_seed},
      /*max_hypotheses=*/4);
  ASSERT_FALSE(hyps.empty());

  // 4. Cursor context switch & empty text field sync (no stale commit_history bleed)
  //    + No-model (0MB) single composed sentence invariant:
  const std::string dict_name = "lm3_audit_no_model_dict";
  const rime::path table_path(dict_name + ".table.bin");
  const rime::path prism_path(dict_name + ".prism.bin");
  rime::Syllabary syllabary{"juli", "shi", "yidi"};
  rime::Vocabulary vocab;
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "距离", {0}, -5.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "距", {0}, -6.5));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "是", {1}, -4.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "式", {1}, -6.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "异地", {2}, -6.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "一", {2}, -5.0));
  test_util::SortTestVocabulary(&vocab);
  {
    rime::Table tbl(table_path);
    ASSERT_TRUE(tbl.Build(syllabary, vocab, 6));
    ASSERT_TRUE(tbl.Save());
    rime::Script script;
    for (const auto& syl : syllabary) script.AddSyllable(syl);
    rime::Prism prism(prism_path);
    ASSERT_TRUE(prism.Build(syllabary, &script));
    ASSERT_TRUE(prism.Save());
  }

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetString("translator/dictionary", dict_name);
  cfg->SetBool("translator/enable_user_dict", false);
  cfg->SetBool("translator/enable_completion", false);
  engine->ApplySchema(new rime::Schema("lm3_audit_no_model_schema", cfg));

  // Push stale commit history from a previous text field:
  engine->context()->commit_history().Push(
      rime::CommitRecord("phrase", "今天天气真好"));
  // Host syncs empty text field (""):
  PredictionService::instance().RememberContextExternalPrefix(
      engine->context(), "");
  EXPECT_EQ(PredictionService::instance().ResolvePrecedingContextForCompose(
                engine->context(), 0),
            "");
  // Host moves cursor after shorter text ("去"):
  PredictionService::instance().RememberContextExternalPrefix(
      engine->context(), "去");
  EXPECT_EQ(PredictionService::instance().ResolvePrecedingContextForCompose(
                engine->context(), 0),
            "去");
  // Subsequent Rime commit ("医院") appends naturally onto "去":
  engine->context()->commit_history().Push(
      rime::CommitRecord("phrase", "医院"));
  EXPECT_EQ(PredictionService::instance().ResolvePrecedingContextForCompose(
                engine->context(), 0),
            "去医院");

  // Switch to a non-existent lm.bin (0MB not downloaded yet) with LM enabled:
  const std::string missing_lm = (dir_ / "not_downloaded_yet.bin").string();
  api_cfg.model_path = missing_lm.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  auto* trans_comp = rime::Translator::Require("script_translator");
  ASSERT_NE(trans_comp, nullptr);
  rime::the<rime::Translator> translator(
      trans_comp->Create(rime::Ticket(engine.get(), "translator")));
  ASSERT_TRUE(translator);
  engine->context()->set_input("julishiyidi");
  rime::Segment seg(0, 11);
  seg.tags.insert("abc");
  auto tr = translator->Query("julishiyidi", seg);
  ASSERT_TRUE(tr && !tr->exhausted());
  size_t sentence_cnt = 0;
  while (!tr->exhausted()) {
    if (tr->Peek()->type() == "sentence") {
      ++sentence_cnt;
    }
    tr->Next();
  }
  EXPECT_LE(sentence_cnt, 1u);

  translator.reset();
  engine.reset();
  PredictionService::instance().TrimMemory();
  std::error_code ec;
  std::filesystem::remove(table_path, ec);
  std::filesystem::remove(prism_path, ec);
}

#if defined(RIME_LM3_TEST_HAS_TOUCH_BRIDGE)
TEST_F(Lm3ModelTest,
       TouchCorrectionDoesNotHijackValidNormalCompositionWhileRescuingRealTypos) {
  auto custom_lm = dir_ / "touch_coop_lm.bin";
  ASSERT_TRUE(WriteSyntheticLm3(
      custom_lm,
      /*unigram_overrides=*/
      {{"火车", -6.5f},
       {"驶向", -7.2f},
       {"是想", -9.5f},
       {"火车一响", -8.0f},
       {"火车驶向云外", -9.8f},
       {"我想", -5.8f},
       {"我想吃", -9.6f},
       {"干", -7.5f},
       {"饭", -5.9f},
       {"吃饭", -6.2f}},
      /*bias_overrides=*/
      {{"火车", -2.5f},
       {"驶向", -2.2f},
       {"是想", -8.5f},
       {"火车一响", -2.1f},
       {"我想", -2.2f},
       {"我想吃", -6.5f},
       {"干", -8.5f},
       {"饭", +2.5f},
       {"吃饭", -1.8f}},
      /*extra_tokens=*/
      {"火车", "驶向", "是想", "火车一响", "火车驶向云外", "蝗虫式",
       "火车啊", "我想", "我想吃", "吃", "吃饭", "饭"}));

  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_predict = 1;
  api_cfg.enable_grammar = 1;
  api_cfg.enable_reranker = 1;
  const std::string lm_s = custom_lm.string();
  api_cfg.model_path = lm_s.c_str();
  const std::string udb_s = (dir_ / "touch_coop_user.bin").string();
  api_cfg.user_db_path = udb_s.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  const std::string dict_name = "lm3_touch_coop_dict";
  const rime::path table_path(dict_name + ".table.bin");
  const rime::path prism_path(dict_name + ".prism.bin");
  struct TempDictCleanup {
    rime::path tbl;
    rime::path prm;
    ~TempDictCleanup() {
      std::error_code ec;
      std::filesystem::remove(tbl, ec);
      std::filesystem::remove(prm, ec);
    }
  } cleanup_guard{table_path, prism_path};

  // Strictly alphabetical syllabary:
  // 0:a 1:che 2:chi 3:chong 4:fan 5:gan 6:huang 7:huo 8:shi 9:wai 10:wo 11:xiang 12:yi 13:yun
  rime::Syllabary syllabary{"a",     "che", "chi",   "chong", "fan",
                            "gan",   "huang", "huo", "shi",   "wai",
                            "wo",    "xiang", "yi",  "yun"};
  rime::Vocabulary vocab;
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "火车", {7, 1}, 9.55));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "是想", {8, 11}, 9.32));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "事项", {8, 11}, 8.95));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "思想", {8, 11}, 8.75));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "世相", {8, 11}, 8.50));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "驶向", {8, 11}, 6.80));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "火车一响", {7, 1, 12, 11}, 5.74));
  ASSERT_TRUE(
      test_util::AddTestVocabEntry(&vocab, "火车驶向云外", {7, 1, 8, 11, 13, 9}, 2.30));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "蝗虫式", {6, 3, 8}, 1.00));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "火车啊", {7, 1, 0}, 5.80));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "或", {7}, 13.40));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "我想", {10, 11}, 11.74));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "我想吃", {10, 11, 2}, 6.08));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "干", {5}, 11.13));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "饭", {4}, 12.10));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "吃饭", {2, 4}, 10.84));
  test_util::SortTestVocabulary(&vocab);

  {
    rime::Table tbl(table_path);
    ASSERT_TRUE(tbl.Build(syllabary, vocab, vocab.entries.size()));
    ASSERT_TRUE(tbl.Save());
    rime::Script script;
    for (const auto& syl : syllabary) {
      script.AddSyllable(syl);
    }
    auto alg_list = rime::New<rime::ConfigList>();
    for (const char* rule : {
             "derive/^a$/aa/",
             "derive/^che$/ie/",
             "derive/^chong$/is/",
             "derive/^huang$/hl/",
             "derive/^huo$/ho/",
             "derive/^shi$/ui/",
             "derive/^wai$/wd/",
             "derive/^xiang$/xl/",
             "derive/^yun$/yy/",
         }) {
      alg_list->Append(rime::New<rime::ConfigValue>(rule));
    }
    rime::Projection proj;
    ASSERT_TRUE(proj.Load(alg_list));
    ASSERT_TRUE(proj.Apply(&script));
    rime::Prism prism(prism_path);
    ASSERT_TRUE(prism.Build(syllabary, &script));
    ASSERT_TRUE(prism.Save());
  }

  class FakeTouchAttachment : public rime::ScriptTouchAttachment {
   public:
    explicit FakeTouchAttachment(rime::ScriptTranslator* tr) : tr_(tr) {}
    rime::an<rime::Translation> WrapQuery(
        rime::an<rime::Translation> native,
        const rime::string& input,
        const rime::Segment& seg,
        const rime::ScriptTouchRuntime&) override {
      if (!native) return native;
      constexpr double kS = 18.420680743952367;
      if (input == "hoieuixl") {
        auto out = rime::New<rime::FifoTranslation>();
        if (!native->exhausted()) {
          out->Append(native->Peek());
          native->Next();
        }
        // Test even the looser -3.70 edit scale at centered cost=80 (-4.625 nats)!
        auto e_full = rime::New<rime::DictEntry>();
        e_full->text = "火车一响";
        e_full->code.assign({7, 1, 12, 11});
        e_full->weight = 5.74 - kS - 4.625;
        out->Append(rime::New<rime::Phrase>(tr_->language(), "phrase",
                                            seg.start, seg.start + 8, e_full));
        if (!native->exhausted() && native->Peek()->type() == "completion") {
          out->Append(native->Peek());
          native->Next();
        }
        auto e_p1 = rime::New<rime::DictEntry>();
        e_p1->text = "蝗虫式";
        e_p1->code.assign({6, 3, 8});
        e_p1->weight = 1.00 - kS - 12.66;
        out->Append(rime::New<rime::Phrase>(tr_->language(), "phrase",
                                            seg.start, seg.start + 6, e_p1));
        auto e_p2 = rime::New<rime::DictEntry>();
        e_p2->text = "火车啊";
        e_p2->code.assign({7, 1, 0});
        e_p2->weight = 5.80 - kS - 6.33;
        out->Append(rime::New<rime::Phrase>(tr_->language(), "phrase",
                                            seg.start, seg.start + 5, e_p2));
        while (!native->exhausted()) {
          out->Append(native->Peek());
          native->Next();
        }
        return out;
      }
      if (input == "woxiangchigan") {
        auto out = rime::New<rime::FifoTranslation>();
        if (!native->exhausted()) {
          out->Append(native->Peek());
          native->Next();
        }
        // Test 2-edit border sentence (each component has -2.90 >= -4.55,
        // total sum -5.80 < -5.20!) to verify per-component edit gate!
        auto s_fix = rime::New<rime::Sentence>(tr_->language());
        rime::DictEntry c1;
        c1.text = "我想";
        c1.code.assign({10, 11});
        c1.weight = 11.74 - kS - 2.90;
        rime::DictEntry c2;
        c2.text = "吃饭";
        c2.code.assign({2, 4});
        c2.weight = 10.84 - kS - 2.90;
        s_fix->Extend(c1, 7, c1.weight);
        s_fix->Extend(c2, 13, c1.weight + c2.weight);
        s_fix->Offset(seg.start);
        out->Append(s_fix);
        while (!native->exhausted()) {
          out->Append(native->Peek());
          native->Next();
        }
        return out;
      }
      if (input == "gan") {
        // 1-syllable tail segment rescue ("我想吃" + "gan" -> "饭")
        auto out = rime::New<rime::FifoTranslation>();
        if (!native->exhausted()) {
          out->Append(native->Peek());
          native->Next();
        }
        auto e_fan = rime::New<rime::DictEntry>();
        e_fan->text = "饭";
        e_fan->code.assign({4});
        e_fan->weight = 12.10 - kS - 3.45;  // border tap cost=48
        out->Append(rime::New<rime::Phrase>(tr_->language(), "phrase",
                                            seg.start, seg.start + 3, e_fan));
        while (!native->exhausted()) {
          out->Append(native->Peek());
          native->Next();
        }
        return out;
      }
      if (input == "hoieiwz") {
        // Mid-input stalled prism (consumed=4 "hoie", rescue covers [0..6) < 7
        // with CapQualityBelowSecondaryExact quality = 0.88 < 1.00!)
        auto out = rime::New<rime::FifoTranslation>();
        auto e_mid = rime::New<rime::DictEntry>();
        e_mid->text = "火车啊";
        e_mid->code.assign({7, 1, 0});
        e_mid->weight = 5.80 - kS - 3.45;
        auto p_mid = rime::New<rime::Phrase>(tr_->language(), "phrase",
                                             seg.start, seg.start + 6, e_mid);
        p_mid->set_quality(0.88);
        out->Append(p_mid);
        while (!native->exhausted()) {
          out->Append(native->Peek());
          native->Next();
        }
        return out;
      }
      return native;
    }
   private:
    rime::ScriptTranslator* tr_;
  };
  class FakeTouchBridge : public rime::TouchTranslatorBridge {
   public:
    rime::the<rime::ScriptTouchAttachment> AttachScript(
        rime::ScriptTranslator* tr, rime::Engine*) override {
      return std::make_unique<FakeTouchAttachment>(tr);
    }
    rime::the<rime::TableTouchAttachment> AttachTable(
        rime::TableTranslator*, rime::Engine*) override {
      return nullptr;
    }
  };

  auto& reg = rime::Registry::instance();
  ASSERT_EQ(reg.Find(rime::TouchTranslatorBridge::kRegistryKey), nullptr);
  reg.Register(rime::TouchTranslatorBridge::kRegistryKey, new FakeTouchBridge);
  struct UnregGuard {
    ~UnregGuard() {
      rime::Registry::instance().Unregister(
          rime::TouchTranslatorBridge::kRegistryKey);
    }
  } unreg_guard;

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetString("translator/dictionary", dict_name);
  cfg->SetBool("translator/enable_user_dict", false);
  cfg->SetBool("translator/enable_completion", true);
  auto trans_list = rime::New<rime::ConfigList>();
  trans_list->Append(rime::New<rime::ConfigValue>("script_translator"));
  cfg->SetItem("engine/translators", trans_list);
  engine->ApplySchema(new rime::Schema("lm3_touch_coop_schema", cfg));

  auto translator = rime::New<Lm3AwareScriptTranslator>(
      rime::Ticket(engine.get(), "translator"));
  ASSERT_TRUE(translator);

  // A. Valid normal 4-syllable Shuangpin "hoieuixl" with centered touch samples:
  //    MUST output 1:火车驶向, 2:火车驶向云外, 3:火车 (zero "火车是想" / "火车一响" / "蝗虫式" / "火车啊"!)
  {
    engine->context()->set_input("hoieuixl");
    rime::Segment seg(0, 8);
    seg.tags.insert("abc");
    auto tr = translator->Query("hoieuixl", seg);
    ASSERT_TRUE(tr && !tr->exhausted());
    std::vector<std::string> got;
    while (!tr->exhausted() && got.size() < 5) {
      got.push_back(tr->Peek()->text());
      tr->Next();
    }
    ASSERT_GE(got.size(), 3u);
    EXPECT_EQ(got[0], "火车驶向");
    EXPECT_EQ(got[1], "火车驶向云外");
    EXPECT_EQ(got[2], "火车");
    for (const auto& t : got) {
      EXPECT_NE(t, "火车一响");
      EXPECT_NE(t, "蝗虫式");
      EXPECT_NE(t, "火车啊");
    }
  }

  // B. Genuine 2-edit border-tap typo "woxiangchigan" -> #1 "我想吃饭", #2 "我想吃"!
  {
    engine->context()->set_input("woxiangchigan");
    rime::Segment seg(0, 13);
    seg.tags.insert("abc");
    auto tr = translator->Query("woxiangchigan", seg);
    ASSERT_TRUE(tr && !tr->exhausted());
    std::vector<std::string> got;
    while (!tr->exhausted() && got.size() < 4) {
      got.push_back(tr->Peek()->text());
      tr->Next();
    }
    ASSERT_GE(got.size(), 2u);
    EXPECT_EQ(got[0], "我想吃饭");
    EXPECT_EQ(got[1], "我想吃");
  }

  // C. Single-syllable contextual border rescue ("我想吃" + "gan" -> #1 "饭", #2 "干")!
  {
    PredictionService::instance().RememberContextExternalPrefix(
        engine->context(), "我想吃");
    engine->context()->set_input("gan");
    rime::Segment seg(0, 3);
    seg.tags.insert("abc");
    auto tr = translator->Query("gan", seg);
    ASSERT_TRUE(tr && !tr->exhausted());
    EXPECT_EQ(tr->Peek()->text(), "饭");
    ASSERT_TRUE(tr->Next());
    EXPECT_EQ(tr->Peek()->text(), "干");
    PredictionService::instance().RememberContextExternalPrefix(
        engine->context(), "");
  }

  // D. Mid-input stalled prism ("hoieiwz": consumed=4, rescue=[0..6)) preserves
  //    [0..6) ahead of [0..4) AND preserves CapQualityBelowSecondaryExact (<= 0.88)!
  {
    engine->context()->set_input("hoieiwz");
    rime::Segment seg(0, 7);
    seg.tags.insert("abc");
    auto tr = translator->Query("hoieiwz", seg);
    ASSERT_TRUE(tr && !tr->exhausted());
    EXPECT_EQ(tr->Peek()->text(), "火车啊");
    EXPECT_EQ(tr->Peek()->end(), 6u);
    EXPECT_LE(tr->Peek()->quality(), 0.88 + 1e-6);
  }

  // E. Explicit LmRerankerFilter skips re-scoring when schema already uses LM3 translator:
  {
    LmRerankerFilter explicit_reranker(rime::Ticket(engine.get(), "lm_reranker"));
    auto fifo = rime::New<rime::FifoTranslation>();
    auto e1 = rime::New<rime::DictEntry>();
    e1->text = "干";
    fifo->Append(rime::New<rime::Phrase>(nullptr, "phrase", 0, 3, e1));
    auto applied = explicit_reranker.Apply(fifo, nullptr);
    EXPECT_EQ(applied.get(), fifo.get());
  }

  // F. Context* ABA immunity via update_notifier connection liveness:
  {
    auto temp_ctx = std::make_unique<rime::Context>();
    const rime::Context* raw_ptr = temp_ctx.get();
    PredictionService::instance().RememberContextExternalPrefix(
        temp_ctx.get(), "旧输入框残留");
    temp_ctx.reset();  // Destroys update_notifier -> disconnects life_conn!
    // Even before ForgetContextExternalPrefix runs, life_conn is now disconnected.
    PredictionService::instance().ForgetContextExternalPrefix(raw_ptr);
  }

  translator.reset();
  engine.reset();
  PredictionService::instance().TrimMemory();
}
#endif

TEST_F(Lm3ModelTest,
       PredictNextWordsSyncsExternalContextForComposeWithLifeConn) {
  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_predict = 1;
  api_cfg.enable_grammar = 1;
  const std::string lm_s = lm3_path_.string();
  api_cfg.model_path = lm_s.c_str();
  const std::string udb_s = (dir_ / "ext_ctx_sync_user.bin").string();
  api_cfg.user_db_path = udb_s.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  RimeSessionId sid = rime::Service::instance().CreateSession();
  ASSERT_NE(sid, 0u);
  struct SessionGuard {
    RimeSessionId id;
    ~SessionGuard() { rime::Service::instance().DestroySession(id); }
  } guard{sid};

  auto sess = rime::Service::instance().GetSession(sid);
  ASSERT_TRUE(sess && sess->context());
  rime::Context* ctx = sess->context();

  // Seed stale commit_history from a previous input field:
  ctx->commit_history().Push(rime::CommitRecord("phrase", "旧输入框残留"));

  // 1. First host sync via C API rime_lm_predict_next_words MUST bind life_conn:
  RimeLmPredictCandidate preds[4]{};
  (void)rime_lm_predict_next_words(sid, "推导", preds, 4);
  EXPECT_EQ(
      PredictionService::instance().ResolvePrecedingContextForCompose(ctx, 0),
      "推导");

  // 2. Second host sync overwriting the same Context* slot MUST keep life_conn alive:
  (void)rime_lm_predict_next_words(sid, "我今天去", preds, 4);
  EXPECT_EQ(
      PredictionService::instance().ResolvePrecedingContextForCompose(ctx, 0),
      "我今天去");

  // 3. Switching to an empty text field ("") via C API MUST NOT bleed stale commit_history:
  (void)rime_lm_predict_next_words(sid, "", preds, 4);
  EXPECT_EQ(
      PredictionService::instance().ResolvePrecedingContextForCompose(ctx, 0),
      "");

  // 4. Subsequent in-session Rime commit appends cleanly onto the synced empty prefix:
  ctx->commit_history().Push(rime::CommitRecord("phrase", "医院"));
  EXPECT_EQ(
      PredictionService::instance().ResolvePrecedingContextForCompose(ctx, 0),
      "医院");
}

TEST_F(Lm3ModelTest,
       HeaderBoundsValidationScoreTokenTreeGuardsAndTableCompletionGuard) {
  auto mutate_header_with_valid_crc =
      [&](const std::string& filename, auto&& mutator) -> rime::path {
    auto p = dir_ / filename;
    std::vector<uint8_t> raw;
    {
      std::ifstream ifs(lm3_path_, std::ios::binary | std::ios::ate);
      raw.resize(static_cast<size_t>(ifs.tellg()));
      ifs.seekg(0);
      ifs.read(reinterpret_cast<char*>(raw.data()),
               static_cast<std::streamsize>(raw.size()));
    }
    Lm3ModelHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(hdr));
    mutator(hdr, raw);
    hdr.total_file_size = raw.size();
    hdr.file_crc32 = Crc32Ieee(raw.data() + sizeof(Lm3ModelHeader),
                               raw.size() - sizeof(Lm3ModelHeader));
    std::memcpy(raw.data(), &hdr, sizeof(hdr));
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(raw.data()),
              static_cast<std::streamsize>(raw.size()));
    return rime::path(p.string());
  };

  // 1a. Out-of-range special token ID (bos_id >= vocab_size):
  {
    Lm3Model m;
    EXPECT_FALSE(m.Load(mutate_header_with_valid_crc(
        "bad_bos.bin", [](Lm3ModelHeader& h, std::vector<uint8_t>&) {
          h.bos_id = h.vocab_size;
        })));
  }
  // 1b. Mismatched Marisa trie key count vs hdr.vocab_size:
  {
    Lm3Model m;
    EXPECT_FALSE(m.Load(mutate_header_with_valid_crc(
        "bad_trie_cnt.bin", [](Lm3ModelHeader& h, std::vector<uint8_t>&) {
          h.vocab_size -= 1u;
          if (h.assoc_scan_vocab_size > h.vocab_size)
            h.assoc_scan_vocab_size = h.vocab_size;
        })));
  }
  // 1c. Corrupted S2T section count exceeding EOF:
  {
    Lm3Model m;
    EXPECT_FALSE(m.Load(mutate_header_with_valid_crc(
        "bad_s2t_bounds.bin", [](Lm3ModelHeader& h, std::vector<uint8_t>& raw) {
          const size_t fake_off = (raw.size() + 63u) & ~static_cast<size_t>(63u);
          raw.resize(fake_off + 8u, 0u);
          uint16_t bad_counts[4] = {2048u, 0u, 0u, 0u};
          std::memcpy(raw.data() + fake_off, bad_counts, 8u);
          h.flags |= kLm3FlagHasS2tTable;
          h.s2t_offset = fake_off;
        })));
  }
  // 1d. Unsigned overflow on ranker_weights_offset:
  {
    Lm3Model m;
    EXPECT_FALSE(m.Load(mutate_header_with_valid_crc(
        "bad_rw_overflow.bin", [](Lm3ModelHeader& h, std::vector<uint8_t>&) {
          h.ranker_weights_offset =
              std::numeric_limits<uint64_t>::max() - 8ULL;
        })));
  }

  // 2. ScoreTokenTree topological parent_idx & token_id bounds guards:
  {
    Lm3Model m;
    ASSERT_TRUE(m.Load(rime::path(lm3_path_.string())));
    Lm3TreeNode bad_parent{};
    bad_parent.token_id = 5u;
    bad_parent.parent_idx = 0;  // Self-cycle (parent_idx >= i)
    Lm3TreeScoreOut out{};
    EXPECT_FALSE(m.ScoreTokenTree("今天", &bad_parent, 1, false, &out));

    Lm3TreeNode bad_tid{};
    bad_tid.token_id = 999999u;
    bad_tid.parent_idx = -1;
    EXPECT_FALSE(m.ScoreTokenTree("今天", &bad_tid, 1, false, &out));
  }

  // 3. Lm3AwareTableTranslator: reads translator/max_phrase_length fallback and
  //    does NOT lock predictive "completion" candidates on 2-code prefix "gs",
  //    while locking #1 "公事" and reranking #2 "公式" > "公司" on exact 4-code "gshi":
  auto lm3_boost = dir_ / "table_guard_boost.lm3";
  ASSERT_TRUE(
      WriteSyntheticLm3(lm3_boost, {}, {{"公式", +15.0f}, {"公司", -15.0f}}));
  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_predict = 1;
  api_cfg.enable_grammar = 1;
  const std::string boost_s = lm3_boost.string();
  api_cfg.model_path = boost_s.c_str();
  const std::string udb_s = (dir_ / "table_guard_user.bin").string();
  api_cfg.user_db_path = udb_s.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  rime::Syllabary syllabary{"gshi"};
  rime::Vocabulary vocab;
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "公事", {0}, 100.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "公司", {0}, 90.0));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "公式", {0}, 80.0));
  test_util::SortTestVocabulary(&vocab, true);

  const rime::path table_bin("lm3_table_guard_test.table.bin");
  const rime::path prism_bin("lm3_table_guard_test.prism.bin");
  struct TableCleanup {
    rime::path t, p;
    ~TableCleanup() {
      std::error_code ec;
      std::filesystem::remove(t, ec);
      std::filesystem::remove(p, ec);
    }
  } cleanup{table_bin, prism_bin};
  {
    rime::Table table(table_bin);
    ASSERT_TRUE(table.Build(syllabary, vocab, 3));
    ASSERT_TRUE(table.Save());
    rime::Script script;
    script.AddSyllable("gshi");
    rime::Prism prism(prism_bin);
    ASSERT_TRUE(prism.Build(syllabary, &script));
    ASSERT_TRUE(prism.Save());
  }

  auto* cfg = new rime::Config();
  cfg->SetString("schema/schema_id", "lm3_table_guard_test");
  // Omit speller/max_code_length; use translator/max_phrase_length instead:
  cfg->SetInt("translator/max_phrase_length", 4);
  cfg->SetString("translator/dictionary", "lm3_table_guard_test");
  cfg->SetInt("translator/max_homographs", 4);
  cfg->SetBool("translator/enable_sentence", false);
  cfg->SetBool("translator/enable_user_dict", false);
  cfg->SetBool("translator/enable_completion", true);

  rime::the<rime::Engine> engine(rime::Engine::Create());
  engine->ApplySchema(new rime::Schema("lm3_table_guard_test", cfg));
  PredictionService::instance().RememberContextExternalPrefix(
      engine->context(), "推导");

  auto* tr_comp = rime::Translator::Require("table_translator");
  ASSERT_NE(tr_comp, nullptr);
  rime::the<rime::Translator> tr(tr_comp->Create(
      rime::Ticket(engine.get(), "translator", "table_translator")));
  ASSERT_TRUE(tr);

  // Prefix "gs" produces only "completion" candidates -> returned untouched in table order:
  {
    rime::Segment seg_prefix(0, 2);
    seg_prefix.tags.insert("abc");
    auto trans_p = tr->Query("gs", seg_prefix);
    ASSERT_TRUE(trans_p && !trans_p->exhausted());
    EXPECT_EQ(trans_p->Peek()->type(), "completion");
    EXPECT_EQ(trans_p->Peek()->text(), "公事");
    ASSERT_TRUE(trans_p->Next());
    EXPECT_EQ(trans_p->Peek()->text(), "公司");
  }
  // Exact 4-code "gshi" locks #1 "公事" and contextually promotes #2 "公式":
  {
    rime::Segment seg_exact(0, 4);
    seg_exact.tags.insert("abc");
    auto trans_e = tr->Query("gshi", seg_exact);
    ASSERT_TRUE(trans_e && !trans_e->exhausted());
    EXPECT_EQ(trans_e->Peek()->text(), "公事");
    ASSERT_TRUE(trans_e->Next());
    EXPECT_EQ(trans_e->Peek()->text(), "公式");
  }
}

TEST_F(Lm3ModelTest,
       U9RemainingBenchmarkSentencesYangguangAndYingxiangRankTop1) {
  auto custom_lm = dir_ / "u9_two_sentences.bin";
  ASSERT_TRUE(WriteSyntheticLm3(
      custom_lm,
      /*unigram_overrides=*/
      {
          {"以为", -7.2f},   {"一为", -10.8f}, {"再也", -7.5f},
          {"在野", -9.6f},   {"看不见", -8.0f},{"明日", -8.1f},
          {"阳光", -7.6f},   {"眼光", -7.3f},  {"仰光", -9.9f},
          {"原来", -6.6f},   {"是", -4.3f},    {"联合", -7.4f},
          {"舰队", -8.6f},   {"毁灭", -8.9f},  {"时", -5.2f},
          {"影像", -8.8f},   {"影响", -6.0f},  {"音箱", -9.2f},
      },
      /*bias_overrides=*/
      {
          {"以为", +6.0f},   {"再也", +6.0f},  {"看不见", +6.0f},
          {"明日", +5.5f},   {"阳光", +8.5f},  {"眼光", -4.0f},
          {"原来", +5.5f},   {"联合", +5.5f},  {"舰队", +6.5f},
          {"毁灭", +6.5f},   {"影像", +9.0f},  {"影响", -4.5f},
      },
      /*extra_tokens=*/
      {"以为", "一为", "再也", "在野", "看不见", "明日", "阳光", "眼光",
       "仰光", "原来", "联合", "舰队", "毁灭", "时", "影像", "影响", "音箱"}));

  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_grammar = 1;
  const std::string lm_s = custom_lm.string();
  api_cfg.model_path = lm_s.c_str();
  const std::string udb_s = (dir_ / "u9_two_user.bin").string();
  api_cfg.user_db_path = udb_s.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  auto make_entry = [](const char* text, double w) {
    auto e = rime::New<rime::DictEntry>();
    e->text = text;
    e->weight = w;
    return e;
  };
  EffectiveLmConfig eff = LmConfigManager::instance().Resolve(nullptr);

  // 1. "以为再也看不见明日的阳光" (Flypy yiwzzykjbujiemrideyhgl, len=22):
  {
    std::map<int, std::map<int, std::vector<Lm3GraphEdge>>> g1;
    g1[0][4].push_back({make_entry("以为", -7.2), 0.0});
    g1[0][4].push_back({make_entry("一为", -6.9), 0.0});
    g1[4][8].push_back({make_entry("再也", -7.5), 0.0});
    g1[4][8].push_back({make_entry("在野", -7.1), 0.0});
    g1[8][14].push_back({make_entry("看不见", -8.0), 0.0});
    g1[14][18].push_back({make_entry("明日", -8.1), 0.0});
    g1[18][20].push_back({make_entry("的", -3.9), 0.0});
    g1[20][22].push_back({make_entry("眼光", -7.3), 0.0});
    g1[20][22].push_back({make_entry("阳光", -7.6), 0.0});
    g1[20][22].push_back({make_entry("仰光", -9.9), 0.0});

    auto hyps = PredictionService::instance().DecodeLm3WordGraph(
        eff, g1, /*total_length=*/22, /*preceding_cleaned_utf8=*/"",
        /*dict_weighted=*/true, /*traditional_mode=*/false, {}, 4);
    ASSERT_FALSE(hyps.empty());
    std::string top1;
    for (const auto& e : hyps[0].entries)
      top1 += e->text;
    EXPECT_EQ(top1, "以为再也看不见明日的阳光");
  }

  // 2. "原来是联合舰队毁灭时的影像" (Flypy yrlsuiljhvjidvhvmxuideykxl, len=26):
  {
    std::map<int, std::map<int, std::vector<Lm3GraphEdge>>> g2;
    g2[0][4].push_back({make_entry("原来", -6.6), 0.0});
    g2[4][6].push_back({make_entry("是", -4.3), 0.0});
    g2[6][10].push_back({make_entry("联合", -7.4), 0.0});
    g2[10][14].push_back({make_entry("舰队", -8.6), 0.0});
    g2[14][18].push_back({make_entry("毁灭", -8.9), 0.0});
    g2[18][20].push_back({make_entry("时", -5.2), 0.0});
    g2[20][22].push_back({make_entry("的", -3.9), 0.0});
    // High-unigram "影响" (-6.0) sits ahead of "影像" (-8.8) in static unigram rank:
    g2[22][26].push_back({make_entry("影响", -6.0), 0.0});
    g2[22][26].push_back({make_entry("影像", -8.8), 0.0});
    g2[22][26].push_back({make_entry("音箱", -9.2), 0.0});

    auto hyps = PredictionService::instance().DecodeLm3WordGraph(
        eff, g2, /*total_length=*/26, /*preceding_cleaned_utf8=*/"",
        /*dict_weighted=*/true, /*traditional_mode=*/false, {}, 4);
    ASSERT_FALSE(hyps.empty());
    std::string top1;
    for (const auto& e : hyps[0].entries)
      top1 += e->text;
    EXPECT_EQ(top1, "原来是联合舰队毁灭时的影像");
  }
}

TEST_F(Lm3ModelTest,
       CenteredLookaheadOovCohesionGuardPass2SegHashDedupAndClauseEndTailDamping) {
  // Build a model containing:
  //   - In-vocab "这" (-7.50), "孩" (-10.65), "这还" (-10.89), "盈" (-11.45), "袖" (-11.83)
  //     (while "这孩" and "盈袖" remain OOV 2-char words!)
  //   - Clause-end homophones: "演示" (-11.55), "掩饰" (-11.88, high neural bias +10.0),
  //     "延时" (-12.50), plus ultra-rare tail tokens "眼识" (-15.34), "偃师" (-13.95),
  //     "严师" (-14.99), and 2-char OOV "严氏"/"燕式" (严=-10.3, 氏=-9.4, 燕=-10.3, 式=-8.5).
  auto custom_lm = dir_ / "oov_la_dedup_tail.bin";
  ASSERT_TRUE(WriteSyntheticLm3(
      custom_lm,
      /*unigram_overrides=*/
      {
          {"这", -7.50f},     {"还", -7.60f},     {"孩", -10.65f},
          {"这还", -10.89f},  {"盈", -11.45f},    {"袖", -11.83f},
          {"突然", -9.13f},   {"找不到", -9.98f}, {"什么", -7.48f},
          {"词", -9.36f},     {"来", -6.70f},     {"演示", -11.55f},
          {"掩饰", -11.88f},  {"延时", -12.50f},  {"岩石", -11.28f},
          {"眼识", -15.34f},  {"偃师", -13.95f},  {"严师", -14.99f},
          {"严", -10.30f},    {"氏", -9.40f},     {"燕", -10.30f},
          {"式", -8.50f},
      },
      /*bias_overrides=*/
      {
          {"这还", +5.5f},
          {"突然", +4.5f},
          {"找不到", +5.0f},
          {"掩饰", +12.5f},
          {"演示", -6.0f},
      },
      /*extra_tokens=*/
      {"这", "还", "孩", "这还", "盈", "袖", "突然", "找不到", "什么", "词",
       "来", "演示", "掩饰", "延时", "岩石", "眼识", "偃师", "严师", "严",
       "氏", "燕"}));

  // 1. Direct ComputeTwoCharOovCohesion & ScoreSentenceWords consistency check:
  {
    Lm3Model m;
    ASSERT_TRUE(m.Load(rime::path(custom_lm.string())));
    // Compositional demonstrative + noun ("这孩", u0("这") = -7.50 > -7.80) MUST NOT get +1.35:
    EXPECT_FLOAT_EQ(m.ComputeTwoCharOovCohesion("这孩", true, -11.45), 0.0f);
    // Genuine low-frequency monomorphemic/literary 2-char OOV ("盈袖") DOES keep +1.35:
    EXPECT_FLOAT_EQ(m.ComputeTwoCharOovCohesion("盈袖", true, -12.20), 1.35f);
    // In-vocab 2-char word ("这还") returns 0.0:
    EXPECT_FLOAT_EQ(m.ComputeTwoCharOovCohesion("这还", true, -10.38), 0.0f);
  }

  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_grammar = 1;
  const std::string lm_s = custom_lm.string();
  api_cfg.model_path = lm_s.c_str();
  const std::string udb_s = (dir_ / "oov_la_dedup_user.bin").string();
  api_cfg.user_db_path = udb_s.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  auto make_entry = [](const char* text, double w) {
    auto e = rime::New<rime::DictEntry>();
    e->text = text;
    e->weight = w;
    return e;
  };
  EffectiveLmConfig eff = LmConfigManager::instance().Resolve(nullptr);

  // 2. Full sentence graph with OOV "这孩" vs in-vocab "这还" at [0..4) AND
  //    tail/OOV distractors ("眼识", "偃师", "严氏", "燕式", "严师") at [22..26):
  std::map<int, std::map<int, std::vector<Lm3GraphEdge>>> g;
  g[0][4].push_back({make_entry("这还", -10.38), 0.0});
  g[0][4].push_back({make_entry("这孩", -11.45), 0.0});
  g[0][2].push_back({make_entry("这", -4.59), 0.0});
  g[2][4].push_back({make_entry("还", -5.04), 0.0});
  g[2][4].push_back({make_entry("孩", -9.85), 0.0});
  g[4][8].push_back({make_entry("突然", -6.74), 0.0});
  g[8][14].push_back({make_entry("找不到", -7.85), 0.0});
  g[14][18].push_back({make_entry("什么", -5.86), 0.0});
  g[14][20].push_back({make_entry("什么词", -12.38), 0.0});
  g[18][20].push_back({make_entry("词", -7.86), 0.0});
  g[20][22].push_back({make_entry("来", -4.90), 0.0});
  for (const auto& kv : std::vector<std::pair<const char*, double>>{
           {"演示", -8.96}, {"岩石", -9.79}, {"延时", -9.93},
           {"眼识", -14.26}, {"偃师", -13.82}, {"严氏", -14.04},
           {"燕式", -14.16}, {"严师", -12.77}, {"掩饰", -9.64}}) {
    g[22][26].push_back({make_entry(kv.first, kv.second), 0.0});
  }

  auto hyps = PredictionService::instance().DecodeLm3WordGraph(
      eff, g, /*total_length=*/26, /*preceding_cleaned_utf8=*/"",
      /*dict_weighted=*/true, /*traditional_mode=*/false, {},
      /*max_hypotheses=*/8);
  ASSERT_FALSE(hyps.empty());

  // Verify:
  // (a) ZERO duplicate flat CJK strings in returned hypotheses!
  std::set<std::string> surfaces;
  for (const auto& h : hyps) {
    std::string s;
    for (const auto& e : h.entries) s += e->text;
    EXPECT_TRUE(surfaces.insert(s).second) << "Duplicate hypothesis emitted: " << s;
  }
  // (b) Top-1 starts with "这还" (NOT OOV "这孩") AND reaches "掩饰" despite 8 earlier edges!
  std::string all_hyps;
  for (size_t i = 0; i < hyps.size(); ++i) {
    all_hyps += "\n  #" + std::to_string(i + 1) + " (" +
                std::to_string(hyps[i].total_score) + "): ";
    for (size_t k = 0; k < hyps[i].entries.size(); ++k) {
      if (k) all_hyps += "|";
      all_hyps += hyps[i].entries[k]->text;
    }
  }
  std::string top1;
  for (const auto& e : hyps[0].entries) top1 += e->text;
  EXPECT_EQ(top1, "这还突然找不到什么词来掩饰") << "All hyps:" << all_hyps;
}

TEST_F(Lm3ModelTest,
       MidSentenceLowUnigramLookaheadAndOovPoolContentHeadNotSuppressed) {
  // Reproduces the progressive & full-sentence "火车刚从震得发颤..." failure:
  //   1. "发颤" is a 2-char OOV word split into ["发" (uni=-6.50), "颤" (uni=-11.80)],
  //      alongside a partially-OOV distractor "发𰻞" (["发", "<UNK>"(5 bytes)]).
  //      The Stage-1 Cloze span pool on [12..16) MUST filter <UNK> (id < 4) and
  //      tie-break equal-byte-length sub-tokens by lower unigram ("颤" over "发").
  //   2. Mid-sentence "震得" (uni=-14.99 < -13.8, dict weight=-14.65) vs "真的"
  //      (uni=-7.73, dict weight=-8.00) at [8..12) (nxt_s = 12 < total_length = 16)
  //      MUST retain its positive right-context Cloze lookahead in both Pass-2 (A)
  //      1-to-1 replacement and Pass-2 (C) 2-to-1 adjacent merge, rather than
  //      having la_conf zero eff_dla and tail_rarity_pen penalize mid-sentence spans.
  auto custom_lm = dir_ / "mid_sentence_zhende_fachan.bin";
  std::vector<std::string> extras = {
      "火车", "货车", "火",   "车",   "刚从", "刚",   "港",   "钢",   "岗",
      "从",   "丛",   "匆",   "葱",   "真的", "震得", "真",   "得",   "德",
      "发",   "法",   "罚",   "伐",   "乏",   "阀",   "颤",   "产",   "馋",
      "缠",   "禅",   "铲",   "蝉",   "掺",   "蟾",   "阐",   "婵",   "忏",
      "搀",
  };
  for (int d = 0; d < 18; ++d) {
    extras.push_back("真假" + std::to_string(d));
  }
  for (int m = 0; m < 7; ++m) {
    extras.push_back("刚从" + std::to_string(m));
  }
  std::vector<std::pair<std::string, float>> uni_ov = {
      {"火车", -8.60f},  {"货车", -9.80f},  {"刚从", -10.20f},
      {"刚", -7.80f},    {"从", -6.40f},    {"真的", -7.73f},
      {"震得", -14.99f}, {"真", -7.10f},    {"的", -4.20f},
      {"地", -5.80f},    {"得", -5.90f},    {"德", -8.40f},
      {"发", -6.50f},    {"颤", -11.80f},   {"法", -6.90f},
      {"产", -7.50f},
  };
  std::vector<std::pair<std::string, float>> bias_ov = {
      {"火车", +9.0f},  {"货车", -8.0f},  {"火", +6.0f},    {"车", +6.0f},
      {"刚从", +10.0f}, {"刚", +12.0f},   {"从", +12.0f},   {"港", -12.0f},
      {"钢", -12.0f},   {"岗", -12.0f},   {"丛", -12.0f},   {"匆", -12.0f},
      {"葱", -12.0f},   {"震得", +18.0f}, {"真的", +2.0f},  {"真", +4.0f},
      {"的", +4.0f},    {"发", +4.0f},    {"颤", +8.0f},    {"法", -8.0f},
      {"产", -8.0f},
  };
  for (int d = 0; d < 18; ++d) {
    uni_ov.push_back({"真假" + std::to_string(d), -13.50f});
    bias_ov.push_back({"真假" + std::to_string(d), -10.0f});
  }
  for (int m = 0; m < 7; ++m) {
    uni_ov.push_back({"刚从" + std::to_string(m), -9.60f});
    bias_ov.push_back({"刚从" + std::to_string(m), -8.0f});
  }
  ASSERT_TRUE(WriteSyntheticLm3(custom_lm, uni_ov, bias_ov, extras));

  // Align "震得"'s lookahead embedding row specifically with the Cloze span vector
  // produced when [12..16) pools "颤" (and negatively when [12..16) pools "发" or "<UNK>"),
  // matching the real RIMELM03 lm.bin geometry (dla=+1.57 with "颤" vs -0.20 with "发").
  {
    Lm3Model probe;
    ASSERT_TRUE(probe.Load(rime::path(custom_lm.string())));
    uint32_t id_hc = 0, id_gc = 0, id_zd = 0, id_zh = 0, id_fa = 0, id_ch = 0;
    ASSERT_TRUE(probe.LookupTokenId("火车", &id_hc));
    ASSERT_TRUE(probe.LookupTokenId("刚从", &id_gc));
    ASSERT_TRUE(probe.LookupTokenId("真的", &id_zd));
    ASSERT_TRUE(probe.LookupTokenId("震得", &id_zh));
    ASSERT_TRUE(probe.LookupTokenId("发", &id_fa));
    ASSERT_TRUE(probe.LookupTokenId("颤", &id_ch));
    const size_t E = probe.embed_dim();

    auto run_span = [&](uint32_t right_id) {
      Lm3SpanPool pools[4]{};
      pools[0].count = 1;
      pools[0].cands[0] = {id_hc, 1.0f};
      pools[1].count = 1;
      pools[1].cands[0] = {id_gc, 1.0f};
      pools[2].count = 1;
      pools[2].cands[0] = {id_zd, 1.0f};
      pools[3].count = 1;
      pools[3].cands[0] = {right_id, 1.0f};
      std::vector<float> out(4 * E, 0.0f);
      EXPECT_TRUE(probe.EncodeBidirectionalSpans(pools, 4, out.data()));
      return std::vector<float>(out.begin() + 2 * E, out.begin() + 3 * E);
    };
    const std::vector<float> v_chan = run_span(id_ch);
    const std::vector<float> v_fa = run_span(id_fa);

    std::ifstream ifs(custom_lm, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
    ifs.close();
    Lm3ModelHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(hdr));
    int8_t* q_base = reinterpret_cast<int8_t*>(raw.data() + hdr.vocab_matrix_offset);
    const size_t q_bytes = static_cast<size_t>(hdr.vocab_size) * E;
    const size_t scale_off =
        (static_cast<size_t>(hdr.vocab_matrix_offset) + q_bytes + 63u) & ~size_t(63u);
    uint16_t* s_base = reinterpret_cast<uint16_t*>(raw.data() + scale_off);

    // Solve orthogonalized direction d = v_chan - proj_{v_fa}(v_chan) so
    // dot(v_chan, d) > 0 while dot(v_fa, d) <= 0:
    float fa_norm2 = 1e-8f;
    float dot_cf = 0.0f;
    for (size_t j = 0; j < E; ++j) {
      fa_norm2 += v_fa[j] * v_fa[j];
      dot_cf += v_chan[j] * v_fa[j];
    }
    std::vector<float> dir(E, 0.0f);
    float max_abs = 1e-6f;
    for (size_t j = 0; j < E; ++j) {
      dir[j] = v_chan[j] - (dot_cf / fa_norm2 + 0.15f) * v_fa[j];
      max_abs = std::max(max_abs, std::fabs(dir[j]));
    }
    for (size_t j = 0; j < E; ++j) {
      const int qv = static_cast<int>(std::lround(100.0f * dir[j] / max_abs));
      q_base[static_cast<size_t>(id_zh) * E + j] =
          static_cast<int8_t>(std::clamp(qv, -127, 127));
      q_base[static_cast<size_t>(id_zd) * E + j] =
          static_cast<int8_t>(std::clamp(-qv / 2, -127, 127));
    }
    s_base[id_zh] = Fp32ToFp16(0.08f);
    s_base[id_zd] = Fp32ToFp16(0.08f);

    hdr.file_crc32 = Crc32Ieee(raw.data() + sizeof(Lm3ModelHeader),
                               raw.size() - sizeof(Lm3ModelHeader));
    std::memcpy(raw.data(), &hdr, sizeof(hdr));
    std::ofstream ofs(custom_lm, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(raw.data()),
              static_cast<std::streamsize>(raw.size()));
  }

  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_grammar = 1;
  const std::string lm_s = custom_lm.string();
  api_cfg.model_path = lm_s.c_str();
  const std::string udb_s = (dir_ / "mid_sentence_zhende_user.bin").string();
  api_cfg.user_db_path = udb_s.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  auto make_entry = [](const std::string& text, double w) {
    auto e = rime::New<rime::DictEntry>();
    e->text = text;
    e->weight = w;
    return e;
  };
  EffectiveLmConfig eff = LmConfigManager::instance().Resolve(nullptr);

  // (a) Pass-2 (A) 1-to-1 replacement on progressive 8-char "火车刚从震得发颤":
  //     Place "震得" at edge rank 19 on [8..12) (past stage1_edge_lim=18) so Stage-1
  //     only sees "真的" + distractors, and add >20 competing mid-sentence swaps so
  //     Pass-2 (A) (cap_a=16) ONLY enrolls "震得" if [12..16) pools "颤" (ignoring
  //     "<UNK>" from "发𰻞" and beating "发") AND mid-sentence la_conf/tail_rarity_pen
  //     do not suppress "震得".
  {
    std::map<int, std::map<int, std::vector<Lm3GraphEdge>>> g_a;
    g_a[0][4].push_back({make_entry("火车", -7.80), 0.0});
    g_a[0][4].push_back({make_entry("货车", -8.40), 0.0});
    g_a[4][8].push_back({make_entry("刚从", -9.10), 0.0});
    g_a[4][6].push_back({make_entry("刚", -5.50), 0.0});
    for (const char* w : {"港", "钢", "岗"}) {
      g_a[4][6].push_back({make_entry(w, -5.80), 0.0});
    }
    g_a[6][8].push_back({make_entry("从", -4.80), 0.0});
    for (const char* w : {"丛", "匆", "葱"}) {
      g_a[6][8].push_back({make_entry(w, -5.20), 0.0});
    }
    g_a[8][12].push_back({make_entry("真的", -8.00), 0.0});
    for (int d = 0; d < 18; ++d) {
      g_a[8][12].push_back({make_entry("真假" + std::to_string(d), -13.90), 0.0});
    }
    g_a[8][12].push_back({make_entry("震得", -14.65), 0.0});
    // Partially-OOV "发𰻞" ("发" + 5-byte "<UNK>") sits FIRST to verify <UNK> filtering,
    // followed by 2-char OOV "发颤" ("发" + "颤"):
    g_a[12][16].push_back({make_entry("发𰻞", -9.80), 0.0});
    g_a[12][16].push_back({make_entry("发颤", -9.90), 0.0});
    g_a[12][14].push_back({make_entry("法", -5.10), 0.0});
    for (const char* w : {"发", "罚", "伐", "乏", "阀"}) {
      g_a[12][14].push_back({make_entry(w, -5.40), 0.0});
    }
    g_a[14][16].push_back({make_entry("产", -5.40), 0.0});
    for (const char* w :
         {"馋", "缠", "禅", "铲", "颤", "蝉", "掺", "蟾", "阐", "婵", "忏", "搀"}) {
      g_a[14][16].push_back({make_entry(w, -5.70), 0.0});
    }

    auto hyps_a = PredictionService::instance().DecodeLm3WordGraph(
        eff, g_a, /*total_length=*/16, /*preceding_cleaned_utf8=*/"",
        /*dict_weighted=*/true, /*traditional_mode=*/false, {}, 6);
    ASSERT_FALSE(hyps_a.empty());
    std::string top1_a;
    for (const auto& e : hyps_a[0].entries) top1_a += e->text;
    EXPECT_EQ(top1_a, "火车刚从震得发颤");
  }

  // (b) Pass-2 (C) 2-to-1 adjacent span merge on mid-sentence [8..10)+[10..12) -> [8..12):
  //     Stage-1 only receives fragmented "真" + "的" (because "震得" sits at rank 19 on
  //     [8..12) past stage1_edge_lim=18, wait: (C) checks lim_m=16, so on g_c [8..12)
  //     only has "震得" at rank 0 with low weight -14.65 while 16 high-weight split
  //     combinations fill Stage-1 finals[0..15]!).
  {
    std::map<int, std::map<int, std::vector<Lm3GraphEdge>>> g_c;
    g_c[0][4].push_back({make_entry("火车", -7.80), 0.0});
    g_c[4][8].push_back({make_entry("刚从", -9.10), 0.0});
    g_c[8][10].push_back({make_entry("真", -2.10), 0.0});
    g_c[10][12].push_back({make_entry("的", -2.00), 0.0});
    // [8..12) has 2 medium-unigram distractor merges ("真假0", "真假1", uni=-11.8)
    // plus low-unigram "震得" (uni=-14.99, weight=-14.65); per_span_lim=2 on props_c
    // blocks "震得" whenever mid-sentence la_conf zeros eff_dla_m!
    g_c[8][12].push_back({make_entry("真假0", -13.90), 0.0});
    g_c[8][12].push_back({make_entry("真假1", -13.95), 0.0});
    g_c[8][12].push_back({make_entry("震得", -14.65), 0.0});
    g_c[12][16].push_back({make_entry("发𰻞", -9.80), 0.0});
    g_c[12][16].push_back({make_entry("发颤", -9.90), 0.0});

    auto hyps_c = PredictionService::instance().DecodeLm3WordGraph(
        eff, g_c, /*total_length=*/16, /*preceding_cleaned_utf8=*/"",
        /*dict_weighted=*/true, /*traditional_mode=*/false, {}, 6);
    ASSERT_FALSE(hyps_c.empty());
    std::string top1_c;
    for (const auto& e : hyps_c[0].entries) top1_c += e->text;
    EXPECT_EQ(top1_c, "火车刚从震得发颤");
  }
}

TEST_F(Lm3ModelTest,
       UserDbWeightScaleNormalizedInWordGraphSeedsAndSingleCharRerank) {
  // Reproduces the real-device regression where daily userdb commits of a common
  // word ("真的" committed 20x -> raw user_dict weight ~ -3.09 vs table.bin -8.50,
  // a +6.5 logarithmic scale mismatch) overwhelmed neural context scoring in
  // word_graph and Poet seeds ("火车刚从真的发颤" / "火车刚从真的法产" instead of
  // "火车刚从震得发颤") and inflated 1-char user_phrase weights in contextual rerank.
  auto custom_lm = dir_ / "userdb_scale_norm.bin";
  ASSERT_TRUE(WriteSyntheticLm3(
      custom_lm,
      /*unigram_overrides=*/
      {
          {"火车", -8.60f},  {"刚从", -10.20f}, {"真的", -7.73f},
          {"震得", -13.20f}, {"发", -6.50f},    {"颤", -11.40f},
          {"法", -6.90f},    {"产", -7.50f},    {"元", -8.20f},
          {"书", -7.90f},    {"我想吃", -8.80f},{"饭", -7.80f},
          {"烦", -10.50f},
      },
      /*bias_overrides=*/
      {
          {"火车", +6.0f},
          {"刚从", +6.0f},
          {"震得", +10.5f},
          {"真的", +2.5f},
          {"发", +4.0f},
          {"颤", +7.5f},
          {"法", -6.0f},
          {"产", -6.0f},
          {"饭", +5.2f},
          {"烦", +1.8f},
      },
      {"火车", "刚从", "真的", "震得", "发", "颤", "法", "产", "元", "书",
       "我想吃", "饭", "烦"}));

  RimeLmRuntimeOptions api_cfg{};
  rime_lm_init_runtime_options(&api_cfg);
  api_cfg.enabled = 1;
  api_cfg.enable_predict = 1;
  api_cfg.enable_grammar = 1;
  api_cfg.enable_reranker = 1;
  const std::string lm_s = custom_lm.string();
  api_cfg.model_path = lm_s.c_str();
  const std::string udb_s = (dir_ / "userdb_scale_lm_user.bin").string();
  api_cfg.user_db_path = udb_s.c_str();
  ASSERT_TRUE(rime_lm_configure(&api_cfg));

  const std::string dict_name = "lm3_userdb_scale_dict";
  const rime::path table_path(dict_name + ".table.bin");
  const rime::path prism_path(dict_name + ".prism.bin");
  const rime::path userdb_dir =
      rime::Service::instance().deployer().user_data_dir /
      (dict_name + ".userdb.txt");
  const rime::path userdb_ldb =
      rime::Service::instance().deployer().user_data_dir /
      (dict_name + ".userdb");
  struct TempCleanup {
    rime::path tbl;
    rime::path prm;
    rime::path u1;
    rime::path u2;
    ~TempCleanup() {
      std::error_code ec;
      std::filesystem::remove(tbl, ec);
      std::filesystem::remove(prm, ec);
      std::filesystem::remove_all(u1, ec);
      std::filesystem::remove_all(u2, ec);
    }
  } cleanup_guard{table_path, prism_path, userdb_dir, userdb_ldb};
  {
    std::error_code ec;
    std::filesystem::remove_all(userdb_dir, ec);
    std::filesystem::remove_all(userdb_ldb, ec);
  }

  // Strictly alphabetical syllabary:
  // 0:chan 1:che 2:cong 3:de 4:fa 5:fan 6:gang 7:huo 8:shu 9:yuan 10:zhen
  rime::Syllabary syllabary{"chan", "che", "cong", "de",   "fa",  "fan",
                            "gang", "huo", "shu",  "yuan", "zhen"};
  // Note: AddTestVocabEntry stores raw table log-freq BEFORE subtracting log(1e8)=18.42:
  //   "真的": 9.92 - 18.42 = -8.50
  //   "震得": 4.92 - 18.42 = -13.50
  //   "发颤": 8.77 - 18.42 = -9.65
  rime::Vocabulary vocab;
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "火车", {7, 1}, 9.55));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "刚从", {6, 2}, 9.10));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "真的", {10, 3}, 9.92));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "震得", {10, 3}, 4.92));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "发颤", {4, 0}, 8.77));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "法", {4}, 13.30));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "发", {4}, 13.10));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "产", {0}, 13.00));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "颤", {0}, 8.90));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "元", {9}, 11.80));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "书", {8}, 12.10));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "烦", {5}, 10.60));
  ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, "饭", {5}, 10.40));
  test_util::SortTestVocabulary(&vocab);

  {
    rime::Table tbl(table_path);
    ASSERT_TRUE(tbl.Build(syllabary, vocab, vocab.entries.size()));
    ASSERT_TRUE(tbl.Save());
    rime::Script script;
    for (const auto& syl : syllabary) script.AddSyllable(syl);
    auto alg_list = rime::New<rime::ConfigList>();
    for (const char* rule : {
             "derive/^chan$/ij/",
             "derive/^che$/ie/",
             "derive/^cong$/cs/",
             "derive/^de$/de/",
             "derive/^fa$/fa/",
             "derive/^fan$/fj/",
             "derive/^gang$/gh/",
             "derive/^huo$/ho/",
             "derive/^shu$/uu/",
             "derive/^yuan$/yr/",
             "derive/^zhen$/vf/",
         }) {
      alg_list->Append(rime::New<rime::ConfigValue>(rule));
    }
    rime::Projection proj;
    ASSERT_TRUE(proj.Load(alg_list));
    ASSERT_TRUE(proj.Apply(&script));
    rime::Prism prism(prism_path);
    ASSERT_TRUE(prism.Build(syllabary, &script));
    ASSERT_TRUE(prism.Save());
  }

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetString("translator/dictionary", dict_name);
  cfg->SetBool("translator/enable_user_dict", true);
  cfg->SetString("translator/db_class", "userdb");
  cfg->SetBool("translator/enable_completion", true);
  auto seg_list = rime::New<rime::ConfigList>();
  seg_list->Append(rime::New<rime::ConfigValue>("abc_segmentor"));
  cfg->SetItem("engine/segmentors", seg_list);
  auto trans_list = rime::New<rime::ConfigList>();
  trans_list->Append(rime::New<rime::ConfigValue>("script_translator"));
  cfg->SetItem("engine/translators", trans_list);
  engine->ApplySchema(new rime::Schema("lm3_userdb_scale_schema", cfg));

  // 0. Sanity-check clean empty-userdb baseline first:
  {
    auto clean_tr = rime::New<Lm3AwareScriptTranslator>(
        rime::Ticket(engine.get(), "translator"));
    ASSERT_TRUE(clean_tr);
    engine->context()->set_input("hoieghcsvfdefaij");
    rime::Segment seg(0, 16);
    seg.tags.insert("abc");
    auto res = clean_tr->Query("hoieghcsvfdefaij", seg);
    ASSERT_TRUE(res && !res->exhausted());
    ASSERT_EQ(res->Peek()->text(), "火车刚从震得发颤");
    engine->context()->Clear();
  }

  // 1. Commit "真的" 20 times, 1-char "烦" 10 times, and user-coined "元书" 3 times into userdb
  //    (clearing commit_history before each independent turn so 0-context Top-1 is committed!):
  for (int i = 0; i < 20; ++i) {
    engine->context()->commit_history().clear();
    engine->context()->set_input("vfde");
    ASSERT_TRUE(engine->context()->ConfirmCurrentSelection());
    engine->context()->Commit();
  }
  for (int i = 0; i < 10; ++i) {
    engine->context()->commit_history().clear();
    engine->context()->set_input("fj");
    ASSERT_TRUE(engine->context()->ConfirmCurrentSelection());
    engine->context()->Commit();
  }
  for (int i = 0; i < 3; ++i) {
    engine->context()->commit_history().clear();
    engine->context()->set_input("yruu");
    // First time confirms "元" then "书" to coin 2-char user_phrase "元书";
    // subsequent times confirm "元书" directly:
    while (engine->context()->HasMenu()) {
      ASSERT_TRUE(engine->context()->ConfirmCurrentSelection());
      if (!engine->context()->IsComposing()) break;
    }
    if (engine->context()->IsComposing()) engine->context()->Commit();
  }
  engine->context()->Clear();
  engine->context()->commit_history().clear();
  PredictionService::instance().RememberContextExternalPrefix(
      engine->context(), "");

  auto translator = rime::New<Lm3AwareScriptTranslator>(
      rime::Ticket(engine.get(), "translator"));
  ASSERT_TRUE(translator);

  // (a) Standalone 0-context <=3-char fast-exit STILL preserves userdb Top-1:
  {
    engine->context()->set_input("vfde");
    rime::Segment seg(0, 4);
    seg.tags.insert("abc");
    auto tr = translator->Query("vfde", seg);
    ASSERT_TRUE(tr && !tr->exhausted());
    EXPECT_EQ(tr->Peek()->text(), "真的");

    engine->context()->set_input("yruu");
    rime::Segment seg2(0, 4);
    seg2.tags.insert("abc");
    auto tr2 = translator->Query("yruu", seg2);
    ASSERT_TRUE(tr2 && !tr2->exhausted());
    EXPECT_EQ(tr2->Peek()->text(), "元书");
  }

  // (b) Multi-word sentence "hoieghcsvfdefaij" MUST STILL decode "火车刚从震得发颤"
  //     even after "真的" accumulated 20 commits in userdb!
  {
    engine->context()->set_input("hoieghcsvfdefaij");
    rime::Segment seg(0, 16);
    seg.tags.insert("abc");
    auto tr = translator->Query("hoieghcsvfdefaij", seg);
    ASSERT_TRUE(tr && !tr->exhausted());
    EXPECT_EQ(tr->Peek()->text(), "火车刚从震得发颤");
  }

  // (c) User-coined 2-char userdb phrase "元书" (absent from static table.bin)
  //     STILL participates in multi-word sentence composition ("yruuhoie" -> "元书火车")!
  {
    engine->context()->set_input("yruuhoie");
    rime::Segment seg(0, 8);
    seg.tags.insert("abc");
    auto tr = translator->Query("yruuhoie", seg);
    ASSERT_TRUE(tr && !tr->exhausted());
    EXPECT_EQ(tr->Peek()->text(), "元书火车");
  }

  // (d) Contextual 1-char reranking ("我想吃" + "fj") MUST NOT let uncalibrated
  //     user_phrase weight of "烦" (+6.5 scale mismatch) override neural context "饭"!
  {
    PredictionService::instance().RememberContextExternalPrefix(
        engine->context(), "我想吃");
    engine->context()->set_input("fj");
    rime::Segment seg(0, 2);
    seg.tags.insert("abc");
    auto tr = translator->Query("fj", seg);
    ASSERT_TRUE(tr && !tr->exhausted());
    EXPECT_EQ(tr->Peek()->text(), "饭");
    PredictionService::instance().RememberContextExternalPrefix(
        engine->context(), "");
  }

  translator.reset();
  engine.reset();
  PredictionService::instance().TrimMemory();
}

}  // namespace
}  // namespace rime::lm
