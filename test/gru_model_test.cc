// Copyright RIME Developers. Distributed under the BSD License.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "gru_model.h"
#include "lm_test_helpers.h"

namespace rime::lm {
namespace {

class GruModelTest : public testing::Test {
 protected:
  void SetUp() override {
    const auto* info = testing::UnitTest::GetInstance()->current_test_info();
    dir_ = std::filesystem::current_path() /
           (std::string("gru_test_") + info->name());
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_, ec);
    model_path_ = dir_ / "synthetic_lm.bin";
    ASSERT_TRUE(test_util::WriteSyntheticLmBin(model_path_));
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  std::filesystem::path dir_;
  std::filesystem::path model_path_;
};

TEST_F(GruModelTest, CrossBackendParityScalarNeonAndDotProd) {
  GruModel model;
  ASSERT_TRUE(model.Load(rime::path(model_path_.string())));

  const std::vector<std::string> contexts = {"", "我", "今天天气",
                                             "中国，北京"};
  for (const auto& ctx : contexts) {
    ASSERT_TRUE(model.SetKernelBackendForTesting(KernelBackend::kScalar));
    model.ClearContextCache();
    const float* scalar_logits = nullptr;
    size_t v_sz = 0;
    ASSERT_TRUE(model.ComputeLogitsForContext(ctx, &scalar_logits, &v_sz));
    std::vector<float> ref(scalar_logits, scalar_logits + v_sz);

    if (model.SetKernelBackendForTesting(KernelBackend::kNeonBaseline)) {
      model.ClearContextCache();
      const float* neon_logits = nullptr;
      size_t v_neon = 0;
      ASSERT_TRUE(model.ComputeLogitsForContext(ctx, &neon_logits, &v_neon));
      ASSERT_EQ(v_neon, v_sz);
      float max_diff = 0.0f;
      for (size_t i = 0; i < v_sz; ++i) {
        max_diff = std::max(max_diff, std::fabs(neon_logits[i] - ref[i]));
      }
      EXPECT_LT(max_diff, 1e-4f)
          << "NeonBaseline vs Scalar mismatch on " << ctx;
    }

    if (model.SetKernelBackendForTesting(KernelBackend::kNeonDotProd)) {
      model.ClearContextCache();
      const float* dp_logits = nullptr;
      size_t v_dp = 0;
      ASSERT_TRUE(model.ComputeLogitsForContext(ctx, &dp_logits, &v_dp));
      ASSERT_EQ(v_dp, v_sz);
      float max_diff = 0.0f;
      for (size_t i = 0; i < v_sz; ++i) {
        max_diff = std::max(max_diff, std::fabs(dp_logits[i] - ref[i]));
      }
      EXPECT_LT(max_diff, 1e-4f) << "NeonDotProd vs Scalar mismatch on " << ctx;
    }
  }
}

TEST_F(GruModelTest, EmbeddedS2tT2sPhraseOverridesAndSmpPassthrough) {
  GruModel model;
  ASSERT_TRUE(model.Load(rime::path(model_path_.string())));
  ASSERT_TRUE(model.HasS2tTable());

  // Phrase-level disambiguation overrides (头发->頭髮, 后面->後面, 吃面->吃麵,
  // 干净->乾淨).
  EXPECT_EQ(model.ConvertS2T("头发"), "頭髮");
  EXPECT_EQ(model.ConvertS2T("后面"), "後面");
  EXPECT_EQ(model.ConvertS2T("吃面"), "吃麵");
  EXPECT_EQ(model.ConvertS2T("干净"), "乾淨");

  // Many-to-one T2S (發/髮 -> 发).
  EXPECT_EQ(model.ConvertT2S("頭髮"), "头发");
  EXPECT_EQ(model.ConvertT2S("出發"), "出发");
  EXPECT_TRUE(model.LooksTraditional("頭髮"));
  EXPECT_FALSE(model.LooksTraditional("头发"));

  // SMP Extension-B codepoint U+20000 (𠀀, UTF-8 F0 A0 80 80) MUST NOT be
  // truncated to uint16_t!
  const std::string smp_char = "\xF0\xA0\x80\x80";
  const std::string mixed_simp = "头发" + smp_char + "国";
  const std::string mixed_trad = model.ConvertS2T(mixed_simp);
  EXPECT_EQ(mixed_trad, "頭髮" + smp_char + "國");
  EXPECT_EQ(model.ConvertT2S(mixed_trad), "头发" + smp_char + "国");
}

TEST_F(GruModelTest, ContextCachePrefixReuseOovCohesionAndTrimUnload) {
  GruModel model;
  ASSERT_TRUE(model.Load(rime::path(model_path_.string())));
  EXPECT_FALSE(
      model.has_arena());  // Lazy allocation: 0 Arena before first query!

  bool created = false;
  const auto* slot1 = model.EnsureContextCached("今天", true, &created);
  ASSERT_NE(slot1, nullptr);
  EXPECT_TRUE(created);
  EXPECT_TRUE(model.has_arena());

  // Second query hits cache directly.
  const auto* slot2 = model.EnsureContextCached("今天", true, &created);
  EXPECT_EQ(slot1, slot2);
  EXPECT_FALSE(created);

  // When allow_new_compute == false on uncached context, returns nullptr
  // cleanly.
  const auto* miss = model.EnsureContextCached("北京", false, &created);
  EXPECT_EQ(miss, nullptr);
  EXPECT_FALSE(created);

  // OOV multi-char word uses first-char conditional dot + cohesion-calibrated
  // tail.
  const WordScoreResult oov = model.ScoreWord(slot1, "天书", 2.8f);
  EXPECT_FALSE(oov.in_vocab);
  EXPECT_TRUE(std::isfinite(oov.cond_logp));
  EXPECT_TRUE(std::isfinite(oov.unigram_logp));
  // With kappa_cohesion = +2.8, OOV 2-char word is NOT brutally penalized by
  // raw unigram.
  const WordScoreResult oov_no_coh = model.ScoreWord(slot1, "天书", 0.0f);
  EXPECT_GT(oov.cond_logp, oov_no_coh.cond_logp + 2.0f);

  // Unload frees the 192 KB Arena cleanly.
  model.Unload();
  EXPECT_FALSE(model.IsLoaded());
  EXPECT_FALSE(model.has_arena());
}

TEST_F(GruModelTest, CorruptedTruncatedOrBadCrcModelRejectedGracefully) {
  // 1. Flipped byte (CRC mismatch)
  auto bad_crc_path = dir_ / "bad_crc.bin";
  std::filesystem::copy_file(model_path_, bad_crc_path);
  {
    std::fstream f(bad_crc_path,
                   std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(200);
    char b = 0;
    f.read(&b, 1);
    b ^= 0x55;
    f.seekp(200);
    f.write(&b, 1);
  }
  GruModel m1;
  EXPECT_FALSE(m1.Load(rime::path(bad_crc_path.string())));
  EXPECT_FALSE(m1.IsLoaded());

  // 2. Truncated file
  auto trunc_path = dir_ / "trunc.bin";
  std::filesystem::copy_file(model_path_, trunc_path);
  std::filesystem::resize_file(trunc_path, 512);
  GruModel m2;
  EXPECT_FALSE(m2.Load(rime::path(trunc_path.string())));

  // 3. Bad magic
  auto bad_magic_path = dir_ / "bad_magic.bin";
  std::filesystem::copy_file(model_path_, bad_magic_path);
  {
    std::fstream f(bad_magic_path,
                   std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(0);
    f.write("BADMAGIC", 8);
  }
  GruModel m3;
  EXPECT_FALSE(m3.Load(rime::path(bad_magic_path.string())));
}

TEST_F(GruModelTest, OverlappingSectionsUnsortedS2tAndMissingFlagsRejected) {
  auto load_bytes = [](const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };
  auto write_with_crc = [](const std::filesystem::path& p,
                           std::vector<uint8_t> bytes) {
    LmModelHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    hdr.file_crc32 = Crc32Ieee(bytes.data() + sizeof(LmModelHeader),
                               bytes.size() - sizeof(LmModelHeader));
    std::memcpy(bytes.data(), &hdr, sizeof(hdr));
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  };

  // 1. Overlapping sections (norm_offset aliases proj_out_offset) with valid
  // CRC.
  {
    auto bytes = load_bytes(model_path_);
    LmModelHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    hdr.norm_offset = hdr.proj_out_offset;
    std::memcpy(bytes.data(), &hdr, sizeof(hdr));
    auto p = dir_ / "overlap.bin";
    write_with_crc(p, std::move(bytes));
    GruModel m;
    EXPECT_FALSE(m.Load(rime::path(p.string())));
  }

  // 2. Unsorted s2t_pairs table with valid CRC.
  {
    auto bytes = load_bytes(model_path_);
    LmModelHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    ASSERT_GE(hdr.s2t_pair_count, 2u);
    auto* pairs =
        reinterpret_cast<LmCharMapPair*>(bytes.data() + hdr.s2t_table_offset);
    std::swap(pairs[0], pairs[1]);
    auto p = dir_ / "unsorted_s2t.bin";
    write_with_crc(p, std::move(bytes));
    GruModel m;
    EXPECT_FALSE(m.Load(rime::path(p.string())));
  }

  // 3. Missing required WeightTied flag with valid CRC.
  {
    auto bytes = load_bytes(model_path_);
    LmModelHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    hdr.flags &= ~kLmFlagWeightTied;
    std::memcpy(bytes.data(), &hdr, sizeof(hdr));
    auto p = dir_ / "bad_flags.bin";
    write_with_crc(p, std::move(bytes));
    GruModel m;
    EXPECT_FALSE(m.Load(rime::path(p.string())));
  }
}

TEST_F(GruModelTest,
       PredictTopKUsesIncrementalPredAnchorWithoutEvictingContextCache) {
  GruModel model;
  ASSERT_TRUE(model.Load(rime::path(model_path_.string())));

  ASSERT_NE(model.EnsureContextCached("中国", true), nullptr);
  ASSERT_NE(model.EnsureContextCached("北京", true), nullptr);
  ASSERT_NE(model.EnsureContextCached("今天", true), nullptr);
  ASSERT_EQ(model.cached_context_count_for_testing(), 3u);

  std::vector<NeuralCandidate> c1, c2, c3;
  ASSERT_TRUE(model.PredictTopK("我", 8, &c1));
  EXPECT_TRUE(model.has_pred_state_for_testing());
  EXPECT_EQ(model.cached_context_count_for_testing(), 3u);

  ASSERT_TRUE(model.PredictTopK("我们", 8, &c2));
  ASSERT_TRUE(model.PredictTopK("我们今天", 8, &c3));
  EXPECT_EQ(model.cached_context_count_for_testing(), 3u);

  // Verify incremental h_pred_fp16 logits match ComputeLogitsForContext
  // bit-close.
  const float* ref_logits = nullptr;
  size_t v_sz = 0;
  ASSERT_TRUE(model.ComputeLogitsForContext("我们今天", &ref_logits, &v_sz));
  ASSERT_FALSE(c3.empty());
  for (const auto& nc : c3) {
    ASSERT_LT(nc.token_id, v_sz);
    EXPECT_NEAR(nc.logp, ref_logits[nc.token_id], 1e-5f);
  }
}

TEST_F(GruModelTest, PostFuseNullSlotOovUsesFirstCharUnigramNotUnkFloor) {
  GruModel model;
  ASSERT_TRUE(model.Load(rime::path(model_path_.string())));

  // "天书" is OOV, while first char "天" is in vocab with unigram_logp == -6.0.
  const WordScoreResult in_vocab_head = model.ScoreWord(nullptr, "天书", 2.8f);
  EXPECT_FALSE(in_vocab_head.in_vocab);
  EXPECT_FLOAT_EQ(in_vocab_head.cond_logp, in_vocab_head.unigram_logp);
  EXPECT_GT(in_vocab_head.cond_logp, kLmUnkMaxUnigramLogp);

  // OOV word whose first char is NOT in vocab falls back to <UNK> floor <=
  // -12.5.
  const WordScoreResult oov_head =
      model.ScoreWord(nullptr, "\xF0\xA0\x80\x80书", 2.8f);
  EXPECT_FALSE(oov_head.in_vocab);
  EXPECT_LE(oov_head.cond_logp, kLmUnkMaxUnigramLogp);
}

// Optional end-to-end golden-vector parity + real Apple Silicon latency
// benchmark driven by RIME_LM_TEST_BIN and RIME_LM_TEST_VECTORS (produced by
// tools/train_gru/export_bin.py).
TEST_F(GruModelTest, OptionalPythonExportedGoldenVectorsAndLatencyBenchmark) {
  const char* bin_env = std::getenv("RIME_LM_TEST_BIN");
  const char* vec_env = std::getenv("RIME_LM_TEST_VECTORS");
  if (!bin_env || !vec_env || !std::filesystem::exists(bin_env) ||
      !std::filesystem::exists(vec_env)) {
    GTEST_SKIP() << "RIME_LM_TEST_BIN / RIME_LM_TEST_VECTORS not set";
  }

  GruModel model;
  ASSERT_TRUE(model.Load(rime::path(bin_env)));
  EXPECT_EQ(model.vocab_size(), 16384u);
  const uint64_t bin_bytes = std::filesystem::file_size(bin_env);
  EXPECT_LE(bin_bytes, 3355443u) << "lm.bin exceeded 3.2 MB budget";

  // Minimal deterministic JSON parser for export_bin.py's test_vectors.json
  // cases.
  std::ifstream vf(vec_env);
  ASSERT_TRUE(vf.is_open());
  std::stringstream buf;
  buf << vf.rdbuf();
  const std::string json = buf.str();

  // Extract each {"context": "...", ..., "top5": [{"id": N, ..., "logit": X},
  // ...]}
  size_t pos = 0;
  int checked_cases = 0;
  float global_max_err = 0.0f;
  while ((pos = json.find("\"context\":", pos)) != std::string::npos) {
    size_t q1 = json.find('"', pos + 10);
    size_t q2 = json.find('"', q1 + 1);
    ASSERT_NE(q1, std::string::npos);
    ASSERT_NE(q2, std::string::npos);
    std::string ctx = json.substr(q1 + 1, q2 - q1 - 1);

    size_t top5_pos = json.find("\"top5\":", q2);
    size_t top5_end = json.find(']', top5_pos);
    ASSERT_NE(top5_pos, std::string::npos);
    ASSERT_NE(top5_end, std::string::npos);
    std::string top5_block = json.substr(top5_pos, top5_end - top5_pos);

    const float* logits = nullptr;
    size_t v_sz = 0;
    ASSERT_TRUE(model.ComputeLogitsForContext(ctx, &logits, &v_sz));
    ASSERT_EQ(v_sz, 16384u);

    size_t ipos = 0;
    while ((ipos = top5_block.find("\"id\":", ipos)) != std::string::npos) {
      size_t id_start = ipos + 5;
      uint32_t tid =
          static_cast<uint32_t>(std::stoul(top5_block.substr(id_start)));
      size_t lpos = top5_block.find("\"logit\":", id_start);
      ASSERT_NE(lpos, std::string::npos);
      float ref_logit = std::stof(top5_block.substr(lpos + 8));
      ASSERT_LT(tid, v_sz);
      float err = std::fabs(logits[tid] - ref_logit);
      global_max_err = std::max(global_max_err, err);
      EXPECT_LT(err, 1e-4f) << "ctx=" << ctx << " tid=" << tid;
      ipos = lpos + 8;
    }
    ++checked_cases;
    pos = top5_end;
  }
  ASSERT_GE(checked_cases, 10);

  // Verify embedded S2T/T2S table exported from OpenCC works on real lm.bin.
  EXPECT_EQ(model.ConvertS2T("头发"), "頭髮");
  EXPECT_EQ(model.ConvertS2T("后面"), "後面");
  EXPECT_EQ(model.ConvertS2T("干净"), "乾淨");
  EXPECT_EQ(model.ConvertS2T("里面"), "裏面");
  EXPECT_NE(model.ConvertS2T("吃面"), "吃面");

  // Latency benchmark (warmed, Apple Silicon M-series / host CPU):
  // 1) Idle next-word PredictTopK (full 16,384 vocab output head)
  std::vector<NeuralCandidate> cands;
  ASSERT_TRUE(model.PredictTopK("今天天气", 24, &cands));
  constexpr int kPredRuns = 20;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kPredRuns; ++i) {
    model.PredictTopK("今天天气", 24, &cands);
  }
  auto t1 = std::chrono::steady_clock::now();
  const double pred_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count() / kPredRuns;

  // 2) Incremental keystroke step (1 new context + 20 candidate O(1) scores)
  model.ClearContextCache();
  ASSERT_NE(model.EnsureContextCached("我今天去", true), nullptr);
  auto t2 = std::chrono::steady_clock::now();
  model.EnsureContextCached("我今天去北京", true);
  for (int i = 0; i < 20; ++i) {
    model.ScoreWord(model.EnsureContextCached("我今天去北京", false), "大学");
  }
  auto t3 = std::chrono::steady_clock::now();
  const double inc_ms =
      std::chrono::duration<double, std::milli>(t3 - t2).count();

  // 3) Cold 8-syllable sentence (16 distinct contexts cold compute)
  model.ClearContextCache();
  const std::vector<std::string> cold_ctxs = {
      "",         "我",       "我们",   "我们今", "我们今天", "今天",
      "今天去",   "今天去北", "去",     "去北京", "北京",     "北京大",
      "北京大学", "大学",     "大学看", "看书",
  };
  auto t4 = std::chrono::steady_clock::now();
  for (const auto& c : cold_ctxs) {
    const auto* sl = model.EnsureContextCached(c, true);
    ASSERT_NE(sl, nullptr);
    model.ScoreWord(sl, "书");
  }
  auto t5 = std::chrono::steady_clock::now();
  const double cold_ms =
      std::chrono::duration<double, std::milli>(t5 - t4).count();

  std::cout << "[BENCH] backend=" << static_cast<int>(model.kernel_backend())
            << " size=" << (bin_bytes / 1024.0) << "KB"
            << " golden_max_err=" << global_max_err
            << " predict_top24_ms=" << pred_ms << " inc_step_ms=" << inc_ms
            << " cold_16ctx_ms=" << cold_ms << "\n";
  EXPECT_LT(global_max_err, 1e-4f);
}

}  // namespace
}  // namespace rime::lm
