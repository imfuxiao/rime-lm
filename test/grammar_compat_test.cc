// Copyright RIME Developers. Distributed under the BSD License.

#include <gtest/gtest.h>

#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/task_info.h>
#endif

#include <rime/candidate.h>
#include <rime/commit_history.h>
#include <rime/composition.h>
#include <rime/config.h>
#include <rime/context.h>
#include <rime/dict/prism.h>
#include <rime/dict/table.h>
#include <rime/dict/vocabulary.h>
#include <rime/engine.h>
#include <rime/filter.h>
#include <rime/gear/grammar.h>
#include <rime/gear/poet.h>
#include <rime/gear/translator_commons.h>
#include <rime/menu.h>
#include <rime/registry.h>
#include <rime/schema.h>
#include <rime/translation.h>
#include <rime/translator.h>
#include <rime_api.h>

#include "commit_observer.h"
#include "dict_prefix_recall.h"
#include "lm_config.h"
#include "lm_predict_api.h"
#include "lm_test_helpers.h"
#include "lm_text_utils.h"
#include "neural_grammar.h"
#include "prediction_service.h"
#include "sentence_reranker.h"

namespace rime::lm {
namespace {

class GrammarCompatTest : public testing::Test {
 protected:
  void SetUp() override {
    LmConfigManager::instance().ResetForTesting();
    PredictionService::instance().TrimMemory();
    CommitObserverRegistry::instance().DetachAll();

    const auto* info = testing::UnitTest::GetInstance()->current_test_info();
    dir_ = std::filesystem::current_path() /
           (std::string("grammar_compat_") + info->name());
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_, ec);
    model_path_ = dir_ / "lm.bin";
    db_path_ = (dir_ / "user_lm.bin").string();
  }

  void TearDown() override {
    CommitObserverRegistry::instance().DetachAll();
    PredictionService::instance().TrimMemory();
    LmConfigManager::instance().ResetForTesting();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  std::filesystem::path dir_;
  std::filesystem::path model_path_;
  std::string db_path_;
};

TEST_F(GrammarCompatTest, DefaultOffReturnsNullptrAndZeroResourcesOpened) {
  auto* grammar_comp = rime::Grammar::Require("grammar");
  ASSERT_NE(grammar_comp, nullptr);

  // Both nullptr Config and default Config return true nullptr.
  EXPECT_EQ(grammar_comp->Create(nullptr), nullptr);
  rime::Config empty_cfg;
  EXPECT_EQ(grammar_comp->Create(&empty_cfg), nullptr);

  // Zero files opened and zero Arena allocated.
  EXPECT_FALSE(PredictionService::instance().HasLoadedModelForTesting());
  EXPECT_FALSE(PredictionService::instance().HasOpenUserDbForTesting());
  EXPECT_FALSE(PredictionService::instance().HasArenaForTesting());

  // LmRerankerFilter passes through the exact original Translation pointer when
  // disabled.
  rime::the<rime::Engine> engine(rime::Engine::Create());
  engine->ApplySchema(new rime::Schema("off_schema", new rime::Config()));
  auto* filter_comp = rime::Filter::Require("lm_reranker");
  ASSERT_NE(filter_comp, nullptr);
  rime::the<rime::Filter> filter(
      filter_comp->Create(rime::Ticket(engine.get(), "lm_reranker")));
  ASSERT_TRUE(filter);

  auto orig = rime::New<rime::FifoTranslation>();
  orig->Append(rime::New<rime::SimpleCandidate>("phrase", 0, 2, "你好"));
  auto out = filter->Apply(orig, nullptr);
  EXPECT_EQ(out.get(), orig.get());
}

TEST_F(GrammarCompatTest, OctagramPreRegisteredGrammarIsNeverOverwritten) {
  class DummyExternalGrammar : public rime::Grammar {
   public:
    double Query(const rime::string&, const rime::string&, bool) override {
      return -1.234;
    }
  };
  class DummyExternalGrammarComp : public rime::Grammar::Component {
   public:
    rime::Grammar* Create(rime::Config*) override {
      return new DummyExternalGrammar();
    }
  };

  RimeModule* lm_mod = rime_get_api()->find_module("lm");
  ASSERT_NE(lm_mod, nullptr);
  ASSERT_NE(lm_mod->initialize, nullptr);
  ASSERT_NE(lm_mod->finalize, nullptr);

  auto& reg = rime::Registry::instance();
  EXPECT_TRUE(LmModuleOwnsGrammar());

  // 1. Unload lm module cleanly, pre-register external "grammar" (e.g.
  //    librime-octagram), then initialize lm module.
  lm_mod->finalize();
  EXPECT_FALSE(LmModuleOwnsGrammar());
  EXPECT_EQ(reg.Find("grammar"), nullptr);

  auto* external_comp = new DummyExternalGrammarComp();
  reg.Register("grammar", external_comp);

  lm_mod->initialize();
  EXPECT_FALSE(LmModuleOwnsGrammar());
  EXPECT_EQ(reg.Find("grammar"), external_comp);
  EXPECT_NE(reg.Find("lm_reranker"), nullptr);
  EXPECT_NE(reg.Find("lm_learner"), nullptr);

  rime::the<rime::Grammar> g(
      rime::Grammar::Require("grammar")->Create(nullptr));
  ASSERT_TRUE(g);
  EXPECT_DOUBLE_EQ(g->Query("a", "b", false), -1.234);

  // 2. Finalizing lm module MUST NOT unregister external_comp.
  lm_mod->finalize();
  EXPECT_EQ(reg.Find("grammar"), external_comp);

  // 3. Remove external_comp and re-initialize lm so subsequent tests own
  //    grammar again.
  reg.Unregister("grammar");
  lm_mod->initialize();
  EXPECT_TRUE(LmModuleOwnsGrammar());
  EXPECT_NE(reg.Find("grammar"), nullptr);
}

TEST_F(GrammarCompatTest,
       SentinelFilteredSigmaWProbeDistinguishesPinyinVsSemiWeightedTable) {
  const double sentinel =
      std::log(static_cast<double>(DBL_EPSILON));  // ~ -36.04f

  // 1. Weighted Pinyin table (real frequency variance sigma_w >= 0.5).
  {
    Syllabary syll{"shi", "ji"};
    Vocabulary vocab;
    auto add = [&](int sid, const std::string& text, double w) {
      ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, text, {sid}, w));
    };
    add(0, "是", std::log(50000.0));
    add(0, "时", std::log(8000.0));
    add(0, "事", std::log(2000.0));
    add(0, "式", std::log(150.0));
    add(1, "机", std::log(9000.0));
    add(1, "记", std::log(400.0));
    test_util::SortTestVocabulary(&vocab);

    rime::path tp((dir_ / "weighted.table.bin").string());
    Table tbl(tp);
    ASSERT_TRUE(tbl.Build(syll, vocab, 6));
    ASSERT_TRUE(tbl.Save());
    ASSERT_TRUE(tbl.Load());
    EXPECT_TRUE(DictPrefixRecall::ProbeTableWeighted(&tbl));
  }

  // 2. Semi-weighted Wubi/Tiger table: 1 top char weighted, 90% unweighted
  // sentinel (-36.04f). Without sentinel filtering, sigma_w would falsely jump
  // to ~18!
  {
    Syllabary syll{"aaaa", "bbbb"};
    Vocabulary vocab;
    auto add = [&](int sid, const std::string& text, double w) {
      ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, text, {sid}, w));
    };
    add(0, "工", 0.0);
    for (int k = 0; k < 9; ++k) {
      std::string ch;
      EncodeUtf8(0x4E10u + static_cast<uint32_t>(k), &ch);
      add(0, ch, sentinel);
    }
    add(1, "子", 0.0);
    for (int k = 0; k < 9; ++k) {
      std::string ch;
      EncodeUtf8(0x4E30u + static_cast<uint32_t>(k), &ch);
      add(1, ch, sentinel);
    }
    test_util::SortTestVocabulary(&vocab);

    rime::path tp((dir_ / "wubi.table.bin").string());
    Table tbl(tp);
    ASSERT_TRUE(tbl.Build(syll, vocab, 20));
    ASSERT_TRUE(tbl.Save());
    ASSERT_TRUE(tbl.Load());
    EXPECT_FALSE(DictPrefixRecall::ProbeTableWeighted(&tbl));
  }
}

TEST_F(GrammarCompatTest,
       NeuralGrammarAsciiGuardZeroScaleBudgetFuseAndDisambiguation) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(
      model_path_, {}, {{"机场", -0.3f}, {"机长", -8.0f}}));

  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  auto* grammar_comp = rime::Grammar::Require("grammar");
  ASSERT_NE(grammar_comp, nullptr);
  rime::the<rime::Grammar> g(grammar_comp->Create(nullptr));
  ASSERT_TRUE(g);

  // Pure ASCII word (e.g. melt_eng) returns exact native kPenalty.
  EXPECT_DOUBLE_EQ(g->Query("今天", "hello", false), -13.815510557964274);
  EXPECT_DOUBLE_EQ(g->Query("今天", "iPhone16", true), -13.815510557964274);

  // Chinese words receive contextual score capped <= -0.05; "机场" beats
  // "机长".
  const double s_good = g->Query("我去", "机场", false);
  const double s_bad = g->Query("我去", "机长", false);
  EXPECT_LE(s_good, -0.05);
  EXPECT_GT(s_good, s_bad);

  // Poet::MakeSentence selects the higher-scoring path via NeuralGrammar!
  WordGraph graph;
  auto add_edge = [&](int s, int e, const std::string& text, double w) {
    auto entry = rime::New<DictEntry>();
    entry->text = text;
    entry->weight = w;
    graph[s][e].push_back(entry);
  };
  add_edge(0, 1, "去", 0.0);
  add_edge(1, 3, "机场", 0.0);
  add_edge(1, 3, "机长", 0.0);

  Poet poet(nullptr, nullptr);
  auto sentence = poet.MakeSentence(graph, 3, "我");
  ASSERT_TRUE(sentence);
  EXPECT_EQ(sentence->text(), "去机场");

  // Hard new-context turn budget fuse: exceeds kMaxNewContextsPerTurn cold
  // contexts -> capped at kMaxNewContextsPerTurn.
  auto* ng = dynamic_cast<NeuralGrammar*>(g.get());
  ASSERT_NE(ng, nullptr);
  g->Query("", "我", false);  // reset turn counter
  for (int i = 0; i < static_cast<int>(kMaxNewContextsPerTurn) + 12; ++i) {
    std::string ctx;
    EncodeUtf8(0x5000u + static_cast<uint32_t>(i), &ctx);
    EncodeUtf8(0x5100u + static_cast<uint32_t>(i), &ctx);
    const double sc = g->Query(ctx, "机场", false);
    EXPECT_TRUE(std::isfinite(sc));
    EXPECT_LE(sc, -0.05);
  }
  EXPECT_LE(ng->new_contexts_this_turn_for_testing(), kMaxNewContextsPerTurn);

  // grammar_scale == 0.0f explicitly returns exact native kPenalty.
  opts.grammar_scale = 0.0f;
  ASSERT_TRUE(rime_lm_configure(&opts));
  rime::the<rime::Grammar> g_zero(grammar_comp->Create(nullptr));
  ASSERT_TRUE(g_zero);
  EXPECT_DOUBLE_EQ(g_zero->Query("今天", "天气", false), -13.815510557964274);
}

TEST_F(GrammarCompatTest,
       TemporaryConfigDestroyedBeforeQueryAndNonEmptyPrecedingTurnReset) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(
      model_path_, {}, {{"机场", -0.3f}, {"机长", -8.0f}}));
  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  auto* grammar_comp = rime::Grammar::Require("grammar");
  ASSERT_NE(grammar_comp, nullptr);

  // Destroy stack-temporary Config BEFORE calling Query() -> zero UAF.
  rime::the<rime::Grammar> g;
  {
    rime::Config local_cfg;
    local_cfg.SetString("lm/dict_weighted", "true");
    g.reset(grammar_comp->Create(&local_cfg));
  }
  ASSERT_TRUE(g);
  auto* ng = dynamic_cast<NeuralGrammar*>(g.get());
  ASSERT_NE(ng, nullptr);
  EXPECT_TRUE(ng->dict_weighted_for_testing());

  // Consecutive <1ms turns with non-empty preceding_text must reset budget
  // deterministically without wall-clock sleep. Use distinct in-vocab token
  // pairs so canonical token-sequence hashing does not deduplicate <UNK> pairs.
  const std::vector<std::string> vocab_toks = {
      "我", "你", "他", "今", "天", "气", "真", "好", "中",
      "国", "文", "北", "京", "大", "学", "吃", "面", "头",
  };
  const std::string prec = "我昨天去了";
  EXPECT_LE(g->Query(prec, "机场", false), -0.05);
  for (size_t i = 0; i < kMaxNewContextsPerTurn + 12u; ++i) {
    const std::string ctx =
        vocab_toks[i / vocab_toks.size()] + vocab_toks[i % vocab_toks.size()];
    g->Query(ctx, "机场", false);
  }
  EXPECT_EQ(ng->new_contexts_this_turn_for_testing(), kMaxNewContextsPerTurn);

  // Turn 2 starts immediately (<1ms) at root preceding_text -> resets cleanly!
  g->Query(prec, "机长", false);
  EXPECT_LE(ng->new_contexts_this_turn_for_testing(), 1u);
}

TEST_F(GrammarCompatTest,
       RealTableTranslatorEqualWeightShortCodeAndLongSentenceDisambiguation) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(
      model_path_, {},
      {{"天气", -0.2f}, {"天汽", -9.0f}, {"机场", -0.2f}, {"机长", -9.0f}}));
  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  const std::string dict_name = "lm_table_e2e_dict";
  const rime::path table_path(dict_name + ".table.bin");
  const rime::path prism_path(dict_name + ".prism.bin");
  const double sentinel = std::log(static_cast<double>(DBL_EPSILON));

  Syllabary syllabary{"aa", "aaaa", "bb"};
  Vocabulary vocab;
  auto add_entry = [&](int sid, const std::string& text) {
    ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, text, {sid}, sentinel));
  };
  add_entry(0, "去");
  add_entry(1, "天汽");  // 1st static entry for 4-code "aaaa"
  add_entry(1, "天气");  // 2nd static entry (much higher LM prob)
  add_entry(2, "机长");  // 1st static entry for "bb"
  add_entry(2, "机场");  // 2nd static entry (much higher LM prob)
  test_util::SortTestVocabulary(&vocab);

  {
    Table tbl(table_path);
    ASSERT_TRUE(tbl.Build(syllabary, vocab, 5));
    ASSERT_TRUE(tbl.Save());
    Script script;
    script.AddSyllable("aa");
    script.AddSyllable("aaaa");
    script.AddSyllable("bb");
    Prism prism(prism_path);
    ASSERT_TRUE(prism.Build(syllabary, &script));
    ASSERT_TRUE(prism.Save());
  }

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetString("translator/dictionary", dict_name);
  cfg->SetBool("translator/enable_sentence", true);
  cfg->SetInt("translator/max_homographs", 4);
  cfg->SetBool("translator/enable_user_dict", false);
  cfg->SetBool("translator/enable_completion", false);
  engine->ApplySchema(new rime::Schema("lm_table_e2e_schema", cfg));

  auto* trans_comp = rime::Translator::Require("table_translator");
  ASSERT_NE(trans_comp, nullptr);
  rime::the<rime::Translator> translator(
      trans_comp->Create(rime::Ticket(engine.get(), "translator")));
  ASSERT_TRUE(translator);

  auto* filter_comp = rime::Filter::Require("lm_reranker");
  ASSERT_NE(filter_comp, nullptr);
  rime::the<rime::Filter> filter(
      filter_comp->Create(rime::Ticket(engine.get(), "lm_reranker")));
  ASSERT_TRUE(filter);

  // 1. 4-code "aaaa" with empty context: static order "天汽" ahead of "天气"
  //    preserved even when preceded by a "user_table" candidate!
  rime::Segment seg_short(0, 4);
  seg_short.tags.insert("abc");
  auto tr_short = translator->Query("aaaa", seg_short);
  ASSERT_TRUE(tr_short);
  auto with_user_table = rime::New<rime::FifoTranslation>();
  auto e_ut = rime::New<DictEntry>();
  e_ut->text = "用户";
  e_ut->weight = 1.0;
  with_user_table->Append(
      rime::New<rime::Phrase>(nullptr, "user_table", 0, 4, e_ut));
  while (!tr_short->exhausted()) {
    with_user_table->Append(tr_short->Peek());
    tr_short->Next();
  }
  auto reranked_short = filter->Apply(with_user_table, nullptr);
  ASSERT_FALSE(reranked_short->exhausted());
  EXPECT_EQ(reranked_short->Peek()->text(), "用户");
  ASSERT_TRUE(reranked_short->Next());
  EXPECT_EQ(reranked_short->Peek()->text(), "天汽");
  ASSERT_TRUE(reranked_short->Next());
  EXPECT_EQ(reranked_short->Peek()->text(), "天气");

  // 2. Multi-code sentence "aabb": real TableTranslator + Poet + NeuralGrammar
  //    disambiguates "去机场" over "去机长"!
  rime::Segment seg_sent(0, 4);
  seg_sent.tags.insert("abc");
  auto tr_sent = translator->Query("aabb", seg_sent);
  ASSERT_TRUE(tr_sent);
  ASSERT_FALSE(tr_sent->exhausted());
  EXPECT_EQ(tr_sent->Peek()->text(), "去机场");

  translator.reset();
  engine.reset();
  PredictionService::instance().TrimMemory();
  std::error_code ec;
  std::filesystem::remove(table_path, ec);
  std::filesystem::remove(prism_path, ec);
}

TEST_F(GrammarCompatTest,
       ContextualTranslationAndLmRerankerNeverDoubleCountsLmScore) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(
      model_path_, {}, {{"机场", -0.3f}, {"机长", -4.3f}}));
  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  const auto eff = LmConfigManager::instance().Resolve(nullptr);
  const double s_a = PredictionService::instance().ScoreGrammarTransition(
      eff, false, "我去", "机场", true, nullptr);
  const double s_b = PredictionService::instance().ScoreGrammarTransition(
      eff, false, "我去", "机长", true, nullptr);
  ASSERT_GT(s_a, s_b);
  const double delta = s_a - s_b;

  // Set lexical weight advantage of B to 1.5 * delta:
  //   1x LM: (0 + s_a) vs (1.5*delta + s_b) => B leads by +0.5*delta (MUST WIN)
  //   2x LM (double-count bug): (0 + 2*s_a) vs (1.5*delta + 2*s_b) => A falsely
  //   leads!
  auto e_a = rime::New<DictEntry>();
  e_a->text = "机场";
  e_a->weight = 0.0;
  auto e_b = rime::New<DictEntry>();
  e_b->text = "机长";
  e_b->weight = 1.5 * delta;

  auto raw = rime::New<rime::FifoTranslation>();
  raw->Append(rime::New<rime::Phrase>(nullptr, "phrase", 0, 6, e_a));
  raw->Append(rime::New<rime::Phrase>(nullptr, "phrase", 0, 6, e_b));

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetBool("translator/contextual_suggestions", true);
  cfg->SetString("lm/dict_weighted", "false");
  engine->ApplySchema(new rime::Schema("ctx_nodbl_schema", cfg));
  engine->context()->commit_history().Push(rime::CommitRecord("abc", "我去"));

  rime::the<rime::Grammar> g(
      rime::Grammar::Require("grammar")->Create(engine->schema()->config()));
  ASSERT_TRUE(g);
  auto stage1 =
      rime::New<rime::ContextualTranslation>(raw, "jichang", "我去", g.get());

  auto* filter_comp = rime::Filter::Require("lm_reranker");
  ASSERT_NE(filter_comp, nullptr);
  rime::the<rime::Filter> filter(
      filter_comp->Create(rime::Ticket(engine.get(), "lm_reranker")));
  auto stage2 = filter->Apply(stage1, nullptr);
  ASSERT_FALSE(stage2->exhausted());
  EXPECT_EQ(stage2->Peek()->text(), "机长");
}

TEST_F(GrammarCompatTest,
       TraditionalShadowWithTraditionalizationOptionAndExplicitEosScoring) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(
      model_path_, {}, {{"天气", -1.0f}, {"天汽", -1.0f}, {"<EOS>", -0.4f}}));
  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  // Learn strong Traditional user habit: "今天" -> "天氣".
  for (int i = 0; i < 6; ++i) {
    ASSERT_TRUE(rime_lm_learn_predicted_word(0, "今天", "天氣", true));
  }

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetString("lm/dict_weighted", "false");
  engine->ApplySchema(new rime::Schema("trad_rerank_schema", cfg));
  // Use rime_ice option name "traditionalization".
  engine->context()->set_option("traditionalization", true);

  auto make_sent = [](const std::string& w1, const std::string& w2) {
    auto s = rime::New<rime::Sentence>(nullptr);
    DictEntry e1;
    e1.text = w1;
    e1.weight = 1.0;
    DictEntry e2;
    e2.text = w2;
    e2.weight = 1.0;
    s->Extend(e1, 4, 1.0);
    s->Extend(e2, 8, 2.0);
    return s;
  };
  auto s_alt = make_sent("今天", "天汽");
  auto s_trad = make_sent("今天", "天气");
  auto sh_alt =
      rime::New<rime::ShadowCandidate>(s_alt, "simplified", "今天天汽");
  auto sh_trad =
      rime::New<rime::ShadowCandidate>(s_trad, "simplified", "今天天氣");

  auto fifo = rime::New<rime::FifoTranslation>();
  fifo->Append(sh_alt);
  fifo->Append(sh_trad);

  auto* filter_comp = rime::Filter::Require("lm_reranker");
  ASSERT_NE(filter_comp, nullptr);
  rime::the<rime::Filter> filter(
      filter_comp->Create(rime::Ticket(engine.get(), "lm_reranker")));
  auto out = filter->Apply(fifo, nullptr);
  ASSERT_FALSE(out->exhausted());
  EXPECT_EQ(out->Peek()->text(), "今天天氣");

  // Explicit trailing sentence boundary '。' triggers <EOS> scoring.
  const auto eff = LmConfigManager::instance().Resolve(cfg);
  const std::vector<std::string> words{"今天", "天气"};
  const double no_eos = PredictionService::instance().ScoreRerankSentence(
      eff, engine->schema(), cfg, "", words, false, false);
  const double with_eos = PredictionService::instance().ScoreRerankSentence(
      eff, engine->schema(), cfg, "", words, false, true);
  EXPECT_LT(with_eos, no_eos);
}

TEST_F(GrammarCompatTest,
       LmRerankerStripsStage1PreservesShadowUserTierMultiSegAndTableOrder) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(
      model_path_, {}, {{"天气", -0.2f}, {"天汽", -9.0f}, {"好天气", -0.2f}}));

  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  // Teach strong user habit for full multi-segment prefix "今天是个" ->
  // "好天气".
  for (int i = 0; i < 5; ++i) {
    ASSERT_TRUE(rime_lm_learn_predicted_word(0, "今天是个", "好天气", true));
  }

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetString("lm/dict_weighted",
                 "false");  // simulate equal-weight table for test 4
  engine->ApplySchema(new rime::Schema("rerank_schema", cfg));

  auto* filter_comp = rime::Filter::Require("lm_reranker");
  ASSERT_NE(filter_comp, nullptr);
  rime::the<rime::Filter> filter(
      filter_comp->Create(rime::Ticket(engine.get(), "lm_reranker")));
  ASSERT_TRUE(filter);

  // 1. Sentence reranking: strips distorted Stage-1 Sentence::weight() via
  // components()
  //    and preserves outer ShadowCandidate text & comment!
  auto make_sentence = [](const std::string& w1, double lex1,
                          const std::string& w2, double lex2,
                          double stage1_total) {
    auto s = rime::New<rime::Sentence>(nullptr);
    DictEntry e1;
    e1.text = w1;
    e1.weight = lex1;
    DictEntry e2;
    e2.text = w2;
    e2.weight = lex2;
    s->Extend(e1, 4, lex1);
    s->Extend(e2, 8,
              stage1_total);  // deliberately inflate/deflate Stage-1 weight
    return s;
  };
  auto s_bad =
      make_sentence("今天", 1.0, "天汽", 1.0, 50.0);  // inflated Stage-1 weight
  auto s_good = make_sentence("今天", 1.0, "天气", 1.0,
                              -50.0);  // deflated Stage-1 weight
  auto shadow_good = rime::New<rime::ShadowCandidate>(s_good, "simplified",
                                                      "今天天氣", "[繁]");

  auto fifo1 = rime::New<rime::FifoTranslation>();
  fifo1->Append(s_bad);
  fifo1->Append(shadow_good);
  auto out1 = filter->Apply(fifo1, nullptr);
  ASSERT_FALSE(out1->exhausted());
  auto top1 = out1->Peek();
  ASSERT_TRUE(top1);
  EXPECT_EQ(top1->text(), "今天天氣");
  EXPECT_EQ(top1->comment(), "[繁]");

  // 2. User phrase tier protection: negative-log user_phrase MUST stay ahead of
  // positive-log system phrase!
  auto e_user = rime::New<DictEntry>();
  e_user->text = "天汽";
  e_user->weight = -5.0;  // UserDictionary negative log(formula_p)
  auto e_sys = rime::New<DictEntry>();
  e_sys->text = "天气";
  e_sys->weight = 12.0;  // rime_ice positive log(raw_count)

  auto p_user = rime::New<rime::Phrase>(nullptr, "user_phrase", 0, 4, e_user);
  auto p_sys = rime::New<rime::Phrase>(nullptr, "phrase", 0, 4, e_sys);
  auto fifo2 = rime::New<rime::FifoTranslation>();
  fifo2->Append(p_user);
  fifo2->Append(p_sys);
  auto out2 = filter->Apply(fifo2, nullptr);
  ASSERT_FALSE(out2->exhausted());
  EXPECT_EQ(out2->Peek()->text(),
            "天汽");  // user_phrase tier preserved ahead of system phrase!

  // 3. Equal-weight <= 4-code table static order protection when preceding
  // context is empty.
  auto et1 = rime::New<DictEntry>();
  et1->text = "天汽";
  et1->weight = 0.0;
  auto et2 = rime::New<DictEntry>();
  et2->text = "天气";
  et2->weight = 0.0;
  auto fifo3 = rime::New<rime::FifoTranslation>();
  fifo3->Append(rime::New<rime::Phrase>(nullptr, "table", 0, 4, et1));
  fifo3->Append(rime::New<rime::Phrase>(nullptr, "table", 0, 4, et2));
  auto out3 = filter->Apply(fifo3, nullptr);
  ASSERT_FALSE(out3->exhausted());
  EXPECT_EQ(out3->Peek()->text(), "天汽");  // static order preserved!

  // 4. Multi-segment preceding text (seg0="今天", seg1="是", seg2="个", active
  // at start=6):
  //    forward traversal collects "今天是个", hitting the learned "今天是个 ->
  //    好天气" habit!
  engine->context()->composition().Reset("jintianshigehaotianqi");
  auto add_confirmed = [&](size_t s, size_t e, const std::string& text) {
    rime::Segment seg(static_cast<int>(s), static_cast<int>(e));
    seg.menu = rime::New<rime::Menu>();
    seg.menu->AddTranslation(rime::New<rime::UniqueTranslation>(
        rime::New<rime::SimpleCandidate>("phrase", s, e, text)));
    seg.menu->Prepare(1);
    seg.selected_index = 0;
    seg.status = rime::Segment::kConfirmed;
    engine->context()->composition().push_back(seg);
  };
  add_confirmed(0, 2, "今天");
  add_confirmed(2, 4, "是");
  add_confirmed(4, 6, "个");

  auto em1 = rime::New<DictEntry>();
  em1->text = "天汽";
  em1->weight = 1.0;
  auto em2 = rime::New<DictEntry>();
  em2->text = "好天气";
  em2->weight = 1.0;
  auto fifo4 = rime::New<rime::FifoTranslation>();
  fifo4->Append(rime::New<rime::Phrase>(nullptr, "phrase", 6, 12, em1));
  fifo4->Append(rime::New<rime::Phrase>(nullptr, "phrase", 6, 12, em2));
  auto out4 = filter->Apply(fifo4, nullptr);
  ASSERT_FALSE(out4->exhausted());
  EXPECT_EQ(out4->Peek()->text(), "好天气");
}

TEST_F(GrammarCompatTest,
       LmAwareUniquifierReranksWithoutExplicitFilterAndEnforcesTurnBudget) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(model_path_, {},
                                             {{"机场", -0.2f},
                                              {"机长", -8.0f},
                                              {"A股", -0.3f},
                                              {"大涨", -0.3f},
                                              {"阿古", -6.0f},
                                              {"大长", -6.0f}}));
  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  // Standard schema: contextual_suggestions = false, filters = [uniquifier]
  // (NO explicit lm_reranker).
  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetBool("translator/contextual_suggestions", false);
  cfg->SetString("lm/dict_weighted", "true");
  auto filters = rime::New<rime::ConfigList>();
  filters->Append(rime::New<rime::ConfigValue>("uniquifier"));
  cfg->SetItem("engine/filters", filters);
  engine->ApplySchema(new rime::Schema("uniquifier_only_schema", cfg));

  auto* uniq_comp = rime::Filter::Require("uniquifier");
  ASSERT_NE(uniq_comp, nullptr);
  rime::the<rime::Filter> uniq(
      uniq_comp->Create(rime::Ticket(engine.get(), "uniquifier")));
  ASSERT_TRUE(uniq);

  // 1. With empty preceding context on a weighted dict, static phrase order
  //    ("机长" before "机场") is preserved.
  auto make_phrases = []() {
    auto e1 = rime::New<DictEntry>();
    e1->text = "机长";
    e1->weight = -7.0;
    auto e2 = rime::New<DictEntry>();
    e2->text = "机场";
    e2->weight = -7.2;
    auto fifo = rime::New<rime::FifoTranslation>();
    fifo->Append(rime::New<rime::Phrase>(nullptr, "phrase", 0, 7, e1));
    fifo->Append(rime::New<rime::Phrase>(nullptr, "phrase", 0, 7, e2));
    return fifo;
  };
  {
    rime::CandidateList cands;
    auto out = uniq->Apply(make_phrases(), &cands);
    ASSERT_FALSE(out->exhausted());
    EXPECT_EQ(out->Peek()->text(), "机长");
  }

  // 2. After seeding preceding context in commit_history ("我去"),
  //    LmAwareUniquifier automatically reranks "机场" to #1!
  engine->context()->commit_history().Push(rime::CommitRecord("abc", "我去"));
  {
    rime::CandidateList cands;
    auto out = uniq->Apply(make_phrases(), &cands);
    ASSERT_FALSE(out->exhausted());
    EXPECT_EQ(out->Peek()->text(), "机场");
  }

  // 3. Hard circuit breaker in NeuralGrammar: hitting 48 cold contexts stays
  //    capped even across mid-pass is_rear=true -> is_rear=false transitions,
  //    and resets cleanly once the segment finishes via
  //    LmAwareUniquifier::Apply (which bumps turn_epoch).
  auto* grammar_comp = rime::Grammar::Require("grammar");
  ASSERT_NE(grammar_comp, nullptr);
  rime::the<rime::Grammar> g(grammar_comp->Create(engine->schema()->config()));
  ASSERT_TRUE(g);
  auto* ng = dynamic_cast<NeuralGrammar*>(g.get());
  ASSERT_NE(ng, nullptr);
  const std::vector<std::string> vocab_toks = {
      "我", "你", "他", "今", "天", "气", "真", "好", "中",
      "国", "文", "北", "京", "大", "学", "吃", "面", "头",
  };
  g->Query("第一段", "机场", false);
  for (size_t i = 0; i < kMaxNewContextsPerTurn + 12u; ++i) {
    const std::string ctx =
        vocab_toks[i / vocab_toks.size()] + vocab_toks[i % vocab_toks.size()];
    g->Query(ctx, "机场", false);
  }
  EXPECT_EQ(ng->new_contexts_this_turn_for_testing(), kMaxNewContextsPerTurn);
  g->Query("尾词", "机场", true);
  g->Query("同轮次新前缀", "机场", false);
  EXPECT_EQ(ng->new_contexts_this_turn_for_testing(), kMaxNewContextsPerTurn);

  // Next segment / turn via Filter::Apply bumps turn_epoch and resets budget.
  {
    rime::CandidateList cands;
    auto out = uniq->Apply(make_phrases(), &cands);
    ASSERT_FALSE(out->exhausted());
  }
  g->Query("第二段新前缀", "机场", false);
  EXPECT_LE(ng->new_contexts_this_turn_for_testing(), 1u);

  // 4. Legitimate mixed-ASCII dictionary sentence ("A股大涨") is NOT buried
  //    unconditionally behind a weaker pure-CJK sentence ("阿古大长").
  {
    auto s_mixed = rime::New<rime::Sentence>(nullptr);
    rime::DictEntry c1, c2;
    c1.text = "A股";
    c1.weight = -2.0;
    c2.text = "大涨";
    c2.weight = -2.0;
    s_mixed->Extend(c1, 2, -2.0);
    s_mixed->Extend(c2, 6, -4.0);

    auto s_cjk = rime::New<rime::Sentence>(nullptr);
    rime::DictEntry d1, d2;
    d1.text = "阿古";
    d1.weight = -4.0;
    d2.text = "大长";
    d2.weight = -4.0;
    s_cjk->Extend(d1, 2, -4.0);
    s_cjk->Extend(d2, 6, -8.0);

    auto fifo = rime::New<rime::FifoTranslation>();
    fifo->Append(s_cjk);
    fifo->Append(s_mixed);
    rime::CandidateList cands;
    auto out = uniq->Apply(fifo, &cands);
    ASSERT_FALSE(out->exhausted());
    EXPECT_EQ(out->Peek()->text(), "A股大涨");
  }
}

TEST_F(GrammarCompatTest,
       RerankSentenceRunSkipsZeroContextTwoComponentPlainSentences) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(
      model_path_, {"天汽"}, {{"天气", -0.2f}, {"天汽", -9.0f}}));
  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  engine->ApplySchema(new rime::Schema("zero_ctx_2comp_schema", cfg));

  auto* filter_comp = rime::Filter::Require("lm_reranker");
  ASSERT_NE(filter_comp, nullptr);
  rime::the<rime::Filter> filter(
      filter_comp->Create(rime::Ticket(engine.get(), "lm_reranker")));
  ASSERT_TRUE(filter);

  auto make_2comp = [](const std::string& w1, const std::string& w2) {
    auto s = rime::New<rime::Sentence>(nullptr);
    DictEntry e1;
    e1.text = w1;
    e1.weight = -2.0;
    DictEntry e2;
    e2.text = w2;
    e2.weight = -2.0;
    s->Extend(e1, 4, -2.0);
    s->Extend(e2, 8, -4.0);
    return s;
  };

  // 1. With empty preceding context and two plain 2-component Sentences,
  //    Stage-2 skips reranking to preserve Stage-1 / touch-correction Top-1
  //    order ("今天天汽" stays ahead of "今天天气").
  {
    auto fifo = rime::New<rime::FifoTranslation>();
    fifo->Append(make_2comp("今天", "天汽"));
    fifo->Append(make_2comp("今天", "天气"));
    auto out = filter->Apply(fifo, nullptr);
    ASSERT_FALSE(out->exhausted());
    EXPECT_EQ(out->Peek()->text(), "今天天汽");
  }

  // 2. With 3 components (> 2), Stage-2 DOES rerank even with empty preceding
  //    context ("我觉得今天天气" beats "我觉得今天天汽").
  {
    auto make_3comp = [](const std::string& w1, const std::string& w2,
                         const std::string& w3) {
      auto s = rime::New<rime::Sentence>(nullptr);
      DictEntry e1, e2, e3;
      e1.text = w1;
      e1.weight = -2.0;
      e2.text = w2;
      e2.weight = -2.0;
      e3.text = w3;
      e3.weight = -2.0;
      s->Extend(e1, 2, -2.0);
      s->Extend(e2, 6, -4.0);
      s->Extend(e3, 10, -6.0);
      return s;
    };
    auto fifo = rime::New<rime::FifoTranslation>();
    fifo->Append(make_3comp("我", "今天", "天汽"));
    fifo->Append(make_3comp("我", "今天", "天气"));
    auto out = filter->Apply(fifo, nullptr);
    ASSERT_FALSE(out->exhausted());
    EXPECT_EQ(out->Peek()->text(), "我今天天气");
  }

  // 3. With non-empty preceding context, Stage-2 DOES rerank 2-component
  //    sentences ("今天天气" beats "今天天汽").
  engine->context()->commit_history().Push(rime::CommitRecord("abc", "昨天"));
  {
    auto fifo = rime::New<rime::FifoTranslation>();
    fifo->Append(make_2comp("今天", "天汽"));
    fifo->Append(make_2comp("今天", "天气"));
    auto out = filter->Apply(fifo, nullptr);
    ASSERT_FALSE(out->exhausted());
    EXPECT_EQ(out->Peek()->text(), "今天天气");
  }
}

TEST_F(GrammarCompatTest, Stage2ScoreRerankSentenceUsesExactAutoregressiveOov) {
  // Neither "天好" nor "天发" is in vocab as a 2-char token, while all single
  // chars ("天", "好", "发") ARE in vocab with identical unigram_logp (-6.0).
  // Under static OOV ScoreWord, "天好" and "天发" would get identical tail
  // scores (min(-0.6, -6.0 + kappa)); under ScoreWordExact, second char "好"
  // (bias -0.2) beats "发" (bias -9.0) cleanly!
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(model_path_, {},
                                             {{"好", -0.2f}, {"发", -9.0f}}));
  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetString("lm/dict_weighted", "false");
  engine->ApplySchema(new rime::Schema("oov_exact_schema", cfg));

  const auto eff = LmConfigManager::instance().Resolve(cfg);
  const double s_good = PredictionService::instance().ScoreRerankSentence(
      eff, engine->schema(), cfg, "", {"我", "今天", "天好"}, false, false);
  const double s_bad = PredictionService::instance().ScoreRerankSentence(
      eff, engine->schema(), cfg, "", {"我", "今天", "天发"}, false, false);
  EXPECT_GT(s_good, s_bad + 4.0) << "Stage-2 ScoreWordExact must distinguish "
                                    "OOV 2nd-char conditional probs";
}

TEST_F(GrammarCompatTest,
       Stage2PreservesCrossCodeTop1SafetyMarginWhileAllowingHomophoneRerank) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(
      model_path_, {"天汽"}, {{"天气", -1.5f}, {"天汽", -1.9f}}, {}, 0.00005f));
  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  opts.rerank_scale = 1.0f;
  ASSERT_TRUE(rime_lm_configure(&opts));

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetString("lm/dict_weighted", "false");
  engine->ApplySchema(new rime::Schema("cross_code_margin_schema", cfg));

  auto* filter_comp = rime::Filter::Require("lm_reranker");
  ASSERT_NE(filter_comp, nullptr);
  rime::the<rime::Filter> filter(
      filter_comp->Create(rime::Ticket(engine.get(), "lm_reranker")));
  ASSERT_TRUE(filter);

  auto make_3comp = [](const std::string& w1, const std::string& w2,
                       const std::string& w3, rime::SyllableId c3,
                       double w3_lex) {
    auto s = rime::New<rime::Sentence>(nullptr);
    DictEntry e1, e2, e3;
    e1.text = w1;
    e1.code.push_back(1);
    e1.weight = -2.0;
    e2.text = w2;
    e2.code.push_back(2);
    e2.weight = -2.0;
    e3.text = w3;
    e3.code.push_back(c3);
    e3.weight = w3_lex;
    s->Extend(e1, 2, -2.0);
    s->Extend(e2, 6, -4.0);
    s->Extend(e3, 10, -4.0 + w3_lex);
    return s;
  };

  // 1. Cross-code #2 ("我今天天气" with c3=4 != top c3=3) leads by only ~0.4
  //    (< 1.3 margin): must NOT overturn clean native #1 ("我今天天汽").
  {
    auto fifo = rime::New<rime::FifoTranslation>();
    fifo->Append(make_3comp("我", "今天", "天汽", 3, -2.0));
    fifo->Append(make_3comp("我", "今天", "天气", 4, -2.0));
    auto out = filter->Apply(fifo, nullptr);
    ASSERT_FALSE(out->exhausted());
    EXPECT_EQ(out->Peek()->text(), "我今天天汽");
  }

  // 2. Same-code homophone #2 (c3=3 == top c3=3) leads by only ~0.4: DOES win
  //    #1 with zero margin.
  {
    auto fifo = rime::New<rime::FifoTranslation>();
    fifo->Append(make_3comp("我", "今天", "天汽", 3, -2.0));
    fifo->Append(make_3comp("我", "今天", "天气", 3, -2.0));
    auto out = filter->Apply(fifo, nullptr);
    ASSERT_FALSE(out->exhausted());
    EXPECT_EQ(out->Peek()->text(), "我今天天气");
  }

  // 3. Cross-code #2 leads by > 1.3 margin (e.g. +2.4): DOES promote to #1.
  {
    auto fifo = rime::New<rime::FifoTranslation>();
    fifo->Append(make_3comp("我", "今天", "天汽", 3, -4.0));
    fifo->Append(make_3comp("我", "今天", "天气", 4, -2.0));
    auto out = filter->Apply(fifo, nullptr);
    ASSERT_FALSE(out->exhausted());
    EXPECT_EQ(out->Peek()->text(), "我今天天气");
  }
}

TEST_F(GrammarCompatTest, Stage2DoesNotSkipTwoComponentSentenceWithOovWord) {
  // Neither "天好" nor "天发" is in vocab as a 2-char token; "好" has strong
  // positive bias (-0.2) vs "发" (-9.0). Even with 0 preceding context and
  // <= 2 sentence components, Stage-2 MUST NOT skip reranking when a sentence
  // contains a multi-char OOV component.
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(model_path_, {},
                                             {{"好", -0.2f}, {"发", -9.0f}}));
  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetString("lm/dict_weighted", "false");
  engine->ApplySchema(new rime::Schema("oov_2comp_rerank_schema", cfg));

  auto* filter_comp = rime::Filter::Require("lm_reranker");
  ASSERT_NE(filter_comp, nullptr);
  rime::the<rime::Filter> filter(
      filter_comp->Create(rime::Ticket(engine.get(), "lm_reranker")));
  ASSERT_TRUE(filter);

  auto make_2comp = [](const std::string& w1, const std::string& w2) {
    auto s = rime::New<rime::Sentence>(nullptr);
    DictEntry e1, e2;
    e1.text = w1;
    e1.code.push_back(1);
    e1.weight = -2.0;
    e2.text = w2;
    e2.code.push_back(2);
    e2.code.push_back(3);
    e2.weight = -2.0;
    s->Extend(e1, 2, -2.0);
    s->Extend(e2, 6, -4.0);
    return s;
  };

  auto fifo = rime::New<rime::FifoTranslation>();
  fifo->Append(make_2comp("我", "天发"));
  fifo->Append(make_2comp("我", "天好"));
  auto out = filter->Apply(fifo, nullptr);
  ASSERT_FALSE(out->exhausted());
  EXPECT_EQ(out->Peek()->text(), "我天好");
}

TEST_F(GrammarCompatTest,
       SpeculativeSecondPassDoesNotPollutePrimaryCacheOrOovRing) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(
      model_path_, {},
      {{"天", -0.6f}, {"气", -0.5f}, {"好", -0.4f}, {"发", -6.0f}}));
  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  auto* grammar_comp = rime::Grammar::Require("grammar");
  ASSERT_NE(grammar_comp, nullptr);
  rime::the<rime::Grammar> g(grammar_comp->Create(nullptr));
  ASSERT_TRUE(g);

  // Turn 1 primary pass: seed primary context + OOV prefix, then hit the
  // 48-context budget.
  PredictionService::instance().BumpTurnEpoch();
  const double baseline_score = g->Query("今天", "天气好", false);
  ASSERT_TRUE(std::isfinite(baseline_score));
  g->Query("我", "天气", false);  // advances in_beam_ = true

  // Same turn_epoch second pass (mirrors BuildTouchCorrectionCandidates' Poet):
  // resets turn with context="" after in_beam_=true -> speculative mode.
  // Flood 48 distinct speculative contexts + OOV words; must NOT evict "今天"
  // from primary cache!
  g->Query("", "天", false);
  for (int i = 0; i < static_cast<int>(kMaxNewContextsPerTurn); ++i) {
    std::string ctx;
    EncodeUtf8(0x6100u + static_cast<uint32_t>(i), &ctx);
    EncodeUtf8(0x6200u + static_cast<uint32_t>(i), &ctx);
    const double spec_sc = g->Query(ctx, "天气好", false);
    EXPECT_TRUE(std::isfinite(spec_sc));
    EXPECT_LE(spec_sc, -0.05);
  }

  // Turn 2 primary pass: exhaust the 48-context new-compute budget FIRST on
  // unrelated prefixes, then query "今天" -> MUST still hit primary cache
  // (NOT evicted by the speculative pass!) and reproduce exact baseline_score!
  PredictionService::instance().BumpTurnEpoch();
  for (int i = 0; i < static_cast<int>(kMaxNewContextsPerTurn) + 4; ++i) {
    std::string ctx;
    EncodeUtf8(0x6300u + static_cast<uint32_t>(i), &ctx);
    EncodeUtf8(0x6400u + static_cast<uint32_t>(i), &ctx);
    g->Query(ctx, "天", false);
  }
  // If "今天" had been evicted by the speculative pass, allow_new_ctx=false
  // would return nullptr and degrade "天气好" to static unigram fallback.
  const double after_spec_score = g->Query("今天", "天气好", false);
  EXPECT_NEAR(after_spec_score, baseline_score, 1e-5);
}

TEST_F(GrammarCompatTest,
       Stage2CrossCodeMarginScalesWithMultipleUntonedSyllableDiffs) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(
      model_path_, {},
      {{"我", -1.0f}, {"天", -1.0f}, {"气", -1.0f}, {"好", -1.0f}}));
  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.enable_grammar = 0;
  opts.enable_reranker = 1;
  opts.rerank_scale = 1.0f;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* filter_comp = rime::Filter::Require("lm_reranker");
  ASSERT_NE(filter_comp, nullptr);
  rime::the<rime::Filter> filter(
      filter_comp->Create(rime::Ticket(engine.get(), "lm_reranker")));
  ASSERT_TRUE(filter);

  auto make_sent = [](const std::vector<rime::SyllableId>& codes,
                      double last_weight) {
    auto s = rime::New<rime::Sentence>(nullptr);
    rime::DictEntry e1, e2, e3;
    e1.text = "我";
    e1.code.push_back(codes[0]);
    e1.weight = -2.0;
    e2.text = "天";
    e2.code.push_back(codes[1]);
    e2.weight = -2.0;
    e3.text = "好";
    e3.code.push_back(codes[2]);
    e3.weight = last_weight;
    s->Extend(e1, 2, -2.0);
    s->Extend(e2, 4, -4.0);
    s->Extend(e3, 6, -4.0 + last_weight);
    return s;
  };

  // Two differing syllables ({1,2,3} vs {1,9,10}) require > 1.3 + 2.5 = 3.8
  // margin: a +2.2 lead must NOT displace clean #1, while +4.5 DOES displace.
  {
    auto fifo = rime::New<rime::FifoTranslation>();
    auto top = make_sent({1, 2, 3}, -5.0);
    auto two_diff = make_sent({1, 9, 10}, -2.8);  // +2.2 lead (< 3.8)
    fifo->Append(top);
    fifo->Append(two_diff);
    auto out = filter->Apply(fifo, nullptr);
    ASSERT_FALSE(out->exhausted());
    auto first = rime::As<rime::Sentence>(
        rime::Candidate::GetGenuineCandidate(out->Peek()));
    ASSERT_TRUE(first);
    EXPECT_EQ(first->code(), top->code());
  }
  {
    auto fifo = rime::New<rime::FifoTranslation>();
    auto top = make_sent({1, 2, 3}, -7.0);
    auto two_diff = make_sent({1, 9, 10}, -2.5);  // +4.5 lead (> 3.8)
    fifo->Append(top);
    fifo->Append(two_diff);
    auto out = filter->Apply(fifo, nullptr);
    ASSERT_FALSE(out->exhausted());
    auto first = rime::As<rime::Sentence>(
        rime::Candidate::GetGenuineCandidate(out->Peek()));
    ASSERT_TRUE(first);
    EXPECT_EQ(first->code(), two_diff->code());
  }
}

TEST_F(GrammarCompatTest, ResolvesSmartNamespaceDictionaryForLuaWrappedSchema) {
  rime::Config cfg;
  // Mirrors moran.schema.yaml: primary translator is invoked dynamically via a
  // Lua wrapper (`lua_translator@*moran_express_translator@with_reorder`), so
  // `translator/dictionary` is absent and the dictionary lives under `smart/`.
  auto translators = rime::New<rime::ConfigList>();
  translators->Append(rime::New<rime::ConfigValue>("punct_translator"));
  translators->Append(rime::New<rime::ConfigValue>(
      "lua_translator@*moran_express_translator@with_reorder"));
  cfg.SetItem("engine/translators", translators);
  cfg.SetString("smart/dictionary", "moran.extended");
  cfg.SetBool("smart/contextual_suggestions", true);

  EffectiveLmConfig eff;
  std::string ns;
  std::string dict_name;
  ASSERT_TRUE(
      DictPrefixRecall::ResolveDictionaryTarget(&cfg, eff, &ns, &dict_name));
  EXPECT_EQ(ns, "smart");
  EXPECT_EQ(dict_name, "moran.extended");

  // Explicit `translator/dictionary` still takes precedence over `smart/`.
  cfg.SetString("translator/dictionary", "wanxiang");
  ASSERT_TRUE(
      DictPrefixRecall::ResolveDictionaryTarget(&cfg, eff, &ns, &dict_name));
  EXPECT_EQ(ns, "translator");
  EXPECT_EQ(dict_name, "wanxiang");
}

namespace {

class MockOctagramGrammar : public rime::Grammar {
 public:
  MockOctagramGrammar(double floor_penalty,
                      std::map<std::pair<std::string, std::string>, double> hits)
      : floor_penalty_(floor_penalty), hits_(std::move(hits)) {}

  double Query(const rime::string& context,
               const rime::string& word,
               bool /*is_rear*/) override {
    if (context.empty())
      return floor_penalty_;
    auto it = hits_.find({context, word});
    if (it != hits_.end())
      return it->second;
    return floor_penalty_;
  }

 private:
  double floor_penalty_ = -12.0;
  std::map<std::pair<std::string, std::string>, double> hits_;
};

class MockOctagramComponent : public rime::Grammar::Component {
 public:
  explicit MockOctagramComponent(
      std::map<std::pair<std::string, std::string>, double> hits)
      : hits_(std::move(hits)) {}

  rime::Grammar* Create(rime::Config* config) override {
    double floor = -12.0;
    if (config) {
      config->GetDouble("grammar/non_collocation_penalty", &floor);
    }
    return new MockOctagramGrammar(floor, hits_);
  }

 private:
  std::map<std::pair<std::string, std::string>, double> hits_;
};

struct ScopedDelegateReset {
  LmGrammarComponent* comp = nullptr;
  ~ScopedDelegateReset() {
    if (comp)
      comp->SetDelegateForTesting(nullptr);
  }
};

}  // namespace

TEST_F(GrammarCompatTest,
       HybridProxyPassThroughWhenLmDisabledAndZeroResourcesOpened) {
  auto* comp = dynamic_cast<LmGrammarComponent*>(
      rime::Registry::instance().Find("grammar"));
  ASSERT_NE(comp, nullptr);
  ScopedDelegateReset guard{comp};

  comp->SetDelegateForTesting(std::make_unique<MockOctagramComponent>(
      std::map<std::pair<std::string, std::string>, double>{
          {{"我去", "机场"}, -2.5},
      }));

  // Schema WITHOUT grammar/language still returns nullptr when LM is OFF.
  rime::Config no_gram_cfg;
  EXPECT_EQ(comp->Create(&no_gram_cfg), nullptr);
  EXPECT_FALSE(HasLiveOctagramForConfig(&no_gram_cfg));

  // Schema WITH grammar/language proxies Octagram verbatim with zero LM I/O.
  rime::Config gram_cfg;
  gram_cfg.SetString("grammar/language", "wanxiang-lts-zh-hans");
  gram_cfg.SetDouble("grammar/non_collocation_penalty", -6.0);
  EXPECT_TRUE(HasLiveOctagramForConfig(&gram_cfg));

  rime::the<rime::Grammar> g(comp->Create(&gram_cfg));
  ASSERT_TRUE(g);
  EXPECT_DOUBLE_EQ(g->Query("我去", "机场", false), -2.5);
  EXPECT_DOUBLE_EQ(g->Query("我去", "未命中", false), -6.0);
  EXPECT_DOUBLE_EQ(g->Query("", "机场", false), -6.0);
  EXPECT_FALSE(PredictionService::instance().HasLoadedModelForTesting());
  EXPECT_FALSE(PredictionService::instance().HasOpenUserDbForTesting());
  EXPECT_FALSE(PredictionService::instance().HasArenaForTesting());
}

TEST_F(GrammarCompatTest,
       PureDynamicProxyEitherOrHotToggleNeverMixesOctagramAndNeuralScores) {
  // RIMELM02 strongly prefers "机场" (-0.3) over "机长" (-9.0), while Mock
  // Octagram strongly prefers "机长" (-1.2) over "机场" (-12.0 floor).
  // Under pure Either-Or proxy:
  //   - LM OFF => 100% Octagram ("机长" = -1.2 > "机场" = -12.0, 0 LM files).
  //   - LM ON  => 100% RIMELM02 ("机场" >> "机长", zero .gram score mixing!).
  ASSERT_TRUE(test_util::WriteSyntheticLmBinV2(
      model_path_, {}, {{"机场", -0.3f}, {"机长", -9.0f}}));

  auto* comp = dynamic_cast<LmGrammarComponent*>(
      rime::Registry::instance().Find("grammar"));
  ASSERT_NE(comp, nullptr);
  ScopedDelegateReset guard{comp};

  comp->SetDelegateForTesting(std::make_unique<MockOctagramComponent>(
      std::map<std::pair<std::string, std::string>, double>{
          {{"我去", "机长"}, -1.2},
      }));

  rime::Config gram_cfg;
  gram_cfg.SetString("grammar/language", "wanxiang-lts-zh-hans");
  gram_cfg.SetDouble("grammar/non_collocation_penalty", -12.0);

  // 1. Created while LM is OFF: exact Octagram pass-through, 0 LM resources.
  rime::the<rime::Grammar> g(comp->Create(&gram_cfg));
  ASSERT_TRUE(g);
  EXPECT_DOUBLE_EQ(g->Query("我去", "机长", false), -1.2);
  EXPECT_DOUBLE_EQ(g->Query("我去", "机场", false), -12.0);
  EXPECT_FALSE(PredictionService::instance().HasLoadedModelForTesting());

  // 2. Hot-enable LM: RIMELM02 takes 100% independent control ("机场" wins
  //    decisively, NOT held back by Octagram's -1.2 hit on "机长"!).
  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  const double s_good = g->Query("我去", "机场", false);
  const double s_bad = g->Query("我去", "机长", false);
  EXPECT_GT(s_good, -2.0);
  EXPECT_LT(s_bad, -10.0);
  EXPECT_GT(s_good, s_bad + 8.0);

  // 3. Grammar created WHILE LM IS ON does NOT eagerly instantiate Octagram
  //    delegate, yet lazily instantiates it on demand if LM is hot-disabled!
  rime::the<rime::Grammar> g_created_on(comp->Create(&gram_cfg));
  ASSERT_TRUE(g_created_on);
  auto* ng_on = dynamic_cast<NeuralGrammar*>(g_created_on.get());
  ASSERT_NE(ng_on, nullptr);
  EXPECT_FALSE(ng_on->has_octagram_delegate_for_testing());
  EXPECT_GT(g_created_on->Query("我去", "机场", false),
            g_created_on->Query("我去", "机长", false) + 8.0);

  // Hot-disable LM: both g and g_created_on revert 100% to Octagram!
  opts.enabled = 0;
  ASSERT_TRUE(rime_lm_configure(&opts));
  EXPECT_DOUBLE_EQ(g->Query("我去", "机长", false), -1.2);
  EXPECT_DOUBLE_EQ(g->Query("我去", "机场", false), -12.0);
  EXPECT_DOUBLE_EQ(g_created_on->Query("我去", "机长", false), -1.2);
  EXPECT_TRUE(ng_on->has_octagram_delegate_for_testing());
}

TEST_F(GrammarCompatTest,
       PrefixChainStateThreadingBreaksPoetTwoWordHorizonTruncation) {
  // 5-word sentence: w1 ("梦境" vs "广播") -> w2 ("自己") -> w3 ("经常") ->
  // w4 ("在" + "梦里") -> w5 ("想到" vs "响到").
  // Notice w2 + w3 + w4 are shared intermediate words! Standard Rime Poet
  // truncates Line::context() to the last 2 words ("在梦里"), completely
  // forgetting w1! With Prefix-Chain State Threading in NeuralGrammar, the full
  // prefix ("梦境自己经常在梦里" vs "广播自己经常在梦里") is threaded into
  // Lm3Model's Transformer KV cache so pure Transformer self-attention from w1
  // disambiguates w5 at position 5!
  ASSERT_TRUE(test_util::WriteSyntheticLmBinFull(
      model_path_,
      {"梦境", "广播", "梦里"},
      {
          {"想到", -3.0f},
          {"响到", -3.0f},
      },
      {},
      {},
      0.0001f,
      {
          {"梦境", +0.015f},
          {"想到", +0.015f},
          {"广播", -0.015f},
          {"响到", -0.015f},
      }));

  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  auto build_5word_graph = [](const std::string& w1) {
    WordGraph graph;
    auto add_edge = [&](int s, int e, const std::string& text) {
      auto entry = rime::New<DictEntry>();
      entry->text = text;
      entry->weight = 0.0;
      graph[s][e].push_back(entry);
    };
    add_edge(0, 2, w1);
    add_edge(2, 4, "自己");
    add_edge(4, 6, "经常");
    add_edge(6, 7, "在");
    add_edge(7, 9, "梦里");
    add_edge(9, 11, "响到");  // listed first with equal lexical weight
    add_edge(9, 11, "想到");
    return graph;
  };

  Poet poet(nullptr, nullptr);
  PredictionService::instance().BumpTurnEpoch();
  auto sent_dream = poet.MakeSentence(build_5word_graph("梦境"), 11, "");
  ASSERT_TRUE(sent_dream);
  EXPECT_EQ(sent_dream->text(), "梦境自己经常在梦里想到");

  PredictionService::instance().BumpTurnEpoch();
  auto sent_radio = poet.MakeSentence(build_5word_graph("广播"), 11, "");
  ASSERT_TRUE(sent_radio);
  EXPECT_EQ(sent_radio->text(), "广播自己经常在梦里响到");
}

TEST_F(GrammarCompatTest,
       AssociationUtilityHeadSuppressesOpenStopwordsAndLiftsMultiCharPhrases) {
  // Stopwords ("的", "了", "是") have HIGHER raw conditional logp (-1.4..-1.6)
  // than 3-4 char conversational phrases ("不早了", "没问题", "周末愉快",
  // logp = -2.1..-2.3), which is true in natural Chinese text.
  // Under RIMELM02's dedicated Association Utility Head:
  //   - PredictNextWords lifts the multi-char phrases to Top-3 and defers all
  //     low-certainty (< -0.85) stopwords out of Top-3.
  //   - Sentence-making ScoreGrammarTransition ignores assoc_utility_fp16 so
  //     natural grammar probabilities remain 100% undistorted!
  ASSERT_TRUE(test_util::WriteSyntheticLmBinV2(
      model_path_, {},
      {
          {"的", -1.4f},
          {"了", -1.5f},
          {"是", -1.6f},
          {"不早了", -2.1f},
          {"没问题", -2.2f},
          {"周末愉快", -2.3f},
      },
      {
          {"的", {-1.8f, kLmAssocFlagStopword}},
          {"了", {-1.7f, kLmAssocFlagStopword}},
          {"是", {-1.7f, kLmAssocFlagStopword}},
          {"不早了", {+0.45f, kLmAssocFlagConversationalPhrase}},
          {"没问题", {+0.45f, kLmAssocFlagConversationalPhrase}},
          {"周末愉快", {+0.50f, kLmAssocFlagConversationalPhrase}},
      },
      64u, 256u, 2u, 512u, 0.00001f));

  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.max_predictions = 4;
  opts.dict_prefix_weight = 0.0f;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  RimeLmPredictCandidate cands[4]{};
  const size_t n = rime_lm_predict_next_words(0, "时间", cands, 4);
  ASSERT_GE(n, 3u);
  for (size_t i = 0; i < 3u; ++i) {
    const std::string t(cands[i].text);
    EXPECT_TRUE(t == "不早了" || t == "没问题" || t == "周末愉快")
        << "Rank " << i << " unexpectedly held by: " << t;
  }

  // Meanwhile Stage-1 Grammar scoring preserves raw natural-language log P
  // ("的" > "不早了") so full-sentence grammar is never distorted by
  // association keystroke utility!
  const auto eff = LmConfigManager::instance().Resolve(nullptr);
  const double gram_de = PredictionService::instance().ScoreGrammarTransition(
      eff, false, "时间", "的", true, nullptr);
  const double gram_phrase =
      PredictionService::instance().ScoreGrammarTransition(
          eff, false, "时间", "不早了", true, nullptr);
  EXPECT_GT(gram_de, gram_phrase);
}

TEST_F(GrammarCompatTest,
       Stage2DeBiasesSameCodeSplitAndPenalizesStrayTraditionalInSimplified) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(
      model_path_, {"无论", "身处", "河景", "何", "境", "不要", "头发"},
      {
          {"何", -1.0f},
          {"境", -1.0f},
          {"河景", -7.5f},
          {"头发", -1.0f},
      },
      {}, 0.0001f));

  const std::string model_str = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  cfg->SetString("lm/dict_weighted", "true");
  engine->ApplySchema(new rime::Schema("stage2_debias_schema", cfg));

  auto* filter_comp = rime::Filter::Require("lm_reranker");
  ASSERT_NE(filter_comp, nullptr);
  rime::the<rime::Filter> filter(
      filter_comp->Create(rime::Ticket(engine.get(), "lm_reranker")));

  // 1. Same-code split sentence ("何"+"境", base_score = -19.5) must defeat
  //    1-compound sentence ("河景", base_score = -11.6) when LM strongly
  //    prefers "何境", because Stage-2 de-biases same-code dict split penalties.
  auto make_sent = [](const std::vector<std::pair<std::string, double>>& cs) {
    auto s = rime::New<rime::Sentence>(nullptr);
    size_t pos = 0;
    double cum = 0.0;
    for (const auto& [txt, w] : cs) {
      DictEntry e;
      e.text = txt;
      e.weight = w;
      pos += CountUtf8Codepoints(txt);
      cum += w;
      s->Extend(e, pos, cum);
    }
    return s;
  };
  auto s_compound =
      make_sent({{"无论", -6.9}, {"身处", -9.0}, {"河景", -11.6}});
  auto s_split = make_sent(
      {{"无论", -6.9}, {"身处", -9.0}, {"何", -8.5}, {"境", -11.0}});
  auto fifo = rime::New<rime::FifoTranslation>();
  fifo->Append(s_compound);
  fifo->Append(s_split);
  auto out = filter->Apply(fifo, nullptr);
  ASSERT_FALSE(out->exhausted());
  EXPECT_EQ(out->Peek()->text(), "无论身处何境");

  // 2. Stray traditional char ('髮' from embedded S2T table) mixed with
  //    simplified '头' ('头' -> '頭' in embedded S2T) must be penalized in
  //    simplified mode even if its lexical weight is slightly higher!
  auto s_trad_leak = make_sent({{"不要", -5.0}, {"头髮", -5.0}});
  auto s_simp = make_sent({{"不要", -5.0}, {"头发", -5.5}});
  auto fifo2 = rime::New<rime::FifoTranslation>();
  fifo2->Append(s_trad_leak);
  fifo2->Append(s_simp);
  auto out2 = filter->Apply(fifo2, nullptr);
  ASSERT_FALSE(out2->exhausted());
  EXPECT_EQ(out2->Peek()->text(), "不要头发");
}

#if defined(__APPLE__)
TEST_F(GrammarCompatTest, RuntimeDirtyPhysFootprintUnder2MBHardBudget) {
  const char* bin_env = std::getenv("RIME_LM_TEST_BIN");
  std::string use_model = (bin_env && std::filesystem::exists(bin_env))
                              ? bin_env
                              : model_path_.string();
  if (use_model == model_path_.string()) {
    ASSERT_TRUE(test_util::WriteSyntheticLmBin(model_path_));
  }

  auto query_footprint = []() -> uint64_t {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&info),
                  &count) == KERN_SUCCESS) {
      return info.phys_footprint;
    }
    return 0;
  };

  // Baseline with everything unloaded.
  rime_lm_trim_memory();
  const uint64_t fp_before = query_footprint();

  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = use_model.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  // Exercise full prediction + user learning + Stage-1 Grammar scoring.
  ASSERT_TRUE(rime_lm_learn_predicted_word(0, "今天", "天气", false));
  RimeLmPredictCandidate cands[8]{};
  rime_lm_predict_next_words(0, "今天", cands, 8);
  rime::the<rime::Grammar> g(
      rime::Grammar::Require("grammar")->Create(nullptr));
  ASSERT_TRUE(g);
  g->Query("今天", "天气", false);
  rime_lm_flush_user_db();

  const uint64_t fp_active = query_footprint();
  const int64_t delta_bytes =
      static_cast<int64_t>(fp_active) - static_cast<int64_t>(fp_before);

  rime_lm_trim_memory();
  const uint64_t fp_after_trim = query_footprint();

  std::cout << "[MEM] phys_footprint before=" << (fp_before / 1024.0)
            << "KB active=" << (fp_active / 1024.0)
            << "KB delta=" << (delta_bytes / 1024.0)
            << "KB after_trim=" << (fp_after_trim / 1024.0) << "KB\n";

  // Bounded RIMELM03 dirty phys_footprint: < 2.0 MB for compact synthetic
  // fixtures, and < 10.0 MB for full production lm.bin (matching <= 10 MB iOS
  // Tier-1 architectural budget; demand-paged active delta is ~1.1 MB).
  const int64_t budget_bytes =
      (use_model == model_path_.string()) ? (2 * 1024 * 1024) : (10 * 1024 * 1024);
  EXPECT_LT(delta_bytes, budget_bytes);
}

TEST_F(GrammarCompatTest,
       FullLoadDirtyArenaAndPrefixChainStaysUnder2MBHardBudget) {
  const char* bin_env = std::getenv("RIME_LM_TEST_BIN");
  std::string use_model = (bin_env && std::filesystem::exists(bin_env))
                              ? bin_env
                              : model_path_.string();
  if (use_model == model_path_.string()) {
    ASSERT_TRUE(test_util::WriteSyntheticLmBin(model_path_));
  }

  auto query_footprint = []() -> uint64_t {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&info),
                  &count) == KERN_SUCCESS) {
      return info.phys_footprint;
    }
    return 0;
  };

  NeuralGrammar::SetDisableWallclockBudgetForTesting(1);
  rime_lm_trim_memory();
  const uint64_t fp_before = query_footprint();

  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = use_model.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  // Pre-build 600 distinct CJK tokens on a separate vector BEFORE baseline?
  // Even better: construct short stack buffers on the fly so test harness
  // strings don't inflate process footprint; all measured dirty memory belongs
  // strictly to plugins/lm!
  static const char* kChars[32] = {
      "今", "天", "我", "们", "在", "北", "京", "讨", "论", "语", "言",
      "模", "型", "输", "入", "法", "性", "能", "优", "化", "發", "頭",
      "體", "國", "學", "習", "實", "驗", "龘", "靐", "齉", "鬱"};

  // 1. Populate UserNgramStore with 512 distinct learned transitions.
  for (int i = 0; i < 512; ++i) {
    std::string ctx = std::string(kChars[i & 31]) + kChars[(i >> 3) & 31] +
                      kChars[(i >> 5) & 31];
    std::string w = std::string(kChars[(i + 7) & 31]) + kChars[(i + 13) & 31];
    ASSERT_TRUE(rime_lm_learn_predicted_word(0, ctx.c_str(), w.c_str(), false));
  }
  rime_lm_flush_user_db();

  rime::the<rime::Grammar> g(
      rime::Grammar::Require("grammar")->Create(nullptr));
  ASSERT_TRUE(g);

  // 2. Drive 3 turns saturating all 192 primary slots, 36 OOV slots, 96
  //    speculative slots (all 320 Arena slots = full 1,616 KB Arena dirtied),
  //    256 str_to_tok entries, 128 word_tok_cache entries, 8 KB trad_bmp_bits_,
  //    and 520+ NeuralGrammar::prefix_chain_ entries simultaneously!
  for (int turn = 0; turn < 3; ++turn) {
    PredictionService::instance().BumpTurnEpoch();
    // Root query + 220 chained primary extensions + 320 extra prefix_chain keys
    g->Query("", kChars[turn & 31], false);
    std::string chain_ctx = kChars[turn & 31];
    for (int i = 0; i < 520; ++i) {
      const char* w1 = kChars[(i + turn) & 31];
      const char* w2 = kChars[(i * 3 + 5) & 31];
      std::string word = std::string(w1) + w2;
      g->Query(chain_ctx, word, false);
      // Fork distinct branches from root/short prefixes so prefix_chain_ grows
      // past 500 live entries in the final turn while primary slots fill up.
      std::string branch = std::string(kChars[turn & 31]) +
                           kChars[(i >> 4) & 31] + kChars[i & 15];
      g->Query(kChars[turn & 31], branch, false);
      if ((i & 7) == 0 && chain_ctx.size() < 72u) {
        chain_ctx += w1;
      } else {
        chain_ctx = std::string(kChars[turn & 31]) + branch;
      }
    }
    // Trigger secondary/speculative pass (fills the 96 speculative slots).
    g->Query("", "天气", false);
    for (int s = 0; s < 100; ++s) {
      std::string sctx = std::string("天气") + kChars[s & 31] +
                         kChars[(s >> 2) & 31] + kChars[(s >> 4) & 31];
      g->Query(sctx, kChars[(s + 9) & 31], false);
    }
    RimeLmPredictCandidate cands[8]{};
    rime_lm_predict_next_words(0, "今天天氣", cands, 8);
  }

  // Measure while NeuralGrammar (`g`), full dirty 1,616 KB Arena, 8 KB trad
  // bitset, and 512-entry UserNgramStore are ALL live in RAM simultaneously!
  const uint64_t fp_full_active = query_footprint();
  const int64_t delta_full_bytes =
      static_cast<int64_t>(fp_full_active) - static_cast<int64_t>(fp_before);

  g.reset();
  rime_lm_trim_memory();
  const uint64_t fp_after_trim = query_footprint();
  const int64_t residual_bytes =
      static_cast<int64_t>(fp_after_trim) - static_cast<int64_t>(fp_before);
  NeuralGrammar::SetDisableWallclockBudgetForTesting(-1);

  std::cout << "[MEM-FULL] phys_footprint before=" << (fp_before / 1024.0)
            << "KB full_active=" << (fp_full_active / 1024.0)
            << "KB delta=" << (delta_full_bytes / 1024.0)
            << "KB after_trim=" << (fp_after_trim / 1024.0)
            << "KB residual=" << (residual_bytes / 1024.0) << "KB\n";

  // Bounded RIMELM03 dirty phys_footprint under 100% KV ring saturation:
  // < 2.0 MB for compact synthetic fixtures, < 10.0 MB for full production
  // lm.bin (matching <= 10 MB iOS Tier-1 architectural budget).
  const int64_t budget_bytes =
      (use_model == model_path_.string()) ? (2 * 1024 * 1024) : (10 * 1024 * 1024);
  EXPECT_LT(delta_full_bytes, budget_bytes);
  // Arena mmap must be completely unmapped on trim (leaving only libmalloc
  // small-magazine cache <= 256 KB).
  EXPECT_FALSE(PredictionService::instance().HasArenaForTesting());
  EXPECT_LE(residual_bytes, 256 * 1024);
}
#endif

TEST_F(GrammarCompatTest,
       DeterministicWallclockSwitchAndSlowDevicePreGrammarCap) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(model_path_));
  const std::string mp = model_path_.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = mp.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  rime::the<rime::Grammar> g(
      rime::Grammar::Require("grammar")->Create(nullptr));
  ASSERT_TRUE(g);
  auto* ng = dynamic_cast<NeuralGrammar*>(g.get());
  ASSERT_NE(ng, nullptr);

  static const char* kToks[16] = {"今", "天", "天", "气", "真", "好", "我", "们",
                                  "一", "起", "去", "公", "园", "散", "步", "吧"};
  auto make_unique_ctx = [&](int idx) -> std::string {
    // Use 4-token prefixes from synthetic vocab ("今天", "天气", "真好", "我们").
    static const char* kWords[4] = {"今天", "天气", "真好", "我们"};
    std::string s;
    int x = idx + 1;
    for (int d = 0; d < 6; ++d) {
      s += kWords[(x + d) & 3];
      x >>= 1;
    }
    (void)kToks;
    return s;
  };

  // 1. Slow older-device Table::Query simulation (compose started 25 ms ago):
  //    Pre-grammar deduction cap (6 ms) must preserve >= 9.5 ms for LM so 48
  //    distinct new contexts are NOT truncated at the 32-step floor.
  NeuralGrammar::SetDisableWallclockBudgetForTesting(0);
  ng->reset_budget_overrun_turns_for_testing();
  PredictionService::instance().BumpTurnEpoch();
  PredictionService::MarkThreadComposeStartAtForTesting(
      std::chrono::steady_clock::now() - std::chrono::milliseconds(25));
  g->Query("", "今天", false);
  for (int i = 0; i < 48; ++i) {
    g->Query(make_unique_ctx(i), "天气", false);
  }
  EXPECT_EQ(ng->budget_overrun_turns_for_testing(), 0u);
  EXPECT_GE(ng->new_contexts_this_turn_for_testing(), 40u);
  PredictionService::ClearThreadComposeStart();

  // 2. Production wall-clock budget MUST fire when actual LM turn exceeds cap,
  //    and public C / hamster:: runtime stats API MUST report exact counts.
  rime_lm_trim_memory();
  ASSERT_TRUE(rime_lm_configure(&opts));
  hamster::reset_lm_runtime_stats();
  ng->reset_budget_overrun_turns_for_testing();
  PredictionService::instance().BumpTurnEpoch();
  PredictionService::MarkThreadComposeStart();
  g->Query("", "今天", false);
  for (int i = 0; i < 20; ++i) {
    g->Query(make_unique_ctx(i), "天气", false);
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(18));
  for (int i = 20; i < 55; ++i) {
    g->Query(make_unique_ctx(i), "天气", false);
  }
  EXPECT_EQ(ng->budget_overrun_turns_for_testing(), 1u);
  hamster::LmRuntimeStatsC pub_stats{};
  hamster::init_lm_runtime_stats(&pub_stats);
  ASSERT_TRUE(hamster::get_lm_runtime_stats(&pub_stats));
  EXPECT_EQ(pub_stats.grammar_turns, 1u);
  EXPECT_EQ(pub_stats.budget_overrun_turns, 1u);
  EXPECT_GT(pub_stats.arena_bytes, 0u);
  const size_t capped_new_ctxs = ng->new_contexts_this_turn_for_testing();
  EXPECT_LT(capped_new_ctxs, 55u);
  PredictionService::ClearThreadComposeStart();

  // 3. RIME_LM_DISABLE_WALLCLOCK_BUDGET=1 MUST ignore wall-clock delays and
  //    evaluate every context deterministically.
  rime_lm_trim_memory();
  ASSERT_TRUE(rime_lm_configure(&opts));
  ng->reset_budget_overrun_turns_for_testing();
  NeuralGrammar::SetDisableWallclockBudgetForTesting(-1);
  setenv("RIME_LM_DISABLE_WALLCLOCK_BUDGET", "1", 1);
  PredictionService::instance().BumpTurnEpoch();
  PredictionService::MarkThreadComposeStart();
  g->Query("", "今天", false);
  for (int i = 0; i < 20; ++i) {
    g->Query(make_unique_ctx(i), "天气", false);
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  for (int i = 20; i < 55; ++i) {
    g->Query(make_unique_ctx(i), "天气", false);
  }
  EXPECT_EQ(ng->budget_overrun_turns_for_testing(), 0u);
  EXPECT_GT(ng->new_contexts_this_turn_for_testing(), capped_new_ctxs);

  unsetenv("RIME_LM_DISABLE_WALLCLOCK_BUDGET");
  PredictionService::ClearThreadComposeStart();
  NeuralGrammar::SetDisableWallclockBudgetForTesting(-1);
}

TEST_F(GrammarCompatTest,
       UserDbFailureBackoffPrewarmSelectHookAndMidBeamTurnSafety) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(model_path_));
  const std::string mp = model_path_.string();

  // 1. Prewarm maps model without dirtying the 1.6 MB Arena (#13).
  rime_lm_trim_memory();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.model_path = mp.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));
  EXPECT_TRUE(hamster::prewarm_lm());
  EXPECT_TRUE(PredictionService::instance().HasLoadedModelForTesting());
  EXPECT_FALSE(PredictionService::instance().HasArenaForTesting());

  // 2. Failed user_db open (pointing user_db_path at an existing directory)
  //    backs off cleanly instead of retrying on every Grammar::Query (#2).
  auto bad_db_dir = dir_ / "unopenable_db_dir";
  std::filesystem::create_directories(bad_db_dir);
  const std::string bad_db_str = bad_db_dir.string();
  rime_lm_trim_memory();
  opts.user_db_path = bad_db_str.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  rime::the<rime::Grammar> g(
      rime::Grammar::Require("grammar")->Create(nullptr));
  ASSERT_TRUE(g);
  auto* ng = dynamic_cast<NeuralGrammar*>(g.get());
  ASSERT_NE(ng, nullptr);

  const auto t0 = std::chrono::steady_clock::now();
  PredictionService::instance().BumpTurnEpoch();
  for (int i = 0; i < 64; ++i) {
    g->Query("", "今天", false);
  }
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
  EXPECT_LT(elapsed_ms, 100);
  EXPECT_FALSE(PredictionService::instance().HasOpenUserDbForTesting());

  // Restore valid user_db_path.
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  // 3. Mid-beam collision where Line::context() == turn_root_context_ ("今天")
  //    AND mid-beam cross-thread turn_epoch bump while compose_seq is active
  //    MUST NOT wipe prefix_chain_ or reset new_contexts_this_turn_ (#9a, #9b).
  hamster::reset_lm_runtime_stats();
  PredictionService::MarkThreadComposeStart();
  g->Query("今天", "今天", false);  // Root query: inserts "今天" into prefix_chain_
  g->Query("今天", "天气", false);  // Enters beam? Wait: context == root before in_beam_!
  g->Query("今天天气", "真好", false);  // Now in_beam_ == true!
  const size_t ctx_before_collision = ng->new_contexts_this_turn_for_testing();
  ASSERT_GE(ctx_before_collision, 1u);

  // Simulate another thread calling PredictNextWords (which bumps turn_epoch_)
  // AND Poet querying context == turn_root_context_ ("今天") mid-beam!
  RimeLmPredictCandidate cands[4]{};
  rime_lm_predict_next_words(0, "今天", cands, 4);
  g->Query("今天", "散步", false);
  // Turn must NOT have been reset!
  EXPECT_GE(ng->new_contexts_this_turn_for_testing(), ctx_before_collision);
  hamster::LmRuntimeStatsC st{};
  hamster::init_lm_runtime_stats(&st);
  ASSERT_TRUE(hamster::get_lm_runtime_stats(&st));
  EXPECT_EQ(st.grammar_turns, 1u);
  PredictionService::ClearThreadComposeStart();

  // 4. Partial selection select_notifier hook (#8) BEFORE Segment::Close():
  //    In real Rime, the active segment has seg.end == 11 (== caret_pos) when
  //    at_front select_notifier fires, while the chosen partial candidate has
  //    cand->end() == 5 (< 11). Verify partial selection captures "你好" while
  //    full-length selection (cand->end() == 11) clears compose prefix, and
  //    compose_seq expires after 250 ms TTL.
  std::unique_ptr<rime::Engine> engine(rime::Engine::Create());
  ASSERT_NE(engine, nullptr);
  CommitObserverRegistry::instance().EnsureComposeContextHookForEngine(
      engine.get());
  rime::Context* ctx = engine->context();
  ASSERT_NE(ctx, nullptr);
  ctx->set_input("nihaoshijie");
  ctx->set_caret_pos(11u);
  rime::Segment seg1(0, 11);
  auto fifo = rime::New<rime::FifoTranslation>();
  fifo->Append(
      rime::New<rime::SimpleCandidate>("sentence", 0, 11, "你好世界"));
  fifo->Append(
      rime::New<rime::SimpleCandidate>("phrase", 0, 5, "你好"));
  seg1.menu = rime::New<rime::Menu>();
  seg1.menu->AddTranslation(fifo);
  ctx->composition().push_back(seg1);
  PredictionService::ClearThreadComposePrefix();
  PredictionService::ClearThreadComposeStart();

  // Partial selection (index 1: cand->end() == 5 < seg.end == 11):
  ASSERT_TRUE(ctx->Select(1));
  EXPECT_EQ(PredictionService::ThreadComposePrefix(), "你好");
  EXPECT_NE(PredictionService::CurrentThreadComposeSeq(), 0u);

  // Full-length selection (index 0: cand->end() == 11 == input.length()):
  // Re-seed composition after ConcreteEngine::OnSelect's Compose(ctx) reset it.
  ctx->composition().clear();
  rime::Segment seg_full(0, 11);
  auto fifo_full = rime::New<rime::FifoTranslation>();
  fifo_full->Append(
      rime::New<rime::SimpleCandidate>("sentence", 0, 11, "你好世界"));
  seg_full.menu = rime::New<rime::Menu>();
  seg_full.menu->AddTranslation(fifo_full);
  ctx->composition().push_back(seg_full);
  ASSERT_TRUE(ctx->Select(0));
  EXPECT_TRUE(PredictionService::ThreadComposePrefix().empty());
  EXPECT_EQ(PredictionService::CurrentThreadComposeSeq(), 0u);

  // Stale compose_seq (> 250 ms) expires automatically:
  PredictionService::MarkThreadComposeStartAtForTesting(
      std::chrono::steady_clock::now() - std::chrono::milliseconds(300));
  EXPECT_EQ(PredictionService::CurrentThreadComposeSeq(), 0u);

  PredictionService::ClearThreadComposePrefix();
  PredictionService::ClearThreadComposeStart();
}

TEST_F(GrammarCompatTest,
       EarlyModelMappingOnSchemaCreateAndSchemaYamlPrewarmWithoutDirtyArena) {
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(model_path_));
  const std::string mp = model_path_.string();

  // Pure Schema-YAML configuration (without calling rime_lm_configure):
  LmConfigManager::instance().ResetForTesting();
  rime_lm_trim_memory();
  EXPECT_FALSE(PredictionService::instance().HasLoadedModelForTesting());

  rime::Config schema_cfg;
  schema_cfg.SetBool("lm/enabled", true);
  schema_cfg.SetBool("lm/enable_grammar", true);
  schema_cfg.SetString("lm/model", mp);
  schema_cfg.SetString("lm/user_db", db_path_);

  // Like librime-octagram, Grammar::Create maps lm.bin immediately in O(1)
  // without allocating the 1.6 MB dirty Arena before the first actual query.
  rime::the<rime::Grammar> g(
      rime::Grammar::Require("grammar")->Create(&schema_cfg));
  ASSERT_TRUE(g);
  EXPECT_TRUE(PredictionService::instance().HasLoadedModelForTesting());
  EXPECT_FALSE(PredictionService::instance().HasArenaForTesting());

  // After TrimMemory, prewarm_lm() succeeds even under Schema-YAML-only config.
  rime_lm_trim_memory();
  EXPECT_FALSE(PredictionService::instance().HasLoadedModelForTesting());
  EXPECT_TRUE(hamster::prewarm_lm());
  EXPECT_TRUE(PredictionService::instance().HasLoadedModelForTesting());
  EXPECT_FALSE(PredictionService::instance().HasArenaForTesting());
}

}  // namespace
}  // namespace rime::lm
