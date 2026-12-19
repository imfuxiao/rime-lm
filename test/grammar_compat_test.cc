// Copyright RIME Developers. Distributed under the BSD License.

#include <gtest/gtest.h>

#include <cfloat>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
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
      ShortDictEntry e;
      e.text = text;
      e.weight = w;
      e.code.push_back(sid);
      vocab.LocateEntries(e.code)->push_back(std::move(e));
    };
    add(0, "是", std::log(50000.0));
    add(0, "时", std::log(8000.0));
    add(0, "事", std::log(2000.0));
    add(0, "式", std::log(150.0));
    add(1, "机", std::log(9000.0));
    add(1, "记", std::log(400.0));
    vocab.SortHomophones();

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
      ShortDictEntry e;
      e.text = text;
      e.weight = w;
      e.code.push_back(sid);
      vocab.LocateEntries(e.code)->push_back(std::move(e));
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
    vocab.SortHomophones();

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

  // Hard new-context turn budget fuse: 60 distinct cold contexts -> capped
  // at 48.
  auto* ng = dynamic_cast<NeuralGrammar*>(g.get());
  ASSERT_NE(ng, nullptr);
  g->Query("", "我", false);  // reset turn counter
  for (int i = 0; i < 60; ++i) {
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
  // deterministically without wall-clock sleep.
  const std::string prec = "我昨天去了";
  EXPECT_LE(g->Query(prec, "机场", false), -0.05);
  for (int i = 0; i < 55; ++i) {
    std::string ctx;
    EncodeUtf8(0x5200u + static_cast<uint32_t>(i), &ctx);
    EncodeUtf8(0x5300u + static_cast<uint32_t>(i), &ctx);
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
    ShortDictEntry e;
    e.text = text;
    e.weight = sentinel;
    e.code.push_back(sid);
    vocab.LocateEntries(e.code)->push_back(std::move(e));
  };
  add_entry(0, "去");
  add_entry(1, "天汽");  // 1st static entry for 4-code "aaaa"
  add_entry(1, "天气");  // 2nd static entry (much higher LM prob)
  add_entry(2, "机长");  // 1st static entry for "bb"
  add_entry(2, "机场");  // 2nd static entry (much higher LM prob)
  vocab.SortHomophones();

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

#if defined(__APPLE__)
TEST_F(GrammarCompatTest, RuntimeDirtyPhysFootprintUnder512KBHardBudget) {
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

  // Hard budget: added dirty phys_footprint MUST stay < 512 KB (524,288 bytes).
  EXPECT_LT(delta_bytes, 512 * 1024);
}
#endif

}  // namespace
}  // namespace rime::lm
