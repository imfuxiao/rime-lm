// Copyright RIME Developers. Distributed under the BSD License.

#include <gtest/gtest.h>

#include <cfloat>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <rime/candidate.h>
#include <rime/commit_history.h>
#include <rime/composition.h>
#include <rime/config.h>
#include <rime/context.h>
#include <rime/deployer.h>
#include <rime/dict/prism.h>
#include <rime/dict/table.h>
#include <rime/dict/vocabulary.h>
#include <rime/engine.h>
#include <rime/gear/translator_commons.h>
#include <rime/menu.h>
#include <rime/schema.h>
#include <rime/service.h>
#include <rime_api.h>

#include "commit_observer.h"
#include "lm_config.h"
#include "lm_predict_api.h"
#include "lm_test_helpers.h"
#include "lm_text_utils.h"
#include "prediction_service.h"

namespace rime::lm {
namespace {

class PredictionApiTest : public testing::Test {
 protected:
  void SetUp() override {
    LmConfigManager::instance().ResetForTesting();
    PredictionService::instance().TrimMemory();
    CommitObserverRegistry::instance().DetachAll();

    const auto* info = testing::UnitTest::GetInstance()->current_test_info();
    dir_ = std::filesystem::current_path() /
           (std::string("pred_api_") + info->name());
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_, ec);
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
  std::string db_path_;
};

TEST_F(PredictionApiTest, StartupConfigMatrixDeepCopyAndZeroVsDefaultFloat) {
  // Default is OFF.
  EXPECT_FALSE(rime_lm_is_enabled());
  EXPECT_FALSE(hamster::is_lm_enabled());

  // Configure with temporary stack strings, then clobber them immediately to
  // verify deep copy.
  {
    std::string temp_db = db_path_;
    std::string temp_model = (dir_ / "nonexistent_model.bin").string();
    RimeLmRuntimeOptions opts{};
    rime_lm_init_runtime_options(&opts);
    opts.enabled = 1;
    opts.user_weight = 0.0f;          // Explicit zero!
    opts.dict_prefix_weight = -1.0f;  // Negative => default 0.8f
    opts.grammar_scale = 0.0f;        // Explicit zero!
    opts.model_path = temp_model.c_str();
    opts.user_db_path = temp_db.c_str();
    ASSERT_TRUE(hamster::configure_lm(&opts));

    std::fill(temp_db.begin(), temp_db.end(), 'X');
    std::fill(temp_model.begin(), temp_model.end(), 'Y');
  }
  EXPECT_TRUE(hamster::is_lm_enabled());

  const auto eff = LmConfigManager::instance().Resolve(nullptr);
  EXPECT_TRUE(eff.enabled);
  EXPECT_FLOAT_EQ(eff.user_weight, 0.0f);
  EXPECT_FLOAT_EQ(eff.dict_prefix_weight, 0.8f);
  EXPECT_FLOAT_EQ(eff.grammar_scale, 0.0f);
  EXPECT_EQ(eff.user_db_spec, db_path_);

  // Per-schema explicit opt-out respected even when host enabled == 1.
  rime::Config schema_cfg;
  schema_cfg.SetBool("lm/enable_grammar", false);
  const auto eff_optout = LmConfigManager::instance().Resolve(&schema_cfg);
  EXPECT_TRUE(eff_optout.enabled);
  EXPECT_TRUE(eff_optout.enable_predict);
  EXPECT_FALSE(eff_optout.enable_grammar);

  // Host enabled == 0 globally forces OFF overriding YAML lm/enabled: true.
  schema_cfg.SetBool("lm/enabled", true);
  schema_cfg.SetBool("lm/enable_grammar", true);
  RimeLmRuntimeOptions off_opts{};
  rime_lm_init_runtime_options(&off_opts);
  off_opts.enabled = 0;
  ASSERT_TRUE(rime_lm_configure(&off_opts));
  EXPECT_FALSE(rime_lm_is_enabled());
  const auto eff_off = LmConfigManager::instance().Resolve(&schema_cfg);
  EXPECT_FALSE(eff_off.enabled);
  EXPECT_FALSE(eff_off.enable_grammar);
}

TEST_F(PredictionApiTest, SessionZeroPredictLearnAdjustAndTrimRecovery) {
  std::string missing_model = (dir_ / "missing.bin").string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.user_db_path = db_path_.c_str();
  opts.model_path = missing_model.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  // Verify RimeLmApi discovery via find_module("lm")->get_api().
  RimeModule* mod = rime_get_api()->find_module("lm");
  ASSERT_NE(mod, nullptr);
  ASSERT_NE(mod->get_api, nullptr);
  const auto* lm_api = reinterpret_cast<const RimeLmApi*>(mod->get_api());
  ASSERT_NE(lm_api, nullptr);
  EXPECT_TRUE(lm_api->is_lm_enabled());
  ASSERT_NE(lm_api->record_bypass_commit, nullptr);

  // Verify record_bypass_commit is wired through RimeLmApi and updates
  // session commit_history even when auto_learn_commits == 0.
  {
    RimeSessionId sid = rime::Service::instance().CreateSession();
    ASSERT_NE(sid, 0u);
    auto sess = rime::Service::instance().GetSession(sid);
    ASSERT_TRUE(sess);
    ASSERT_TRUE(lm_api->record_bypass_commit(sid, "上海"));
    EXPECT_EQ(sess->context()->commit_history().latest_text(), "上海");
    rime::Service::instance().DestroySession(sid);
  }

  ASSERT_TRUE(lm_api->learn_predicted_word(0, "我去北京", "故宫", false));
  ASSERT_TRUE(lm_api->learn_predicted_word(0, "我去北京", "长城", true));
  ASSERT_TRUE(
      lm_api->adjust_predicted_word(0, "我去北京", "故宫", kRimeLmActionPin));

  RimeLmPredictCandidate cands[8]{};
  size_t n = lm_api->predict_next_words(0, "上次旅游。我去北京", cands, 8);
  ASSERT_EQ(n, 2u);
  EXPECT_EQ(std::string(cands[0].text), "故宫");
  EXPECT_EQ(cands[0].is_pinned, 1u);
  EXPECT_EQ(std::string(cands[1].text), "长城");

  // Trim memory unloads user_lm.bin & model cleanly, then transparently
  // recovers.
  lm_api->trim_lm_memory();
  EXPECT_FALSE(PredictionService::instance().HasOpenUserDbForTesting());
  EXPECT_FALSE(PredictionService::instance().HasLoadedModelForTesting());

  n = lm_api->predict_next_words(0, "我去北京", cands, 8);
  ASSERT_EQ(n, 2u);
  EXPECT_EQ(std::string(cands[0].text), "故宫");
}

TEST_F(PredictionApiTest,
       NoModelS1SixBucketLeadByteRecallFindsZhongGuoAndZhongWen) {
  // Build a real Table whose StringTable has 30 unweighted (-36.04f) entries in
  // lead byte 0xE4 (U+4E00..U+4FFF) plus "中国" (国=U+56FD -> 0xE5) and "中文"
  // (文=U+6587 -> 0xE6). Without 6-bucket lead-byte probing, 24-match DFS
  // starves 0xE5/0xE6 completely!
  const std::string dict_name = "lm_s1_sixbucket_dict";
  const rime::path table_path(dict_name + ".table.bin");
  const rime::path prism_path(dict_name + ".prism.bin");

  Syllabary syllabary{"zhong", "a"};
  Vocabulary vocab;
  const double unweighted = std::log(static_cast<double>(DBL_EPSILON));
  auto add_word = [&](const std::string& text, double w) {
    ASSERT_TRUE(test_util::AddTestVocabEntry(&vocab, text, {0, 1}, w));
  };

  // 30 entries whose 2nd char is in U+4E00..U+4FFF (UTF-8 lead byte 0xE4).
  for (uint32_t cp = 0x4E01u; cp < 0x4E01u + 30u; ++cp) {
    std::string w = "中";
    EncodeUtf8(cp, &w);
    add_word(w, unweighted);
  }
  add_word("中国", unweighted);  // 国 = U+56FD (0xE5)
  add_word("中文", unweighted);  // 文 = U+6587 (0xE6)
  test_util::SortTestVocabulary(&vocab);

  auto table = rime::New<Table>(table_path);
  ASSERT_TRUE(table->Build(syllabary, vocab, 32));
  ASSERT_TRUE(table->Save());
  ASSERT_TRUE(table->Load());

  Script script;
  script.AddSyllable("zhong");
  script.AddSyllable("a");
  auto prism = rime::New<Prism>(prism_path);
  ASSERT_TRUE(prism->Build(syllabary, &script));
  ASSERT_TRUE(prism->Save());

  // Configure session using this schema with no lm.bin (graceful fallback).
  std::string missing_lm = (dir_ / "missing_lm.bin").string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.max_predictions = 24;
  opts.model_path = missing_lm.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  auto* cfg = new rime::Config();
  cfg->SetString("translator/dictionary", dict_name);
  auto* schema = new rime::Schema("lm_s1_schema", cfg);
  RimeSessionId sid = rime::Service::instance().CreateSession();
  ASSERT_NE(sid, 0u);
  auto sess = rime::Service::instance().GetSession(sid);
  ASSERT_TRUE(sess);
  sess->ApplySchema(schema);

  RimeLmPredictCandidate cands[24]{};
  const size_t n = rime_lm_predict_next_words(sid, "中", cands, 24);
  bool found_guo = false;
  bool found_wen = false;
  for (size_t i = 0; i < n; ++i) {
    if (std::string(cands[i].text) == "国")
      found_guo = true;
    if (std::string(cands[i].text) == "文")
      found_wen = true;
  }
  EXPECT_TRUE(found_guo) << "6-bucket S1 recall missed 0xE5 ('国' from '中国')";
  EXPECT_TRUE(found_wen) << "6-bucket S1 recall missed 0xE6 ('文' from '中文')";

  rime::Service::instance().DestroySession(sid);
  table->Close();
  std::error_code ec;
  std::filesystem::remove(table_path, ec);
  std::filesystem::remove(prism_path, ec);
}

TEST_F(PredictionApiTest,
       CommitObserverAtFrontPreventsSelfLoopHandlesShadowAndDedup) {
  std::string missing_model = (dir_ / "missing.bin").string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.auto_learn_commits = 1;
  opts.model_path = missing_model.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  auto procs = rime::New<rime::ConfigList>();
  procs->Append(rime::New<rime::ConfigValue>("lm_learner"));
  cfg->SetItem("engine/processors", procs);
  engine->ApplySchema(new rime::Schema("lm_commit_schema", cfg));

  // Seed commit_history with preceding text "北京".
  engine->context()->commit_history().Push(rime::CommitRecord("abc", "北京"));

  // Build a Sentence ("今天"+"天气") wrapped in a Simplifier ShadowCandidate
  // ("今天天氣").
  auto sent = rime::New<rime::Sentence>(nullptr);
  DictEntry c1;
  c1.text = "今天";
  c1.weight = 1.0;
  DictEntry c2;
  c2.text = "天气";
  c2.weight = 1.0;
  sent->Extend(c1, 6, 1.0);
  sent->Extend(c2, 12, 2.0);
  auto shadow =
      rime::New<rime::ShadowCandidate>(sent, "simplified", "今天天氣");

  rime::Segment seg(0, 12);
  seg.tags.insert("abc");
  seg.menu = rime::New<rime::Menu>();
  seg.menu->AddTranslation(rime::New<rime::UniqueTranslation>(shadow));
  seg.menu->Prepare(1);
  seg.selected_index = 0;
  seg.status = rime::Segment::kSelected;

  engine->context()->composition().Reset("jintiantianqi");
  engine->context()->composition().AddSegment(seg);
  ASSERT_TRUE(engine->context()->Commit());

  // 1. Must learn true preceding "北京" -> "今天" and "今天" -> traditional
  // "天氣"!
  RimeLmPredictCandidate cands[8]{};
  size_t n1 = rime_lm_predict_next_words(0, "北京", cands, 8);
  ASSERT_GE(n1, 1u);
  EXPECT_EQ(std::string(cands[0].text), "今天");

  size_t n2 = rime_lm_predict_next_words(0, "今天", cands, 8);
  ASSERT_GE(n2, 1u);
  EXPECT_EQ(std::string(cands[0].text), "天氣");

  // 2. Anti-self-loop: must NOT learn "天氣" -> "天氣" or "今天天氣" -> "今天"!
  size_t n_self = rime_lm_predict_next_words(0, "天氣", cands, 8);
  for (size_t i = 0; i < n_self; ++i) {
    EXPECT_NE(std::string(cands[i].text), "天氣");
    EXPECT_NE(std::string(cands[i].text), "今天");
  }

  // 3. 150ms dedup guard: immediate duplicate regular learn call is
  // deduplicated,
  //    while selected_from_prediction == true is NEVER suppressed.
  ASSERT_TRUE(rime_lm_learn_predicted_word(0, "上海", "外滩", false));
  RimeLmPredictCandidate before[4]{};
  ASSERT_EQ(rime_lm_predict_next_words(0, "上海", before, 4), 1u);
  const float score_once = before[0].score;

  // Duplicate regular call within 150ms -> deduped (score unchanged).
  ASSERT_TRUE(rime_lm_learn_predicted_word(0, "上海", "外滩", false));
  RimeLmPredictCandidate after_dup[4]{};
  ASSERT_EQ(rime_lm_predict_next_words(0, "上海", after_dup, 4), 1u);
  EXPECT_FLOAT_EQ(after_dup[0].score, score_once);

  // Explicit prediction click within 150ms -> NOT deduped (score increases!).
  ASSERT_TRUE(rime_lm_learn_predicted_word(0, "上海", "外滩", true));
  RimeLmPredictCandidate after_click[4]{};
  ASSERT_EQ(rime_lm_predict_next_words(0, "上海", after_click, 4), 1u);
  EXPECT_GT(after_click[0].score, score_once);
}

TEST_F(PredictionApiTest, AsciiCommaUntouchedAndDemoteOnlyNeverOriginates) {
  // ASCII comma must NEVER be converted to fullwidth Chinese comma '，';
  // Chinese semicolon '；' is NOT a sentence boundary.
  EXPECT_EQ(CleanContextTail("今天花了 1,000 元"), "今天花了元");
  EXPECT_EQ(CleanContextTail("今天，天气"), "今天，天气");
  EXPECT_EQ(CleanContextTail("前句；后句"), "前句后句");
  EXPECT_EQ(CleanContextTail("前句。后句"), "后句");
  EXPECT_TRUE(HasTrailingSentenceBoundary("你好。 "));
  EXPECT_FALSE(HasTrailingSentenceBoundary("你好；"));

  // Demote-only record for an unlearned non-vocab word MUST NOT originate a
  // candidate, while Demote on an in-vocab GRU candidate still lowers its
  // score.
  auto model_path = dir_ / "lm.bin";
  ASSERT_TRUE(
      test_util::WriteSyntheticLmBin(model_path, {}, {{"天气", -0.2f}}));
  const std::string model_str = model_path.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.max_predictions = 12;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  RimeLmPredictCandidate before[12]{};
  const size_t n_before = rime_lm_predict_next_words(0, "今天", before, 12);
  ASSERT_GT(n_before, 0u);
  float weather_before = -999.0f;
  for (size_t i = 0; i < n_before; ++i) {
    if (std::string(before[i].text) == "天气") {
      weather_before = before[i].score;
    }
  }
  ASSERT_GT(weather_before, -100.0f);

  ASSERT_TRUE(rime_lm_adjust_predicted_word(0, "今天", "罕见冷门词",
                                            kRimeLmActionDemote));
  ASSERT_TRUE(
      rime_lm_adjust_predicted_word(0, "今天", "天气", kRimeLmActionDemote));

  RimeLmPredictCandidate after[12]{};
  const size_t n_after = rime_lm_predict_next_words(0, "今天", after, 12);
  bool saw_demote_only = false;
  float weather_after = -999.0f;
  for (size_t i = 0; i < n_after; ++i) {
    if (std::string(after[i].text) == "罕见冷门词")
      saw_demote_only = true;
    if (std::string(after[i].text) == "天气")
      weather_after = after[i].score;
  }
  EXPECT_FALSE(saw_demote_only)
      << "Demote-only unlearned word must never originate a candidate";
  EXPECT_NEAR(weather_after, weather_before - 2.0f, 1e-4f);
}

TEST_F(PredictionApiTest, DisabledExportImportDoesNotCreateUserDb) {
  auto tsv = (dir_ / "disabled_out.tsv").string();
  EXPECT_FALSE(rime_lm_is_enabled());
  EXPECT_FALSE(rime_lm_export_user_tsv(tsv.c_str()));
  EXPECT_FALSE(rime_lm_import_user_tsv(tsv.c_str()));
  EXPECT_FALSE(PredictionService::instance().HasOpenUserDbForTesting());
  EXPECT_FALSE(std::filesystem::exists(dir_ / "user_lm.bin"));
}

TEST_F(PredictionApiTest, DefaultAndUserYamlFallbackAndSchemaAutoLearnOptOut) {
  // ConfigComponentBase binds its ResourceResolver root path to sandbox CWD "."
  // at rime_initialize() time. Write temporary default.yaml / user.yaml in CWD
  // with RAII cleanup so subsequent tests remain Default OFF.
  const auto def_path = std::filesystem::current_path() / "default.yaml";
  const auto usr_path = std::filesystem::current_path() / "user.yaml";
  struct YamlCleanup {
    std::filesystem::path d;
    std::filesystem::path u;
    ~YamlCleanup() {
      std::error_code ec;
      std::filesystem::remove(d, ec);
      std::filesystem::remove(u, ec);
      LmConfigManager::instance().ResetForTesting();
    }
  } cleanup{def_path, usr_path};

  {
    std::ofstream def(def_path, std::ios::trunc);
    def << "lm:\n"
        << "  enabled: true\n"
        << "  max_predictions: 5\n"
        << "  auto_learn_commits: true\n";
    std::ofstream usr(usr_path, std::ios::trunc);
    usr << "lm:\n"
        << "  max_predictions: 11\n";
  }

  LmConfigManager::instance().ResetForTesting();
  EXPECT_TRUE(rime_lm_is_enabled());
  const auto eff_yaml = LmConfigManager::instance().Resolve(nullptr);
  EXPECT_TRUE(eff_yaml.enabled);
  EXPECT_EQ(eff_yaml.max_predictions, 11u);
  EXPECT_TRUE(eff_yaml.auto_learn_commits);

  // Under host config, per-schema auto_learn_commits: false must be honored.
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.auto_learn_commits = 1;
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  rime::Config schema_cfg;
  schema_cfg.SetBool("lm/auto_learn_commits", false);
  const auto eff_optout = LmConfigManager::instance().Resolve(&schema_cfg);
  EXPECT_TRUE(eff_optout.enabled);
  EXPECT_FALSE(eff_optout.auto_learn_commits);
}

TEST_F(PredictionApiTest,
       CommitObserverIsolationReverseLookupAsciiModeLongPasteAndPunctReset) {
  std::string missing_model = (dir_ / "missing.bin").string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.auto_learn_commits = 1;
  opts.model_path = missing_model.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  rime::the<rime::Engine> engine(rime::Engine::Create());
  auto* cfg = new rime::Config();
  auto procs = rime::New<rime::ConfigList>();
  procs->Append(rime::New<rime::ConfigValue>("lm_learner"));
  cfg->SetItem("engine/processors", procs);
  engine->ApplySchema(new rime::Schema("lm_iso_schema", cfg));

  auto make_seg = [](int s, int e, const std::string& tag,
                     const std::string& text) {
    rime::Segment seg(s, e);
    seg.tags.insert(tag);
    seg.menu = rime::New<rime::Menu>();
    seg.menu->AddTranslation(rime::New<rime::UniqueTranslation>(
        rime::New<rime::SimpleCandidate>(tag, s, e, text)));
    seg.menu->Prepare(1);
    seg.selected_index = 0;
    seg.status = rime::Segment::kSelected;
    return seg;
  };

  // (a) reverse_lookup segment must be ignored.
  engine->context()->commit_history().Push(rime::CommitRecord("abc", "甲乙"));
  engine->context()->composition().Reset("rev");
  engine->context()->composition().push_back(
      make_seg(0, 3, "reverse_lookup", "丙丁"));
  ASSERT_TRUE(engine->context()->Commit());
  RimeLmPredictCandidate cands[8]{};
  EXPECT_EQ(rime_lm_predict_next_words(0, "甲乙", cands, 8), 0u);

  // (b) ascii_mode: true must be ignored.
  engine->context()->set_option("ascii_mode", true);
  engine->context()->commit_history().Push(rime::CommitRecord("abc", "戊己"));
  engine->context()->composition().Reset("abc");
  engine->context()->composition().push_back(make_seg(0, 3, "abc", "庚辛"));
  ASSERT_TRUE(engine->context()->Commit());
  EXPECT_EQ(rime_lm_predict_next_words(0, "戊己", cands, 8), 0u);
  engine->context()->set_option("ascii_mode", false);

  // (c) >32-char paste must be ignored completely.
  engine->context()->commit_history().Push(rime::CommitRecord("abc", "壬癸"));
  std::string long_paste;
  for (int i = 0; i < 18; ++i)
    long_paste += "天地";  // 36 chars > 32
  engine->context()->composition().Reset("longpaste");
  engine->context()->composition().push_back(make_seg(0, 9, "abc", long_paste));
  ASSERT_TRUE(engine->context()->Commit());
  EXPECT_EQ(rime_lm_predict_next_words(0, "壬癸", cands, 8), 0u);

  // (d) Sentence-boundary punct '。' flushes clause 1 and resets context so
  //     clause 2 does NOT link "天气" -> "明天".
  engine->context()->commit_history().clear();
  engine->context()->composition().Reset("aabb.ccdd");
  engine->context()->composition().push_back(make_seg(0, 2, "abc", "今天"));
  engine->context()->composition().push_back(make_seg(2, 4, "abc", "天气"));
  engine->context()->composition().push_back(make_seg(4, 5, "punct", "。"));
  engine->context()->composition().push_back(make_seg(5, 7, "abc", "明天"));
  engine->context()->composition().push_back(make_seg(7, 9, "abc", "下雨"));
  ASSERT_TRUE(engine->context()->Commit());

  ASSERT_GE(rime_lm_predict_next_words(0, "今天", cands, 8), 1u);
  EXPECT_EQ(std::string(cands[0].text), "天气");
  ASSERT_GE(rime_lm_predict_next_words(0, "明天", cands, 8), 1u);
  EXPECT_EQ(std::string(cands[0].text), "下雨");
  EXPECT_EQ(rime_lm_predict_next_words(0, "天气", cands, 8), 0u);
}

TEST_F(PredictionApiTest,
       DictPrefixRecallScoredByGruCannotHijackNeuralTopKAndPenalizesEcho) {
  const std::string dict_name = "lm_dict_fusion_guard";
  const rime::path table_path(dict_name + ".table.bin");
  const rime::path prism_path(dict_name + ".prism.bin");

  Syllabary syllabary{"bei", "jing", "a", "b"};
  Vocabulary vocab;
  const double unweighted = std::log(static_cast<double>(DBL_EPSILON));
  ASSERT_TRUE(
      test_util::AddTestVocabEntry(&vocab, "北京一七一中", {0, 1, 2, 3}, unweighted));
  ASSERT_TRUE(
      test_util::AddTestVocabEntry(&vocab, "北京一五九中", {0, 1, 2, 3}, unweighted));
  ASSERT_TRUE(
      test_util::AddTestVocabEntry(&vocab, "北京一六一中", {0, 1, 2, 3}, unweighted));
  ASSERT_TRUE(
      test_util::AddTestVocabEntry(&vocab, "北京大学", {0, 1, 2, 3}, unweighted));
  test_util::SortTestVocabulary(&vocab);

  auto table = rime::New<Table>(table_path);
  ASSERT_TRUE(table->Build(syllabary, vocab, 4));
  ASSERT_TRUE(table->Save());
  ASSERT_TRUE(table->Load());

  Script script;
  for (const auto& syl : syllabary)
    script.AddSyllable(syl);
  auto prism = rime::New<Prism>(prism_path);
  ASSERT_TRUE(prism->Build(syllabary, &script));
  ASSERT_TRUE(prism->Save());

  auto model_path = dir_ / "fusion_lm.bin";
  // Synthetic weights have random dot-product spread ~[-5, +5], so place
  // controlled test biases clearly above/below the random dot noise floor.
  ASSERT_TRUE(test_util::WriteSyntheticLmBin(
      model_path, {"一", "七", "五", "九", "六"},
      {
          {"大学", 16.0f},
          {"开心", 12.0f},
          {"北京", 10.0f},  // exact 2-char echo of context "北京" (-2.5 penalty)
          {"一", -12.0f},
      }));
  const std::string model_str = model_path.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.max_predictions = 12;
  opts.dict_prefix_weight = 0.8f;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  auto* cfg = new rime::Config();
  cfg->SetString("translator/dictionary", dict_name);
  auto* schema = new rime::Schema("lm_fusion_schema", cfg);
  RimeSessionId sid = rime::Service::instance().CreateSession();
  ASSERT_NE(sid, 0u);
  auto sess = rime::Service::instance().GetSession(sid);
  ASSERT_TRUE(sess);
  sess->ApplySchema(schema);

  RimeLmPredictCandidate cands[12]{};
  const size_t n = rime_lm_predict_next_words(sid, "北京", cands, 12);
  ASSERT_GE(n, 3u);
  // Co-confirmed "大学" wins #1; strong neural "开心" beats rare 0xE4 dict
  // junk ("一七一中" etc.), and exact 2-char echo "北京" is penalized below both.
  EXPECT_EQ(std::string(cands[0].text), "大学");
  int idx_kaixin = -1;
  int idx_beijing = -1;
  int idx_junk = -1;
  for (size_t i = 0; i < n; ++i) {
    const std::string t(cands[i].text);
    if (t == "开心")
      idx_kaixin = static_cast<int>(i);
    if (t == "北京")
      idx_beijing = static_cast<int>(i);
    if (t == "一七一中" || t == "一五九中" || t == "一六一中") {
      if (idx_junk < 0)
        idx_junk = static_cast<int>(i);
    }
  }
  ASSERT_GE(idx_kaixin, 0);
  if (idx_junk >= 0) {
    EXPECT_LT(idx_kaixin, idx_junk)
        << "Rare 0xE4 dict suffix must not outrank strong neural candidate";
  }
  if (idx_beijing >= 0) {
    EXPECT_LT(idx_kaixin, idx_beijing)
        << "Multi-char context echo should be penalized below neural Top-K";
  }

  rime::Service::instance().DestroySession(sid);
  table->Close();
  std::error_code ec;
  std::filesystem::remove(table_path, ec);
  std::filesystem::remove(prism_path, ec);
}

TEST_F(PredictionApiTest,
       PmiLiftsContentWordsCapsSingleCharStopwordsAndRollsOutTwoStepPhrase) {
  auto model_path = dir_ / "pmi_rollout_lm.bin";
  // Four generic single-char stopwords (unigram > -5.2) vs informative content
  // words (unigram ~ -9.0) and a tight 2-step sequence ("去" -> "吃饭").
  // Keep biases self-normalized (<= 0.0) so RolloutTwoStepPhrases triggers.
  ASSERT_TRUE(test_util::WriteSyntheticLmBinFull(
      model_path,
      {"的", "了", "也", "就", "充电", "屏幕", "吃饭", "手机"},
      {
          {"的", -1.4f},
          {"了", -1.5f},
          {"也", -1.6f},
          {"就", -1.7f},
          {"去", -1.1f},
          {"吃饭", -0.9f},
          {"充电", -2.2f},
          {"屏幕", -2.3f},
      },
      {
          {"的", -3.0f},
          {"了", -3.4f},
          {"也", -4.2f},
          {"就", -4.3f},
          {"去", -5.5f},
          {"吃饭", -8.5f},
          {"充电", -9.2f},
          {"屏幕", -9.0f},
      },
      {},
      0.00005f));

  const std::string model_str = model_path.string();
  RimeLmRuntimeOptions opts{};
  rime_lm_init_runtime_options(&opts);
  opts.enabled = 1;
  opts.max_predictions = 6;
  opts.model_path = model_str.c_str();
  opts.user_db_path = db_path_.c_str();
  ASSERT_TRUE(rime_lm_configure(&opts));

  RimeLmPredictCandidate cands[6]{};
  const size_t n = rime_lm_predict_next_words(0, "手机", cands, 6);
  ASSERT_EQ(n, 6u);

  int stop_count = 0;
  bool found_charge = false;
  bool found_screen = false;
  bool found_rollout = false;
  for (size_t i = 0; i < n; ++i) {
    const std::string t(cands[i].text);
    if (t == "的" || t == "了" || t == "也" || t == "就")
      ++stop_count;
    if (t == "充电")
      found_charge = true;
    if (t == "屏幕")
      found_screen = true;
    if (t == "去吃饭")
      found_rollout = true;
  }
  EXPECT_LE(stop_count, 2)
      << "Generic 1-char stopwords must be capped at <= 2 in Top-6 bar";
  EXPECT_TRUE(found_charge) << "PMI should lift informative '充电' into Top-6";
  EXPECT_TRUE(found_screen) << "PMI should lift informative '屏幕' into Top-6";
  EXPECT_TRUE(found_rollout)
      << "2-step rollout should synthesize tight phrase '去吃饭'";
}

}  // namespace
}  // namespace rime::lm
