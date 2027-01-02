// Copyright RIME Developers. Distributed under the BSD License.

#include <gtest/gtest.h>

#include <climits>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

#include "lm_format.h"
#include "lm_text_utils.h"
#include "user_ngram_store.h"

namespace rime::lm {
namespace {

class UserNgramStoreTest : public testing::Test {
 protected:
  void SetUp() override {
    const auto* info = testing::UnitTest::GetInstance()->current_test_info();
    dir_ = std::filesystem::current_path() /
           (std::string("user_store_") + info->name());
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_, ec);
    db_path_ = rime::path((dir_ / "user_lm.bin").string());
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  std::filesystem::path dir_;
  rime::path db_path_;
};

TEST_F(UserNgramStoreTest, PageAlignmentZeroCrossPageSlotsAndExactSize) {
  UserNgramStore store;
  ASSERT_TRUE(store.Open(db_path_));
  ASSERT_EQ(std::filesystem::file_size(dir_ / "user_lm.bin"), kUserLmFileSize);
  EXPECT_EQ(kUserLmFileSize, 262400u);

  for (size_t b = 0; b < kUserLmBuckets; ++b) {
    for (size_t w = 0; w < kUserLmWays; ++w) {
      const size_t offset = sizeof(UserLmHeader) + b * sizeof(UserNgramBucket) +
                            w * sizeof(UserNgramSlot);
      EXPECT_LE((offset % 4096u) + sizeof(UserNgramSlot), 4096u);
      EXPECT_LE((offset % 16384u) + sizeof(UserNgramSlot), 16384u);
    }
  }
}

TEST_F(UserNgramStoreTest,
       MultiOrderLearningFormulaDDecayAndLongTermRetention) {
  UserNgramStore store;
  ASSERT_TRUE(store.Open(db_path_));

  // Learn "去北京 -> 大学" repeatedly to build commits and dee.
  for (int i = 0; i < 10; ++i) {
    ASSERT_TRUE(store.LearnTransition("我去北京", "大学", false));
  }
  auto r_now = store.LookupBackoff("我去北京");
  ASSERT_EQ(r_now.candidates.size(), 1u);
  EXPECT_EQ(r_now.candidates[0].text, "大学");
  EXPECT_EQ(r_now.candidates[0].best_order, 3u);
  const float score_fresh = r_now.candidates[0].habit_score;

  // Backoff to 2-char and 1-char suffixes must also hit with lower Stupid
  // Backoff weight.
  auto r_s2 = store.LookupBackoff("到北京");
  ASSERT_FALSE(r_s2.candidates.empty());
  EXPECT_EQ(r_s2.candidates[0].text, "大学");
  EXPECT_LT(r_s2.candidates[0].habit_score, score_fresh);

  // Advance logical clock by 5,000 ticks (>25 * tau=200) via unrelated writes.
  for (int i = 0; i < 5000; ++i) {
    ASSERT_TRUE(store.LearnTransition("今天", "工作", false));
  }

  auto r_later = store.LookupBackoff("我去北京");
  ASSERT_EQ(r_later.candidates.size(), 1u);
  // Short-term dee decayed cleanly, so later score < fresh score...
  EXPECT_LT(r_later.candidates[0].habit_score, score_fresh);
  // ...but 0.35 * log1p(commits) preserves meaningful long-term habit prior!
  EXPECT_GT(r_later.candidates[0].habit_score, 0.5f);
}

TEST_F(UserNgramStoreTest, ActionsPinBlockBoostDemoteProtectedCapAndReset) {
  UserNgramStore store;
  ASSERT_TRUE(store.Open(db_path_));

  ASSERT_TRUE(store.LearnTransition("今天", "天气", false));
  ASSERT_TRUE(store.LearnTransition("今天", "开心", false));
  ASSERT_TRUE(store.LearnTransition("今天", "加班", false));
  ASSERT_TRUE(store.LearnTransition("今天", "放假", false));
  ASSERT_TRUE(store.LearnTransition("今天", "吃面", false));

  // Pin "吃面" and Block "加班".
  ASSERT_TRUE(store.ApplyAction("今天", "吃面", kRimeLmActionPin));
  ASSERT_TRUE(store.ApplyAction("今天", "加班", kRimeLmActionBlock));
  ASSERT_TRUE(store.ApplyAction("今天", "天气", kRimeLmActionBoost));
  ASSERT_TRUE(store.ApplyAction("今天", "开心", kRimeLmActionDemote));

  auto res = store.LookupBackoff("今天");
  bool saw_pin = false;
  bool saw_block = false;
  float boost_bias = 0.0f;
  float demote_bias = 0.0f;
  for (const auto& c : res.candidates) {
    if (c.text == "吃面")
      saw_pin = c.is_pinned;
    if (c.text == "加班")
      saw_block = c.is_blocked;
    if (c.text == "天气")
      boost_bias = c.manual_bias;
    if (c.text == "开心")
      demote_bias = c.manual_bias;
  }
  EXPECT_TRUE(saw_pin);
  EXPECT_TRUE(saw_block);
  EXPECT_FLOAT_EQ(boost_bias, 2.0f);
  EXPECT_FLOAT_EQ(demote_bias, -2.0f);
  EXPECT_FLOAT_EQ(store.ComputeUserBigramGain("今天", "加班"), -10.0f);

  // Saturating arithmetic on manual_delta_q (30 boosts -> clamped at +127 *
  // 0.25).
  for (int i = 0; i < 30; ++i) {
    ASSERT_TRUE(store.ApplyAction("今天", "天气", kRimeLmActionBoost));
  }
  res = store.LookupBackoff("今天");
  for (const auto& c : res.candidates) {
    if (c.text == "天气") {
      EXPECT_FLOAT_EQ(c.manual_bias, 127.0f * 0.25f);
    }
  }

  // Protected cap per slot (kMaxProtectedPerSlot == 3): pinning 4 items keeps
  // <= 3 protected.
  ASSERT_TRUE(store.ApplyAction("今天", "放假", kRimeLmActionPin));
  ASSERT_TRUE(store.ApplyAction("今天", "天气", kRimeLmActionPin));
  res = store.LookupBackoff("今天");
  int prot_count = 0;
  for (const auto& c : res.candidates) {
    if (c.is_pinned || c.is_blocked)
      ++prot_count;
  }
  EXPECT_LE(prot_count, static_cast<int>(kMaxProtectedPerSlot));

  // Reset removes local block and manual bias.
  ASSERT_TRUE(store.ApplyAction("今天", "加班", kRimeLmActionReset));
  EXPECT_GT(store.ComputeUserBigramGain("今天", "加班"), -1.0f);
}

TEST_F(UserNgramStoreTest, ShardedGlobalBlockHandlesOver40WordsWithBloom) {
  UserNgramStore store;
  ASSERT_TRUE(store.Open(db_path_));

  std::vector<std::string> blocked_words = {
      "甲乙", "丙丁", "戊己", "庚辛", "壬癸", "子丑", "寅卯", "辰巳", "午未",
      "申酉", "戌亥", "东南", "西北", "春夏", "秋冬", "风雨", "雷电", "山川",
      "河流", "湖海", "日月", "星辰", "天地", "玄黄", "宇宙", "洪荒", "云雾",
      "霜雪", "花草", "树木", "飞鸟", "走兽", "鱼虫", "金木", "水火", "土石",
      "琴棋", "书画", "诗词", "歌赋", "梅兰", "竹菊", "松柏", "桃李", "杨柳",
  };
  ASSERT_GT(blocked_words.size(), 40u);

  for (const auto& w : blocked_words) {
    ASSERT_TRUE(store.ApplyAction("", w, kRimeLmActionBlockGlobal));
  }
  for (const auto& w : blocked_words) {
    EXPECT_TRUE(store.IsGloballyBlocked(w)) << "Missing global block: " << w;
    EXPECT_FLOAT_EQ(store.ComputeUserBigramGain("任意", w), -10.0f);
  }
  EXPECT_FALSE(store.IsGloballyBlocked("正常词"));

  // Re-open from disk and verify Bloom is rebuilt accurately.
  store.Close();
  ASSERT_TRUE(store.Open(db_path_));
  for (const auto& w : blocked_words) {
    EXPECT_TRUE(store.IsGloballyBlocked(w)) << "Missing after reopen: " << w;
  }

  // Reset clears a single globally blocked word without losing others.
  ASSERT_TRUE(store.ApplyAction("", blocked_words[0], kRimeLmActionReset));
  EXPECT_FALSE(store.IsGloballyBlocked(blocked_words[0]));
  EXPECT_TRUE(store.IsGloballyBlocked(blocked_words[1]));
}

TEST_F(UserNgramStoreTest, SeqlockTornSlotReadNonDestructiveAndWriteSelfHeals) {
  UserNgramStore store;
  ASSERT_TRUE(store.Open(db_path_));
  ASSERT_TRUE(store.LearnTransition("北", "故宫", false));

  // Locate slot for (order=1, "北") and simulate Jetsam crash leaving odd
  // write_seq.
  const uint64_t hash = HashOrderAndContext(1, "北");
  const size_t bucket_idx = static_cast<size_t>(hash & (kUserLmBuckets - 1u));
  auto* buckets = reinterpret_cast<UserNgramBucket*>(
      store.raw_mapping_for_testing() + sizeof(UserLmHeader));
  UserNgramSlot* target_slot = nullptr;
  for (size_t w = 0; w < kUserLmWays; ++w) {
    if (buckets[bucket_idx].ways[w].ctx_hash == hash) {
      target_slot = &buckets[bucket_idx].ways[w];
      break;
    }
  }
  ASSERT_NE(target_slot, nullptr);
  target_slot->write_seq = 7u;  // Odd => torn write in progress

  // Read path must skip the torn slot and MUST NOT zero it.
  auto res = store.LookupBackoff("北");
  EXPECT_TRUE(res.candidates.empty());
  EXPECT_EQ(target_slot->write_seq, 7u);
  EXPECT_EQ(target_slot->ctx_hash, hash);

  // Subsequent write to the same bucket repairs the torn slot cleanly.
  ASSERT_TRUE(store.LearnTransition("北", "长城", false));
  EXPECT_EQ(target_slot->write_seq & 1u, 0u);
  res = store.LookupBackoff("北");
  ASSERT_EQ(res.candidates.size(), 1u);
  EXPECT_EQ(res.candidates[0].text, "长城");
}

#if !defined(_WIN32)
TEST_F(UserNgramStoreTest, FlockAlwaysReleasedImmediatelyAnti0xdead10cc) {
  UserNgramStore store;
  ASSERT_TRUE(store.Open(db_path_));
  ASSERT_TRUE(store.LearnTransition("明天", "开会", false));
  store.Flush();

  // Another independent file descriptor must be able to acquire LOCK_EX |
  // LOCK_NB immediately.
  int fd2 = ::open(db_path_.c_str(), O_RDWR);
  ASSERT_GE(fd2, 0);
  int rc = ::flock(fd2, LOCK_EX | LOCK_NB);
  EXPECT_EQ(rc, 0) << "user_lm.bin remained flock-locked after write/flush!";
  if (rc == 0) {
    ::flock(fd2, LOCK_UN);
  }
  ::close(fd2);
}
#endif

TEST_F(UserNgramStoreTest, TsvRoundTripAndCrossDeviceClockNormalization) {
  const rime::path tsv_path((dir_ / "backup.tsv").string());
  {
    UserNgramStore src;
    ASSERT_TRUE(src.Open(db_path_));
    // Push source clock far ahead (e.g. tick ~1500) to simulate an old device.
    for (int i = 0; i < 1500; ++i) {
      ASSERT_TRUE(src.LearnTransition("日常", "对话", false));
    }
    ASSERT_TRUE(src.LearnTransition("上海", "外滩", true));
    ASSERT_TRUE(src.ApplyAction("上海", "外滩", kRimeLmActionPin));
    ASSERT_TRUE(src.ApplyAction("", "垃圾词", kRimeLmActionBlockGlobal));
    ASSERT_TRUE(src.ExportTsv(tsv_path));
  }

  // Import into a brand-new device whose global_tick == 1 (much smaller than
  // src tick 1500!).
  const rime::path dst_db((dir_ / "new_device_user_lm.bin").string());
  UserNgramStore dst;
  ASSERT_TRUE(dst.Open(dst_db));
  ASSERT_LT(dst.global_tick(), 10u);
  ASSERT_TRUE(dst.ImportTsv(tsv_path));

  auto res = dst.LookupBackoff("上海");
  ASSERT_FALSE(res.candidates.empty());
  EXPECT_EQ(res.candidates[0].text, "外滩");
  EXPECT_TRUE(res.candidates[0].is_pinned);
  // Ensure normalized tick did NOT cause formula_d exponential explosion.
  EXPECT_TRUE(std::isfinite(res.candidates[0].habit_score));
  EXPECT_LT(res.candidates[0].habit_score, 20.0f);
  EXPECT_TRUE(dst.IsGloballyBlocked("垃圾词"));
}

TEST_F(UserNgramStoreTest, CommitCounterSaturatesAtInt16Max) {
  UserNgramStore store;
  ASSERT_TRUE(store.Open(db_path_));
  ASSERT_TRUE(store.LearnTransition("北京", "故宫", false));

  const uint64_t hash = HashOrderAndContext(2, "北京");
  const size_t bucket_idx = static_cast<size_t>(hash & (kUserLmBuckets - 1u));
  auto* buckets = reinterpret_cast<UserNgramBucket*>(
      store.raw_mapping_for_testing() + sizeof(UserLmHeader));
  UserNgramSlot* slot = nullptr;
  for (size_t w = 0; w < kUserLmWays; ++w) {
    if (buckets[bucket_idx].ways[w].ctx_hash == hash) {
      slot = &buckets[bucket_idx].ways[w];
      break;
    }
  }
  ASSERT_NE(slot, nullptr);
  ASSERT_EQ(slot->count, 1u);
  slot->targets[0].commits = INT16_MAX - 1;

  ASSERT_TRUE(store.LearnTransition("北京", "故宫", false));
  EXPECT_EQ(slot->targets[0].commits, INT16_MAX);
  ASSERT_TRUE(store.LearnTransition("北京", "故宫", false));
  EXPECT_EQ(slot->targets[0].commits, INT16_MAX);
}

TEST_F(UserNgramStoreTest, CorruptSlotCountCtxLenAndNaNSelfHeal) {
  UserNgramStore store;
  ASSERT_TRUE(store.Open(db_path_));
  ASSERT_TRUE(store.LearnTransition("北", "故宫", false));

  const uint64_t hash = HashOrderAndContext(1, "北");
  const size_t bucket_idx = static_cast<size_t>(hash & (kUserLmBuckets - 1u));
  auto* buckets = reinterpret_cast<UserNgramBucket*>(
      store.raw_mapping_for_testing() + sizeof(UserLmHeader));
  UserNgramSlot* slot = nullptr;
  for (size_t w = 0; w < kUserLmWays; ++w) {
    if (buckets[bucket_idx].ways[w].ctx_hash == hash) {
      slot = &buckets[bucket_idx].ways[w];
      break;
    }
  }
  ASSERT_NE(slot, nullptr);

  // 1. Corrupt count > kUserLmMaxTargets.
  slot->count = 99u;
  EXPECT_TRUE(store.LookupBackoff("北").candidates.empty());
  ASSERT_TRUE(store.LearnTransition("北", "长城", false));
  EXPECT_EQ(slot->count, 1u);

  // 2. Corrupt ctx_len >= sizeof(ctx_text).
  slot->ctx_len = 50u;
  EXPECT_TRUE(store.LookupBackoff("北").candidates.empty());
  ASSERT_TRUE(store.LearnTransition("北", "颐和", false));
  EXPECT_EQ(slot->count, 1u);

  // 3. Corrupt NaN dee value.
  slot->targets[0].dee = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(store.LookupBackoff("北").candidates.empty());
  ASSERT_TRUE(store.LearnTransition("北", "天坛", false));
  auto res = store.LookupBackoff("北");
  ASSERT_EQ(res.candidates.size(), 1u);
  EXPECT_EQ(res.candidates[0].text, "天坛");
}

TEST_F(UserNgramStoreTest,
       EnforceProtectedCapEvictsBlockedTombstoneWithoutResurrection) {
  UserNgramStore store;
  ASSERT_TRUE(store.Open(db_path_));

  // Block 3 distinct words on context "北" (fills kMaxProtectedPerSlot == 3).
  ASSERT_TRUE(store.LearnTransition("北", "甲词", false));
  ASSERT_TRUE(store.LearnTransition("北", "乙词", false));
  ASSERT_TRUE(store.LearnTransition("北", "丙词", false));
  ASSERT_TRUE(store.LearnTransition("北", "丁词", false));

  ASSERT_TRUE(store.ApplyAction("北", "甲词", kRimeLmActionBlock));
  ASSERT_TRUE(store.ApplyAction("北", "乙词", kRimeLmActionBlock));
  ASSERT_TRUE(store.ApplyAction("北", "丙词", kRimeLmActionBlock));

  // Pinning a 4th item ("丁词") must keep "丁词" pinned AND keep all 3 blocked
  // tombstones ("甲词", "乙词", "丙词") blocked — NEVER resurrecting "甲词" as
  // an unblocked candidate or losing its -10.0f block penalty!
  ASSERT_TRUE(store.ApplyAction("北", "丁词", kRimeLmActionPin));

  auto res = store.LookupBackoff("北");
  bool saw_ding_pinned = false;
  for (const auto& c : res.candidates) {
    if (c.text == "甲词") {
      EXPECT_TRUE(c.is_blocked)
          << "Blocked tombstone resurrected as unblocked candidate!";
    }
    if (c.text == "丁词")
      saw_ding_pinned = c.is_pinned;
  }
  EXPECT_TRUE(saw_ding_pinned);
  EXPECT_FLOAT_EQ(store.ComputeUserBigramGain("北", "甲词"), -10.0f);
}

TEST_F(UserNgramStoreTest,
       ApplyActionPropagatesToExistingLowerOrdersWithoutPollutingNewOnes) {
  UserNgramStore store;
  ASSERT_TRUE(store.Open(db_path_));

  // Learning populates order 3 ("去北京"), order 2 ("北京"), order 1 ("京").
  ASSERT_TRUE(store.LearnTransition("我去北京", "大学", false));

  // Demoting on "我去北京" propagates to existing order-2/1 entries for "大学".
  ASSERT_TRUE(store.ApplyAction("我去北京", "大学", kRimeLmActionDemote));
  auto r_s2 = store.LookupBackoff("到北京");
  ASSERT_EQ(r_s2.candidates.size(), 1u);
  EXPECT_EQ(r_s2.candidates[0].text, "大学");
  EXPECT_FLOAT_EQ(r_s2.candidates[0].manual_bias, -2.0f);

  // Boosting a brand-new word "新词" on order 3 does NOT create entries in
  // lower order 2 ("北京").
  ASSERT_TRUE(store.ApplyAction("我去北京", "新词", kRimeLmActionBoost));
  auto r_s3 = store.LookupBackoff("我去北京");
  bool found_new_in_s3 = false;
  for (const auto& c : r_s3.candidates) {
    if (c.text == "新词")
      found_new_in_s3 = true;
  }
  EXPECT_TRUE(found_new_in_s3);

  auto r_s2_after = store.LookupBackoff("到北京");
  for (const auto& c : r_s2_after.candidates) {
    EXPECT_NE(c.text, "新词");
  }
}

TEST_F(UserNgramStoreTest, ImportTsvPreDecaysStaleAgeAndRejectsNonCjkRows) {
  const rime::path tsv_path((dir_ / "stale_and_invalid.tsv").string());
  {
    std::ofstream out(tsv_path, std::ios::out | std::ios::trunc);
    out << "# rime_user_lm_tsv_v1\tglobal_tick=2000\n";
    // Valid stale entry: age = 2000 - 600 = 1400 > dst_global_tick (1).
    out << "2\t上海\t外滩\t5\t10.0\t600\t0\t0\n";
    // Invalid rows that must be rejected:
    out << "2\t上海\thello\t5\t10.0\t1999\t0\t0\n";
    out << "2\tabc\t外滩\t5\t10.0\t1999\t0\t0\n";
    out << "0\t上海\t外滩\t0\t0.0\t1999\t2\t0\n";
  }

  UserNgramStore dst;
  ASSERT_TRUE(dst.Open(db_path_));
  ASSERT_EQ(dst.global_tick(), 1u);
  ASSERT_TRUE(dst.ImportTsv(tsv_path));

  EXPECT_FALSE(dst.IsGloballyBlocked("外滩"));
  EXPECT_TRUE(dst.LookupBackoff("abc").candidates.empty());

  auto res = dst.LookupBackoff("上海");
  ASSERT_EQ(res.candidates.size(), 1u);
  EXPECT_EQ(res.candidates[0].text, "外滩");

  // Expected exact decay: dee_eff = 10.0 * exp(-1400 / 200) = 10.0 * exp(-7).
  const double expected_dee = 10.0 * std::exp(-1400.0 / 200.0);
  const float expected_habit =
      0.4f *
      static_cast<float>(std::log1p(expected_dee) + 0.35 * std::log1p(5.0));
  EXPECT_NEAR(res.candidates[0].habit_score, expected_habit, 1e-3f);
}

#if !defined(_WIN32)
TEST_F(UserNgramStoreTest, OpenReopensWhenUnderlyingFileUnlinkedAndReplaced) {
  UserNgramStore store;
  ASSERT_TRUE(store.Open(db_path_));
  ASSERT_TRUE(store.LearnTransition("北京", "故宫", false));
  ASSERT_EQ(store.LookupBackoff("北京").candidates.size(), 1u);

  // Simulate another process (e.g. main app clearing user LM data) unlinking
  // user_lm.bin while this process keeps the old mmap open.
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::remove(db_path_, ec));
  ASSERT_FALSE(ec);

  // Calling Open(same path) must detect the missing/changed inode, close the
  // stale mapping, and cleanly initialize a fresh empty DB on disk.
  ASSERT_TRUE(store.Open(db_path_));
  EXPECT_TRUE(store.LookupBackoff("北京").candidates.empty());
  EXPECT_EQ(store.global_tick(), 1u);

  // New writes land in the freshly created on-disk file, visible to another
  // reader process.
  ASSERT_TRUE(store.LearnTransition("上海", "外滩", false));
  UserNgramStore reader;
  ASSERT_TRUE(reader.Open(db_path_));
  auto res = reader.LookupBackoff("上海");
  ASSERT_EQ(res.candidates.size(), 1u);
  EXPECT_EQ(res.candidates[0].text, "外滩");
}

TEST_F(UserNgramStoreTest,
       SelfAliasedOpenCrossProcessGlobalBlockAndNeverResurrectBlockedWord) {
  // 1. Self-aliased Open(store.db_path()) after external unlink/replace (#5).
  UserNgramStore store_a;
  ASSERT_TRUE(store_a.Open(db_path_));
  ASSERT_TRUE(store_a.LearnTransition("北京", "故宫", false));
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::remove(db_path_, ec));
  // Passing store_a.db_path() (reference to internal member cleared in Close())
  // MUST still succeed and reopen cleanly.
  ASSERT_TRUE(store_a.Open(store_a.db_path()));
  EXPECT_FALSE(store_a.db_path().empty());

  // 2. Real-time cross-process global block via MAP_SHARED header bloom (#11).
  UserNgramStore store_kb;
  ASSERT_TRUE(store_kb.Open(db_path_));
  EXPECT_FALSE(store_kb.IsGloballyBlocked("敏感词"));

  // Main app blocks "敏感词" while keyboard extension already has user_lm.bin
  // mapped (same inode, zero reopen!).
  ASSERT_TRUE(store_a.ApplyAction("", "敏感词", kRimeLmActionBlockGlobal));
  EXPECT_TRUE(store_kb.IsGloballyBlocked("敏感词"));
  EXPECT_FLOAT_EQ(store_kb.ComputeUserBigramGain("任意", "敏感词"), -10.0f);

  // Main app resets global block -> keyboard sees removal immediately too.
  ASSERT_TRUE(store_a.ApplyAction("", "敏感词", kRimeLmActionReset));
  EXPECT_FALSE(store_kb.IsGloballyBlocked("敏感词"));

  // 3. Blocking 3+ words then pinning/blocking a 4th MUST NEVER resurrect any
  //    blocked word (#6).
  ASSERT_TRUE(store_a.ApplyAction("今天", "加班", kRimeLmActionBlock));
  ASSERT_TRUE(store_a.ApplyAction("今天", "开会", kRimeLmActionBlock));
  ASSERT_TRUE(store_a.ApplyAction("今天", "出差", kRimeLmActionBlock));
  // Pinning a 4th word must NOT delete any of the 3 blocked tombstones!
  ASSERT_TRUE(store_a.ApplyAction("今天", "放假", kRimeLmActionPin));
  EXPECT_FLOAT_EQ(store_a.ComputeUserBigramGain("今天", "加班"), -10.0f);
  EXPECT_FLOAT_EQ(store_a.ComputeUserBigramGain("今天", "开会"), -10.0f);
  EXPECT_FLOAT_EQ(store_a.ComputeUserBigramGain("今天", "出差"), -10.0f);

  // Blocking a 4th word in the same 5-target slot keeps all 4 blocked, AND
  // pinning a 5th word + passively learning a 6th word MUST STILL leave >= 1
  // unprotected learning slot so none of the 4 blocked tombstones is overwritten!
  ASSERT_TRUE(store_a.ApplyAction("今天", "熬夜", kRimeLmActionBlock));
  ASSERT_TRUE(store_a.ApplyAction("今天", "旅游", kRimeLmActionPin));
  ASSERT_TRUE(store_a.LearnTransition("今天", "散步", false));
  EXPECT_FLOAT_EQ(store_a.ComputeUserBigramGain("今天", "加班"), -10.0f);
  EXPECT_FLOAT_EQ(store_a.ComputeUserBigramGain("今天", "开会"), -10.0f);
  EXPECT_FLOAT_EQ(store_a.ComputeUserBigramGain("今天", "出差"), -10.0f);
  EXPECT_FLOAT_EQ(store_a.ComputeUserBigramGain("今天", "熬夜"), -10.0f);
  EXPECT_GT(store_a.ComputeUserBigramGain("今天", "散步"), 0.0f);
}
#endif

}  // namespace
}  // namespace rime::lm
