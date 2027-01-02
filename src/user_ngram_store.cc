// Copyright RIME Developers. Distributed under the BSD License.

#include "user_ngram_store.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <thread>
#include <rime/algo/dynamics.h>
#include "lm_text_utils.h"

#if defined(_WIN32)
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace rime::lm {

namespace {

constexpr int kFastLockWaitMs = 3;
constexpr int kMaintenanceLockWaitMs = 25;

uint64_t CurrentEpochMs() {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<milliseconds>(system_clock::now().time_since_epoch())
          .count());
}

int16_t SaturatingAddI16(int16_t a, int delta) {
  int v = static_cast<int>(a) + delta;
  if (v > INT16_MAX)
    return INT16_MAX;
  if (v < 0)
    return 0;
  return static_cast<int16_t>(v);
}

int8_t SaturatingAddI8(int8_t a, int delta) {
  int v = static_cast<int>(a) + delta;
  if (v > 127)
    return 127;
  if (v < -127)
    return -127;
  return static_cast<int8_t>(v);
}

inline uint32_t AtomicLoadU32(const uint32_t* p) {
#if defined(_MSC_VER)
  return reinterpret_cast<const std::atomic<uint32_t>*>(p)->load(
      std::memory_order_acquire);
#else
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

inline void AtomicStoreU32(uint32_t* p, uint32_t v) {
#if defined(_MSC_VER)
  reinterpret_cast<std::atomic<uint32_t>*>(p)->store(v,
                                                     std::memory_order_release);
#else
  __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

inline uint64_t AtomicLoadU64(const uint64_t* p,
                              std::memory_order order = std::memory_order_acquire) {
#if defined(_MSC_VER)
  return reinterpret_cast<const std::atomic<uint64_t>*>(p)->load(order);
#else
  const int mem = (order == std::memory_order_relaxed) ? __ATOMIC_RELAXED
                                                       : __ATOMIC_ACQUIRE;
  return __atomic_load_n(p, mem);
#endif
}

inline void AtomicStoreU64(uint64_t* p,
                           uint64_t v,
                           std::memory_order order = std::memory_order_release) {
#if defined(_MSC_VER)
  reinterpret_cast<std::atomic<uint64_t>*>(p)->store(v, order);
#else
  const int mem = (order == std::memory_order_relaxed) ? __ATOMIC_RELAXED
                                                       : __ATOMIC_RELEASE;
  __atomic_store_n(p, v, mem);
#endif
}

inline void CpuYield() {
#if defined(__aarch64__)
  __asm__ volatile("yield");
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
  __asm__ volatile("pause");
#else
  std::this_thread::yield();
#endif
}

class ScopedFlock {
 public:
#if defined(_WIN32)
  explicit ScopedFlock(void* handle, int max_wait_ms = kFastLockWaitMs)
      : handle_(handle) {
    if (!handle_)
      return;
    OVERLAPPED ov{};
    for (int attempt = 0; attempt <= max_wait_ms; ++attempt) {
      if (LockFileEx(handle_,
                     LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0,
                     MAXDWORD, MAXDWORD, &ov)) {
        locked_ = true;
        return;
      }
      if (attempt < max_wait_ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
  }
  ~ScopedFlock() {
    if (locked_ && handle_) {
      OVERLAPPED ov{};
      UnlockFileEx(handle_, 0, MAXDWORD, MAXDWORD, &ov);
    }
  }
#else
  explicit ScopedFlock(int fd, int max_wait_ms = kFastLockWaitMs) : fd_(fd) {
    if (fd_ < 0)
      return;
    for (int attempt = 0; attempt <= max_wait_ms; ++attempt) {
      int rc = ::flock(fd_, LOCK_EX | LOCK_NB);
      if (rc == 0) {
        locked_ = true;
        return;
      }
      if (errno == EINTR) {
        --attempt;
        continue;
      }
      if (errno != EWOULDBLOCK) {
        return;
      }
      if (attempt < max_wait_ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
  }
  ~ScopedFlock() {
    if (locked_ && fd_ >= 0) {
      ::flock(fd_, LOCK_UN);
    }
  }
#endif

  bool locked() const { return locked_; }

 private:
#if defined(_WIN32)
  void* handle_ = nullptr;
#else
  int fd_ = -1;
#endif
  bool locked_ = false;
};

double ReadDecayedDee(const UserNgramTarget& t, uint32_t now_tick) {
  if (!std::isfinite(t.dee) || t.dee <= 0.0f)
    return 0.0;
  uint32_t safe_last = std::min(t.last_tick, now_tick);
  double val = rime::algo::formula_d(0.0, static_cast<double>(now_tick),
                                     static_cast<double>(t.dee),
                                     static_cast<double>(safe_last));
  return (std::isfinite(val) && val > 0.0) ? val : 0.0;
}

float ComputeTargetHabit(const UserNgramTarget& t,
                         uint32_t now_tick,
                         float alpha) {
  const double dee_decayed = ReadDecayedDee(t, now_tick);
  return alpha *
         static_cast<float>(std::log1p(dee_decayed) +
                            0.35 * std::log1p(std::max<int>(0, t.commits)));
}

bool IsProtected(const UserNgramTarget& t) {
  return (t.flags & (kTargetFlagPinned | kTargetFlagBlocked)) != 0;
}

bool HeaderValid(const UserLmHeader* hdr) {
  if (!hdr)
    return false;
  return std::memcmp(hdr->magic, kUserLmMagic, sizeof(kUserLmMagic)) == 0 &&
         hdr->version == kUserLmVersion && hdr->endian == kLmModelEndian &&
         hdr->bucket_count == kUserLmBuckets &&
         hdr->ways_per_bucket == kUserLmWays;
}

void EnforceProtectedCap(UserNgramSlot* slot, int keep_idx) {
  constexpr int kMaxTotalProtectedPerSlot = 4;  // Always leave >= 1/5 for learning
  constexpr int kMaxBlockedPerSlot = 4;
  int pinned_count = 0;
  int blocked_count = 0;
  for (uint8_t i = 0; i < slot->count; ++i) {
    if ((slot->targets[i].flags & kTargetFlagPinned) != 0)
      ++pinned_count;
    if ((slot->targets[i].flags & kTargetFlagBlocked) != 0)
      ++blocked_count;
  }

  // 1. Pinned items yield to Blocked tombstones so pinning can NEVER delete a
  //    Blocked entry and resurrect a user-blocked word; preserve `keep_idx` up
  //    to 3 Blocks + 1 Pin, and if 4 Blocks already exist convert the 5th-slot
  //    Pin into a strong +2.0 Boost so >= 1 slot stays unprotected for learning.
  while (pinned_count + blocked_count >
             static_cast<int>(kMaxProtectedPerSlot) &&
         pinned_count > 0) {
    int victim = -1;
    uint32_t oldest_tick = UINT32_MAX;
    for (uint8_t i = 0; i < slot->count; ++i) {
      if (static_cast<int>(i) == keep_idx)
        continue;
      if ((slot->targets[i].flags & kTargetFlagPinned) == 0)
        continue;
      if (victim < 0 || slot->targets[i].last_tick < oldest_tick) {
        oldest_tick = slot->targets[i].last_tick;
        victim = static_cast<int>(i);
      }
    }
    if (victim >= 0) {
      slot->targets[victim].flags &= static_cast<uint8_t>(~kTargetFlagPinned);
      --pinned_count;
    } else if (pinned_count + blocked_count > kMaxTotalProtectedPerSlot &&
               keep_idx >= 0 && keep_idx < static_cast<int>(slot->count) &&
               (slot->targets[keep_idx].flags & kTargetFlagPinned) != 0) {
      slot->targets[keep_idx].flags &= static_cast<uint8_t>(~kTargetFlagPinned);
      slot->targets[keep_idx].flags |= kTargetFlagBoosted;
      slot->targets[keep_idx].manual_delta_q =
          SaturatingAddI8(slot->targets[keep_idx].manual_delta_q, 8);
      --pinned_count;
    } else {
      break;
    }
  }

  // 2. Allow up to kMaxBlockedPerSlot (4 of 5) explicit Blocked tombstones in a
  //    single context; only evict the oldest block if a 5th block is added.
  while (blocked_count > kMaxBlockedPerSlot) {
    int victim = -1;
    uint32_t oldest_tick = UINT32_MAX;
    for (uint8_t i = 0; i < slot->count; ++i) {
      if (static_cast<int>(i) == keep_idx)
        continue;
      if ((slot->targets[i].flags & kTargetFlagBlocked) == 0)
        continue;
      if (victim < 0 || slot->targets[i].last_tick < oldest_tick) {
        oldest_tick = slot->targets[i].last_tick;
        victim = static_cast<int>(i);
      }
    }
    if (victim < 0)
      break;
    for (uint8_t j = static_cast<uint8_t>(victim); j + 1 < slot->count; ++j) {
      slot->targets[j] = slot->targets[j + 1];
    }
    --slot->count;
    std::memset(&slot->targets[slot->count], 0, sizeof(UserNgramTarget));
    if (victim < keep_idx) {
      --keep_idx;
    }
    --blocked_count;
  }
}

void ApplyActionToTarget(UserNgramSlot* slot,
                         int t_idx,
                         uint32_t now_tick,
                         RimeLmPredictAction act) {
  UserNgramTarget& target = slot->targets[t_idx];
  target.last_tick = now_tick;
  switch (act) {
    case kRimeLmActionBoost:
      target.manual_delta_q = SaturatingAddI8(target.manual_delta_q, 8);
      target.flags |= kTargetFlagBoosted;
      target.flags &= static_cast<uint8_t>(~kTargetFlagBlocked);
      break;
    case kRimeLmActionDemote:
      target.manual_delta_q = SaturatingAddI8(target.manual_delta_q, -8);
      target.flags |= kTargetFlagBoosted;
      target.flags &= static_cast<uint8_t>(~kTargetFlagPinned);
      break;
    case kRimeLmActionPin:
      target.flags |= kTargetFlagPinned;
      target.flags &= static_cast<uint8_t>(~kTargetFlagBlocked);
      EnforceProtectedCap(slot, t_idx);
      break;
    case kRimeLmActionBlock:
    case kRimeLmActionBlockGlobal:
      target.flags |= kTargetFlagBlocked;
      target.flags &= static_cast<uint8_t>(~kTargetFlagPinned);
      EnforceProtectedCap(slot, t_idx);
      break;
    case kRimeLmActionReset:
      target.flags = 0;
      target.manual_delta_q = 0;
      break;
  }
}

void ComputeBloomBits(std::string_view word, uint32_t* bit1, uint32_t* bit2) {
  uint64_t h1 = Fnv1a64Str(word);
  uint64_t h2 = Fnv1a64Str(word, h1 ^ 0x9E3779B97F4A7C15ULL);
  *bit1 = static_cast<uint32_t>(h1 & 255u);
  *bit2 = static_cast<uint32_t>(h2 & 255u);
}

bool HasTabOrNewline(std::string_view s) {
  for (char c : s) {
    if (c == '\t' || c == '\n' || c == '\r')
      return true;
  }
  return false;
}

}  // namespace

UserNgramStore::~UserNgramStore() {
  Close();
}

bool UserNgramStore::Open(const rime::path& db_path_arg) {
  // Copy upfront so Close() -> db_path_.clear() never aliases the argument
  // when callers pass store.Open(store.db_path()).
  const rime::path db_path = db_path_arg;
  if (db_path.empty())
    return false;
  if (IsOpen() && db_path_ == db_path) {
#if defined(_WIN32)
    return true;
#else
    struct stat cur{};
    if (::stat(db_path_.c_str(), &cur) == 0 && cur.st_dev == mapped_dev_ &&
        cur.st_ino == mapped_ino_) {
      return true;
    }
    // Underlying file was unlinked or replaced by another process; reopen.
#endif
  }
  Close();

  std::error_code ec;
  if (db_path.has_parent_path()) {
    std::filesystem::create_directories(db_path.parent_path(), ec);
  }

#if defined(_WIN32)
  std::wstring wpath = db_path.wstring();
  HANDLE hfile = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                             OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hfile == INVALID_HANDLE_VALUE)
    return false;
  LARGE_INTEGER sz{};
  bool need_resize = !GetFileSizeEx(hfile, &sz) ||
                     static_cast<uint64_t>(sz.QuadPart) != kUserLmFileSize;
  if (need_resize) {
    ScopedFlock lock(hfile, kMaintenanceLockWaitMs);
    if (!lock.locked()) {
      CloseHandle(hfile);
      return false;
    }
    LARGE_INTEGER target{};
    target.QuadPart = static_cast<LONGLONG>(kUserLmFileSize);
    if (!SetFilePointerEx(hfile, target, nullptr, FILE_BEGIN) ||
        !SetEndOfFile(hfile)) {
      CloseHandle(hfile);
      return false;
    }
  }
  HANDLE hmap =
      CreateFileMappingW(hfile, nullptr, PAGE_READWRITE, 0,
                         static_cast<DWORD>(kUserLmFileSize), nullptr);
  if (!hmap) {
    CloseHandle(hfile);
    return false;
  }
  void* view = MapViewOfFile(hmap, FILE_MAP_ALL_ACCESS, 0, 0, kUserLmFileSize);
  if (!view) {
    CloseHandle(hmap);
    CloseHandle(hfile);
    return false;
  }
  file_handle_ = hfile;
  map_handle_ = hmap;
  base_ = static_cast<uint8_t*>(view);
#else
  int fd = ::open(db_path.c_str(), O_RDWR | O_CREAT, 0600);
  if (fd < 0)
    return false;
  struct stat st{};
  bool fstat_ok = (::fstat(fd, &st) == 0);
  bool need_resize =
      !fstat_ok || (static_cast<size_t>(st.st_size) != kUserLmFileSize);
  if (need_resize) {
    ScopedFlock lock(fd, kMaintenanceLockWaitMs);
    if (!lock.locked()) {
      ::close(fd);
      return false;
    }
    fstat_ok = (::fstat(fd, &st) == 0);
    if (!fstat_ok || static_cast<size_t>(st.st_size) != kUserLmFileSize) {
      if (::ftruncate(fd, static_cast<off_t>(kUserLmFileSize)) != 0) {
        ::close(fd);
        return false;
      }
      fstat_ok = (::fstat(fd, &st) == 0);
    }
  }
  void* view = ::mmap(nullptr, kUserLmFileSize, PROT_READ | PROT_WRITE,
                      MAP_SHARED, fd, 0);
  if (view == MAP_FAILED) {
    ::close(fd);
    return false;
  }
  fd_ = fd;
  mapped_dev_ = fstat_ok ? st.st_dev : 0;
  mapped_ino_ = fstat_ok ? st.st_ino : 0;
  base_ = static_cast<uint8_t*>(view);
#endif

  db_path_ = db_path;
  if (!HeaderValid(header())) {
#if defined(_WIN32)
    ScopedFlock lock(file_handle_, kMaintenanceLockWaitMs);
#else
    ScopedFlock lock(fd_, kMaintenanceLockWaitMs);
#endif
    if (!lock.locked()) {
      Close();
      return false;
    }
    if (!HeaderValid(header())) {
      if (!InitHeaderUnderLock()) {
        Close();
        return false;
      }
    }
  }
  if (AtomicLoadU32(&header()->global_block_epoch) != 0u) {
    for (size_t i = 0; i < 4; ++i) {
      global_bloom_[i] =
          AtomicLoadU64(&header()->global_bloom[i], std::memory_order_acquire);
    }
  } else {
    RebuildGlobalBloom();
  }
  return true;
}

void UserNgramStore::Close() {
  if (base_) {
    Flush();
#if defined(_WIN32)
    UnmapViewOfFile(base_);
    if (map_handle_)
      CloseHandle(map_handle_);
    if (file_handle_)
      CloseHandle(file_handle_);
    map_handle_ = nullptr;
    file_handle_ = nullptr;
#else
    ::munmap(base_, kUserLmFileSize);
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    mapped_dev_ = 0;
    mapped_ino_ = 0;
#endif
    base_ = nullptr;
  }
  db_path_.clear();
  global_bloom_.fill(0);
}

bool UserNgramStore::Flush() {
  if (!base_)
    return false;
#if defined(_WIN32)
  ScopedFlock lock(file_handle_, kMaintenanceLockWaitMs);
  if (!lock.locked()) {
    LOG(WARNING) << "lm: Flush timed out waiting for user_lm.bin lock";
    return false;
  }
  FlushViewOfFile(base_, kUserLmFileSize);
  FlushFileBuffers(file_handle_);
  return true;
#else
  ScopedFlock lock(fd_, kMaintenanceLockWaitMs);
  if (!lock.locked()) {
    LOG(WARNING) << "lm: Flush timed out waiting for user_lm.bin lock";
    return false;
  }
  return ::msync(base_, kUserLmFileSize, MS_SYNC) == 0;
#endif
}

bool UserNgramStore::InitHeaderUnderLock() {
  std::memset(base_, 0, kUserLmFileSize);
  auto* hdr = header();
  std::memcpy(hdr->magic, kUserLmMagic, sizeof(kUserLmMagic));
  hdr->version = kUserLmVersion;
  hdr->endian = kLmModelEndian;
  hdr->bucket_count = kUserLmBuckets;
  hdr->ways_per_bucket = kUserLmWays;
  AtomicStoreU32(&hdr->global_tick, 1u);
  AtomicStoreU32(&hdr->active_slots, 0u);
  hdr->updated_epoch_ms = CurrentEpochMs();
  for (size_t i = 0; i < 4; ++i) {
    AtomicStoreU64(&hdr->global_bloom[i], 0ULL, std::memory_order_relaxed);
  }
  AtomicStoreU32(&hdr->global_block_epoch, 1u);
  std::atomic_thread_fence(std::memory_order_release);
  return true;
}

void UserNgramStore::RebuildGlobalBloom() {
  global_bloom_.fill(0);
  if (!base_)
    return;
  for (size_t b = 0; b < kUserLmBuckets; ++b) {
    for (size_t w = 0; w < kUserLmWays; ++w) {
      UserNgramSlot snap{};
      if (!ReadSlotSnapshot(b, w, &snap))
        continue;
      if (snap.order == 0 && snap.count > 0 && snap.ctx_len > 0) {
        std::string_view word(snap.ctx_text, snap.ctx_len);
        for (uint8_t i = 0; i < snap.count; ++i) {
          if ((snap.targets[i].flags & kTargetFlagBlocked) != 0) {
            AddGlobalBloom(word);
            break;
          }
        }
      }
    }
  }
}

void UserNgramStore::SyncGlobalBloomToHeaderUnderLock() {
  if (!base_)
    return;
  auto* hdr = header();
  for (size_t i = 0; i < 4; ++i) {
    AtomicStoreU64(&hdr->global_bloom[i], global_bloom_[i],
                   std::memory_order_release);
  }
  uint32_t next_ep = AtomicLoadU32(&hdr->global_block_epoch) + 1u;
  if (next_ep == 0u)
    next_ep = 1u;
  AtomicStoreU32(&hdr->global_block_epoch, next_ep);
}

void UserNgramStore::AddGlobalBloom(std::string_view word) {
  uint32_t b1 = 0, b2 = 0;
  ComputeBloomBits(word, &b1, &b2);
  global_bloom_[b1 >> 6] |= (uint64_t{1} << (b1 & 63u));
  global_bloom_[b2 >> 6] |= (uint64_t{1} << (b2 & 63u));
}

void UserNgramStore::AddGlobalBloomToHeaderUnderLock(std::string_view word) {
  AddGlobalBloom(word);
  if (!base_)
    return;
  auto* hdr = header();
  if (AtomicLoadU32(&hdr->global_block_epoch) == 0u) {
    // First global-block write on a fresh user_lm.bin: publish full rebuilt
    // bloom filter and initialize global_block_epoch to 1.
    RebuildGlobalBloom();
    SyncGlobalBloomToHeaderUnderLock();
    return;
  }
  uint32_t b1 = 0, b2 = 0;
  ComputeBloomBits(word, &b1, &b2);
  const uint64_t prev1 =
      AtomicLoadU64(&hdr->global_bloom[b1 >> 6], std::memory_order_relaxed);
  AtomicStoreU64(&hdr->global_bloom[b1 >> 6],
                 prev1 | (uint64_t{1} << (b1 & 63u)),
                 std::memory_order_release);
  const uint64_t prev2 =
      AtomicLoadU64(&hdr->global_bloom[b2 >> 6], std::memory_order_relaxed);
  AtomicStoreU64(&hdr->global_bloom[b2 >> 6],
                 prev2 | (uint64_t{1} << (b2 & 63u)),
                 std::memory_order_release);
  uint32_t next_ep = AtomicLoadU32(&hdr->global_block_epoch) + 1u;
  if (next_ep == 0u)
    next_ep = 1u;
  AtomicStoreU32(&hdr->global_block_epoch, next_ep);
}

bool UserNgramStore::MayBeGloballyBlocked(std::string_view word) const {
  uint32_t b1 = 0, b2 = 0;
  ComputeBloomBits(word, &b1, &b2);
  if (base_ && AtomicLoadU32(&header()->global_block_epoch) != 0u) {
    const uint64_t w1 =
        AtomicLoadU64(&header()->global_bloom[b1 >> 6],
                      std::memory_order_acquire);
    const uint64_t w2 =
        AtomicLoadU64(&header()->global_bloom[b2 >> 6],
                      std::memory_order_acquire);
    return ((w1 & (uint64_t{1} << (b1 & 63u))) != 0) &&
           ((w2 & (uint64_t{1} << (b2 & 63u))) != 0);
  }
  const bool hit1 = (global_bloom_[b1 >> 6] & (uint64_t{1} << (b1 & 63u))) != 0;
  const bool hit2 = (global_bloom_[b2 >> 6] & (uint64_t{1} << (b2 & 63u))) != 0;
  return hit1 && hit2;
}

bool UserNgramStore::ValidateSlot(const UserNgramSlot& slot) {
  if (slot.order > 3u)
    return false;
  if (slot.count > kUserLmMaxTargets)
    return false;
  if (slot.ctx_len >= sizeof(slot.ctx_text))
    return false;
  if (slot.ctx_text[slot.ctx_len] != '\0')
    return false;
  for (uint8_t i = 0; i < slot.count; ++i) {
    const auto& t = slot.targets[i];
    if (t.text_len == 0 || t.text_len >= sizeof(t.text))
      return false;
    if (t.text[t.text_len] != '\0')
      return false;
    if (!std::isfinite(t.dee) || t.dee < 0.0f)
      return false;
    if (t.commits < 0)
      return false;
  }
  return true;
}

bool UserNgramStore::ReadSlotSnapshot(size_t bucket_idx,
                                      size_t way,
                                      UserNgramSlot* out) const {
  if (!base_ || bucket_idx >= kUserLmBuckets || way >= kUserLmWays || !out) {
    return false;
  }
  const UserNgramSlot* src = &buckets()[bucket_idx].ways[way];
  for (int attempt = 0; attempt < 3; ++attempt) {
    const uint32_t seq1 = AtomicLoadU32(&src->write_seq);
    if ((seq1 & 1u) != 0) {
      if (attempt < 2) {
        CpuYield();
        continue;
      }
      // Read path NEVER clears an odd write_seq slot.
      return false;
    }
    std::memcpy(out, src, sizeof(UserNgramSlot));
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t seq2 = AtomicLoadU32(&src->write_seq);
    if (seq1 == seq2) {
      return ValidateSlot(*out);
    }
  }
  return false;
}

bool UserNgramStore::FindSlotSnapshot(uint8_t order,
                                      std::string_view ctx,
                                      UserNgramSlot* out) const {
  if (!base_ || !out || ctx.empty() || ctx.size() >= 36u)
    return false;
  if (AtomicLoadU32(&header()->active_slots) == 0u)
    return false;
  const uint64_t hash = HashOrderAndContext(order, ctx);
  const size_t bucket_idx = static_cast<size_t>(hash & (kUserLmBuckets - 1u));
  const UserNgramBucket& bucket = buckets()[bucket_idx];
  for (size_t w = 0; w < kUserLmWays; ++w) {
    // Seqlock-protected 20-byte header pre-check before copying 256 bytes:
    // skips empty or non-matching ways in ~2 ns.
    const UserNgramSlot* src = &bucket.ways[w];
    const uint32_t seq1 = AtomicLoadU32(&src->write_seq);
    if ((seq1 & 1u) == 0u) {
      const uint8_t cnt = src->count;
      const uint64_t h = src->ctx_hash;
      const uint8_t ord = src->order;
      const uint8_t clen = src->ctx_len;
      std::atomic_thread_fence(std::memory_order_acquire);
      if (AtomicLoadU32(&src->write_seq) == seq1) {
        if (cnt == 0u || h != hash || ord != order || clen != ctx.size()) {
          continue;
        }
      }
    }
    UserNgramSlot snap{};
    if (!ReadSlotSnapshot(bucket_idx, w, &snap))
      continue;
    if (snap.count > 0 && snap.ctx_hash == hash && snap.order == order &&
        snap.ctx_len == ctx.size() &&
        std::memcmp(snap.ctx_text, ctx.data(), ctx.size()) == 0) {
      *out = snap;
      return true;
    }
  }
  return false;
}

void UserNgramStore::RepairSlotUnderLock(UserNgramSlot* slot) {
  static_assert(offsetof(UserNgramSlot, write_seq) == 12u,
                "UserNgramSlot::write_seq must be at offset 12");
  constexpr size_t kWriteSeqOffset = offsetof(UserNgramSlot, write_seq);
  constexpr size_t kAfterWriteSeq = kWriteSeqOffset + sizeof(uint32_t);

  const uint32_t seq = AtomicLoadU32(&slot->write_seq);
  bool torn = ((seq & 1u) != 0);
  if (!torn) {
    UserNgramSlot tmp{};
    std::memcpy(&tmp, slot, sizeof(UserNgramSlot));
    torn = !ValidateSlot(tmp);
  }
  if (!torn)
    return;

  const uint32_t odd_seq = (seq & 1u) ? seq : (seq + 1u);
  AtomicStoreU32(&slot->write_seq, odd_seq);
  std::atomic_thread_fence(std::memory_order_acq_rel);

  auto* dst_bytes = reinterpret_cast<uint8_t*>(slot);
  std::memset(dst_bytes, 0, kWriteSeqOffset);
  std::memset(dst_bytes + kAfterWriteSeq, 0,
              sizeof(UserNgramSlot) - kAfterWriteSeq);
  std::atomic_thread_fence(std::memory_order_release);
  AtomicStoreU32(&slot->write_seq, odd_seq + 1u);
}

void UserNgramStore::WriteSlotUnderLock(UserNgramSlot* dst,
                                        const UserNgramSlot& next) {
  static_assert(offsetof(UserNgramSlot, write_seq) == 12u,
                "UserNgramSlot::write_seq must be at offset 12");
  constexpr size_t kWriteSeqOffset = offsetof(UserNgramSlot, write_seq);
  constexpr size_t kAfterWriteSeq = kWriteSeqOffset + sizeof(uint32_t);

  const uint32_t cur = AtomicLoadU32(&dst->write_seq);
  const uint32_t odd_seq = (cur & 1u) ? cur : (cur + 1u);
  AtomicStoreU32(&dst->write_seq, odd_seq);
  std::atomic_thread_fence(std::memory_order_acq_rel);

  auto* dst_bytes = reinterpret_cast<uint8_t*>(dst);
  const auto* src_bytes = reinterpret_cast<const uint8_t*>(&next);
  std::memcpy(dst_bytes, src_bytes, kWriteSeqOffset);
  std::memcpy(dst_bytes + kAfterWriteSeq, src_bytes + kAfterWriteSeq,
              sizeof(UserNgramSlot) - kAfterWriteSeq);
  std::atomic_thread_fence(std::memory_order_release);
  AtomicStoreU32(&dst->write_seq, odd_seq + 1u);
}

uint32_t UserNgramStore::AdvanceTickUnderLock() {
  auto* hdr = header();
  uint32_t tick = AtomicLoadU32(&hdr->global_tick);
  if (tick >= std::numeric_limits<uint32_t>::max() - 1u) {
    tick >>= 1;
    AtomicStoreU32(&hdr->global_tick, tick);
    for (size_t b = 0; b < kUserLmBuckets; ++b) {
      for (size_t w = 0; w < kUserLmWays; ++w) {
        UserNgramSlot* dst = &buckets()[b].ways[w];
        RepairSlotUnderLock(dst);
        UserNgramSlot copy{};
        std::memcpy(&copy, dst, sizeof(UserNgramSlot));
        if (copy.count == 0)
          continue;
        copy.last_used_tick >>= 1;
        for (uint8_t i = 0; i < copy.count; ++i) {
          copy.targets[i].last_tick >>= 1;
        }
        WriteSlotUnderLock(dst, copy);
      }
    }
  }
  ++tick;
  AtomicStoreU32(&hdr->global_tick, tick);
  hdr->updated_epoch_ms = CurrentEpochMs();
  return tick;
}

bool UserNgramStore::UpsertUnderLock(
    uint8_t order,
    std::string_view ctx_text,
    std::string_view word,
    double delta,
    bool increment_commit,
    uint32_t now_tick,
    std::optional<RimeLmPredictAction> action_override) {
  if (ctx_text.empty() || ctx_text.size() >= 36u || word.empty() ||
      word.size() >= 24u) {
    return false;
  }
  const uint64_t hash = HashOrderAndContext(order, ctx_text);
  const size_t bucket_idx = static_cast<size_t>(hash & (kUserLmBuckets - 1u));
  UserNgramBucket* bucket = &buckets()[bucket_idx];

  int match_way = -1;
  int empty_way = -1;
  int lru_unprotected_way = -1;
  uint32_t lru_unprotected_tick = UINT32_MAX;
  int lru_any_way = 0;
  uint32_t lru_any_tick = UINT32_MAX;

  for (size_t w = 0; w < kUserLmWays; ++w) {
    UserNgramSlot* s = &bucket->ways[w];
    RepairSlotUnderLock(s);
    if (s->count == 0) {
      if (empty_way < 0)
        empty_way = static_cast<int>(w);
      continue;
    }
    if (s->ctx_hash == hash && s->order == order &&
        s->ctx_len == ctx_text.size() &&
        std::memcmp(s->ctx_text, ctx_text.data(), ctx_text.size()) == 0) {
      match_way = static_cast<int>(w);
      break;
    }
    bool has_prot = false;
    for (uint8_t i = 0; i < s->count; ++i) {
      if (IsProtected(s->targets[i])) {
        has_prot = true;
        break;
      }
    }
    if (!has_prot && s->last_used_tick <= lru_unprotected_tick) {
      lru_unprotected_tick = s->last_used_tick;
      lru_unprotected_way = static_cast<int>(w);
    }
    if (s->last_used_tick <= lru_any_tick) {
      lru_any_tick = s->last_used_tick;
      lru_any_way = static_cast<int>(w);
    }
  }

  int target_way = match_way;
  bool creating_slot = false;
  if (target_way < 0) {
    if (empty_way >= 0) {
      target_way = empty_way;
      creating_slot = true;
    } else if (lru_unprotected_way >= 0) {
      target_way = lru_unprotected_way;
      creating_slot = true;
    } else {
      target_way = lru_any_way;
      creating_slot = true;
    }
  }

  UserNgramSlot* dst = &bucket->ways[target_way];
  UserNgramSlot slot{};
  if (creating_slot) {
    const uint32_t cur_active = AtomicLoadU32(&header()->active_slots);
    if (dst->count == 0 && cur_active < kUserLmBuckets * kUserLmWays) {
      AtomicStoreU32(&header()->active_slots, cur_active + 1u);
    }
    slot.ctx_hash = hash;
    slot.last_used_tick = now_tick;
    slot.order = order;
    slot.count = 0;
    slot.ctx_len = static_cast<uint8_t>(ctx_text.size());
    std::memcpy(slot.ctx_text, ctx_text.data(), ctx_text.size());
    slot.ctx_text[ctx_text.size()] = '\0';
  } else {
    std::memcpy(&slot, dst, sizeof(UserNgramSlot));
    slot.last_used_tick = now_tick;
  }

  int t_idx = -1;
  for (uint8_t i = 0; i < slot.count; ++i) {
    if (slot.targets[i].text_len == word.size() &&
        std::memcmp(slot.targets[i].text, word.data(), word.size()) == 0) {
      t_idx = static_cast<int>(i);
      break;
    }
  }

  if (t_idx < 0) {
    if (slot.count < kUserLmMaxTargets) {
      t_idx = slot.count++;
    } else {
      // Evict lowest read-time-decayed dee among unprotected targets first.
      int victim = -1;
      double min_dee = std::numeric_limits<double>::infinity();
      for (uint8_t i = 0; i < slot.count; ++i) {
        if (IsProtected(slot.targets[i]))
          continue;
        double d = ReadDecayedDee(slot.targets[i], now_tick);
        if (victim < 0 || d < min_dee) {
          min_dee = d;
          victim = static_cast<int>(i);
        }
      }
      if (victim < 0) {
        const bool is_passive_learn = !action_override.has_value();
        for (uint8_t i = 0; i < slot.count; ++i) {
          if (is_passive_learn &&
              (slot.targets[i].flags & kTargetFlagBlocked) != 0) {
            continue;
          }
          double d = ReadDecayedDee(slot.targets[i], now_tick);
          if (victim < 0 || d < min_dee) {
            min_dee = d;
            victim = static_cast<int>(i);
          }
        }
        if (victim < 0 && is_passive_learn) {
          return false;
        }
      }
      t_idx = victim >= 0 ? victim : 0;
    }
    std::memset(&slot.targets[t_idx], 0, sizeof(UserNgramTarget));
    std::memcpy(slot.targets[t_idx].text, word.data(), word.size());
    slot.targets[t_idx].text[word.size()] = '\0';
    slot.targets[t_idx].text_len = static_cast<uint8_t>(word.size());
    slot.targets[t_idx].last_tick = now_tick;
  }

  UserNgramTarget& target = slot.targets[t_idx];
  if (delta > 0.0) {
    uint32_t safe_last = std::min(target.last_tick, now_tick);
    double updated =
        rime::algo::formula_d(delta, static_cast<double>(now_tick),
                              static_cast<double>(std::max(0.0f, target.dee)),
                              static_cast<double>(safe_last));
    target.dee = std::isfinite(updated) ? static_cast<float>(updated)
                                        : static_cast<float>(delta);
    target.last_tick = now_tick;
  } else if (target.last_tick == 0) {
    target.last_tick = now_tick;
  }
  if (increment_commit) {
    target.commits = SaturatingAddI16(target.commits, 1);
  }

  if (action_override.has_value()) {
    ApplyActionToTarget(&slot, t_idx, now_tick, *action_override);
  }

  WriteSlotUnderLock(dst, slot);
  return true;
}

bool UserNgramStore::UpdateExistingActionUnderLock(uint8_t order,
                                                   std::string_view ctx_text,
                                                   std::string_view word,
                                                   uint32_t now_tick,
                                                   RimeLmPredictAction action) {
  if (ctx_text.empty() || ctx_text.size() >= 36u || word.empty() ||
      word.size() >= 24u) {
    return false;
  }
  const uint64_t hash = HashOrderAndContext(order, ctx_text);
  const size_t bucket_idx = static_cast<size_t>(hash & (kUserLmBuckets - 1u));
  UserNgramBucket* bucket = &buckets()[bucket_idx];

  for (size_t w = 0; w < kUserLmWays; ++w) {
    UserNgramSlot* dst = &bucket->ways[w];
    RepairSlotUnderLock(dst);
    if (dst->count == 0 || dst->ctx_hash != hash || dst->order != order ||
        dst->ctx_len != ctx_text.size() ||
        std::memcmp(dst->ctx_text, ctx_text.data(), ctx_text.size()) != 0) {
      continue;
    }
    UserNgramSlot copy{};
    std::memcpy(&copy, dst, sizeof(UserNgramSlot));
    for (uint8_t i = 0; i < copy.count; ++i) {
      if (copy.targets[i].text_len == word.size() &&
          std::memcmp(copy.targets[i].text, word.data(), word.size()) == 0) {
        copy.last_used_tick = now_tick;
        ApplyActionToTarget(&copy, static_cast<int>(i), now_tick, action);
        WriteSlotUnderLock(dst, copy);
        return true;
      }
    }
    break;
  }
  return false;
}

bool UserNgramStore::ClearOverridesUnderLock(uint8_t order,
                                             std::string_view ctx_text,
                                             std::string_view word,
                                             bool* removed_global_block) {
  if (ctx_text.empty() || ctx_text.size() >= 36u || word.empty() ||
      word.size() >= 24u) {
    return false;
  }
  const uint64_t hash = HashOrderAndContext(order, ctx_text);
  const size_t bucket_idx = static_cast<size_t>(hash & (kUserLmBuckets - 1u));
  UserNgramBucket* bucket = &buckets()[bucket_idx];
  bool modified = false;

  for (size_t w = 0; w < kUserLmWays; ++w) {
    UserNgramSlot* dst = &bucket->ways[w];
    RepairSlotUnderLock(dst);
    if (dst->count == 0 || dst->ctx_hash != hash || dst->order != order ||
        dst->ctx_len != ctx_text.size() ||
        std::memcmp(dst->ctx_text, ctx_text.data(), ctx_text.size()) != 0) {
      continue;
    }
    UserNgramSlot copy{};
    std::memcpy(&copy, dst, sizeof(UserNgramSlot));
    for (uint8_t i = 0; i < copy.count; ++i) {
      if (copy.targets[i].text_len == word.size() &&
          std::memcmp(copy.targets[i].text, word.data(), word.size()) == 0) {
        if (order == 0) {
          // Remove global block target entry completely so slot can be
          // reclaimed.
          for (uint8_t j = i; j + 1 < copy.count; ++j) {
            copy.targets[j] = copy.targets[j + 1];
          }
          --copy.count;
          std::memset(&copy.targets[copy.count], 0, sizeof(UserNgramTarget));
          if (copy.count == 0) {
            copy.ctx_hash = 0;
            copy.ctx_len = 0;
            copy.ctx_text[0] = '\0';
            const uint32_t cur_active = AtomicLoadU32(&header()->active_slots);
            if (cur_active > 0) {
              AtomicStoreU32(&header()->active_slots, cur_active - 1u);
            }
          }
          if (removed_global_block)
            *removed_global_block = true;
        } else {
          copy.targets[i].flags = 0;
          copy.targets[i].manual_delta_q = 0;
        }
        WriteSlotUnderLock(dst, copy);
        modified = true;
        break;
      }
    }
  }
  return modified;
}

bool UserNgramStore::LearnTransition(std::string_view cleaned_context,
                                     std::string_view word,
                                     bool from_prediction) {
  if (!IsOpen())
    return false;
  if (!IsValidChineseTargetWord(word, 1, 7, 23))
    return false;
  const CjkSuffixViews suf = ExtractCjkSuffixViews1To3(cleaned_context);
  if (suf.max_order == 0)
    return false;

#if defined(_WIN32)
  ScopedFlock lock(file_handle_, kFastLockWaitMs);
#else
  ScopedFlock lock(fd_, kFastLockWaitMs);
#endif
  if (!lock.locked())
    return false;

  const uint32_t now_tick = AdvanceTickUnderLock();
  const double delta = from_prediction ? 2.0 : 1.0;
  bool ok = false;
  for (uint8_t order = 1; order <= suf.max_order; ++order) {
    ok |= UpsertUnderLock(order, suf.s[order - 1], word, delta, true, now_tick,
                          std::nullopt);
  }
  return ok;
}

bool UserNgramStore::ApplyAction(std::string_view cleaned_context,
                                 std::string_view candidate,
                                 RimeLmPredictAction action) {
  if (!IsOpen())
    return false;
  if (!IsValidChineseTargetWord(candidate, 1, 7, 23))
    return false;

#if defined(_WIN32)
  ScopedFlock lock(file_handle_, kFastLockWaitMs);
#else
  ScopedFlock lock(fd_, kFastLockWaitMs);
#endif
  if (!lock.locked())
    return false;

  const uint32_t now_tick = AdvanceTickUnderLock();
  if (action == kRimeLmActionBlockGlobal) {
    if (UpsertUnderLock(0, candidate, candidate, 0.0, false, now_tick,
                        kRimeLmActionBlockGlobal)) {
      AddGlobalBloomToHeaderUnderLock(candidate);
      return true;
    }
    return false;
  }

  const CjkSuffixViews suf = ExtractCjkSuffixViews1To3(cleaned_context);
  if (action == kRimeLmActionReset) {
    bool removed_global = false;
    bool changed =
        ClearOverridesUnderLock(0, candidate, candidate, &removed_global);
    for (uint8_t order = 1; order <= suf.max_order; ++order) {
      changed |=
          ClearOverridesUnderLock(order, suf.s[order - 1], candidate, nullptr);
    }
    if (removed_global) {
      RebuildGlobalBloom();
      SyncGlobalBloomToHeaderUnderLock();
    }
    return changed;
  }

  if (suf.max_order == 0)
    return false;
  const bool ok = UpsertUnderLock(suf.max_order, suf.s[suf.max_order - 1],
                                  candidate, 0.0, false, now_tick, action);
  if (ok) {
    for (uint8_t order = 1; order < suf.max_order; ++order) {
      UpdateExistingActionUnderLock(order, suf.s[order - 1], candidate,
                                    now_tick, action);
    }
  }
  return ok;
}

UserContextLookupResult UserNgramStore::LookupBackoff(
    std::string_view cleaned_context) const {
  UserContextLookupResult result;
  if (!IsOpen())
    return result;
  const CjkSuffixViews suf = ExtractCjkSuffixViews1To3(cleaned_context);
  if (suf.max_order == 0)
    return result;

  const uint32_t now_tick = AtomicLoadU32(&header()->global_tick);
  result.candidates.reserve(15);

  for (int order = static_cast<int>(suf.max_order); order >= 1; --order) {
    const std::string_view ctx = suf.s[order - 1];
    const float alpha = (order == 3) ? 1.0f : (order == 2 ? 0.4f : 0.16f);
    UserNgramSlot snap{};
    if (!FindSlotSnapshot(static_cast<uint8_t>(order), ctx, &snap))
      continue;

    for (uint8_t i = 0; i < snap.count; ++i) {
      const auto& t = snap.targets[i];
      const std::string_view word(t.text, t.text_len);
      const float habit = ComputeTargetHabit(t, now_tick, alpha);
      const float manual = 0.25f * static_cast<float>(t.manual_delta_q);
      const bool pinned = (t.flags & kTargetFlagPinned) != 0;
      const bool blocked = (t.flags & kTargetFlagBlocked) != 0;

      UserCandidateInfo* existing = nullptr;
      for (auto& item : result.candidates) {
        if (item.text == word) {
          existing = &item;
          break;
        }
      }
      if (!existing) {
        UserCandidateInfo info;
        info.text.assign(word.data(), word.size());
        info.habit_score = habit;
        info.manual_bias = manual;
        info.is_pinned = pinned;
        info.is_blocked = blocked;
        info.best_order = static_cast<uint8_t>(order);
        result.candidates.push_back(std::move(info));
      } else {
        if (habit > existing->habit_score)
          existing->habit_score = habit;
        if (existing->manual_bias == 0.0f && manual != 0.0f) {
          existing->manual_bias = manual;
        }
        existing->is_pinned = existing->is_pinned || pinned;
        existing->is_blocked = existing->is_blocked || blocked;
      }
      if (blocked) {
        const bool seen =
            std::find(result.blocked_words.begin(), result.blocked_words.end(),
                      word) != result.blocked_words.end();
        if (!seen) {
          result.blocked_words.emplace_back(word.data(), word.size());
        }
      }
    }
  }
  return result;
}

bool UserNgramStore::HasActiveEntries() const {
  return IsOpen() && AtomicLoadU32(&header()->active_slots) > 0u;
}

bool UserNgramStore::IsGloballyBlocked(std::string_view word) const {
  if (!IsOpen() || word.empty() || word.size() >= 36u)
    return false;
  if (AtomicLoadU32(&header()->active_slots) == 0u)
    return false;
  if (!MayBeGloballyBlocked(word))
    return false;

  UserNgramSlot snap{};
  if (!FindSlotSnapshot(0, word, &snap))
    return false;
  for (uint8_t i = 0; i < snap.count; ++i) {
    if ((snap.targets[i].flags & kTargetFlagBlocked) != 0 &&
        snap.targets[i].text_len == word.size() &&
        std::memcmp(snap.targets[i].text, word.data(), word.size()) == 0) {
      return true;
    }
  }
  return false;
}

float UserNgramStore::ComputeUserBigramGain(std::string_view cleaned_context,
                                            std::string_view word) const {
  if (!IsOpen() || word.empty() || word.size() >= 24u)
    return 0.0f;
  if (AtomicLoadU32(&header()->active_slots) == 0u)
    return 0.0f;
  if (IsGloballyBlocked(word))
    return -10.0f;
  const CjkSuffixViews suf = ExtractCjkSuffixViews1To3(cleaned_context);
  if (suf.max_order == 0)
    return 0.0f;

  // Still honor context-local order-3 blocked tombstones before scoring
  // 2/1-char bigram backoff.
  if (suf.max_order >= 3u) {
    UserNgramSlot snap{};
    if (FindSlotSnapshot(3u, suf.s[2], &snap)) {
      for (uint8_t i = 0; i < snap.count; ++i) {
        const auto& t = snap.targets[i];
        if (t.text_len == word.size() &&
            std::memcmp(t.text, word.data(), word.size()) == 0) {
          if ((t.flags & kTargetFlagBlocked) != 0) {
            return -10.0f;
          }
          break;
        }
      }
    }
  }

  const uint32_t now_tick = AtomicLoadU32(&header()->global_tick);
  float best_habit = 0.0f;
  float manual_bias = 0.0f;
  bool has_manual = false;
  bool is_pinned = false;

  const uint8_t max_bigram_order = std::min<uint8_t>(suf.max_order, 2u);
  for (int order = static_cast<int>(max_bigram_order); order >= 1; --order) {
    const std::string_view ctx = suf.s[order - 1];
    const float alpha = (order == 2) ? 1.0f : 0.4f;
    UserNgramSlot snap{};
    if (!FindSlotSnapshot(static_cast<uint8_t>(order), ctx, &snap))
      continue;

    for (uint8_t i = 0; i < snap.count; ++i) {
      const auto& t = snap.targets[i];
      if (t.text_len == word.size() &&
          std::memcmp(t.text, word.data(), word.size()) == 0) {
        if ((t.flags & kTargetFlagBlocked) != 0) {
          return -10.0f;
        }
        const float habit = ComputeTargetHabit(t, now_tick, alpha);
        if (habit > best_habit)
          best_habit = habit;
        if (!has_manual && t.manual_delta_q != 0) {
          manual_bias = std::clamp(0.25f * static_cast<float>(t.manual_delta_q),
                                   -4.0f, 4.0f);
          has_manual = true;
        }
        if ((t.flags & kTargetFlagPinned) != 0)
          is_pinned = true;
        break;
      }
    }
  }
  const float raw = best_habit + manual_bias + (is_pinned ? 2.5f : 0.0f);
  return std::min(4.0f, raw);
}

bool UserNgramStore::ExportTsv(const rime::path& tsv_path) const {
  if (!IsOpen() || tsv_path.empty())
    return false;
#if defined(_WIN32)
  ScopedFlock lock(file_handle_, kMaintenanceLockWaitMs);
#else
  ScopedFlock lock(fd_, kMaintenanceLockWaitMs);
#endif
  if (!lock.locked()) {
    LOG(WARNING) << "lm: ExportTsv timed out waiting for user_lm.bin lock";
    return false;
  }

  std::error_code ec;
  if (tsv_path.has_parent_path()) {
    std::filesystem::create_directories(tsv_path.parent_path(), ec);
  }
  rime::path tmp_path(tsv_path.to_utf8_string() + ".tmp");
  std::ofstream out(tmp_path,
                    std::ios::out | std::ios::trunc | std::ios::binary);
  if (!out.is_open())
    return false;

  const uint32_t snap_tick = AtomicLoadU32(&header()->global_tick);
  out << "# rime_user_lm_tsv_v1\tglobal_tick=" << snap_tick << "\n";
  for (size_t b = 0; b < kUserLmBuckets; ++b) {
    for (size_t w = 0; w < kUserLmWays; ++w) {
      UserNgramSlot snap{};
      if (!ReadSlotSnapshot(b, w, &snap))
        continue;
      if (snap.count == 0 || snap.ctx_len == 0)
        continue;
      std::string_view ctx(snap.ctx_text, snap.ctx_len);
      if (HasTabOrNewline(ctx))
        continue;
      for (uint8_t i = 0; i < snap.count; ++i) {
        const auto& t = snap.targets[i];
        std::string_view word(t.text, t.text_len);
        if (HasTabOrNewline(word))
          continue;
        out << static_cast<unsigned>(snap.order) << '\t' << ctx << '\t' << word
            << '\t' << static_cast<int>(t.commits) << '\t' << t.dee << '\t'
            << t.last_tick << '\t' << static_cast<unsigned>(t.flags) << '\t'
            << static_cast<int>(t.manual_delta_q) << '\n';
      }
    }
  }
  out.flush();
  if (!out.good()) {
    out.close();
    std::filesystem::remove(tmp_path, ec);
    return false;
  }
  out.close();
  std::filesystem::rename(tmp_path, tsv_path, ec);
  if (ec) {
    std::filesystem::remove(tmp_path, ec);
    return false;
  }
  return true;
}

bool UserNgramStore::ImportTsv(const rime::path& tsv_path) {
  if (!IsOpen() || tsv_path.empty())
    return false;
  std::ifstream in(tsv_path, std::ios::in | std::ios::binary);
  if (!in.is_open())
    return false;

  std::string line;
  if (!std::getline(in, line))
    return false;
  if (!line.empty() && line.back() == '\r')
    line.pop_back();
  const std::string kPrefix = "# rime_user_lm_tsv_v1\tglobal_tick=";
  if (line.rfind(kPrefix, 0) != 0)
    return false;
  uint32_t src_global_tick = 0;
  try {
    unsigned long long parsed = std::stoull(line.substr(kPrefix.size()));
    src_global_tick =
        static_cast<uint32_t>(std::min<unsigned long long>(parsed, UINT32_MAX));
  } catch (...) {
    return false;
  }

#if defined(_WIN32)
  ScopedFlock lock(file_handle_, kMaintenanceLockWaitMs);
#else
  ScopedFlock lock(fd_, kMaintenanceLockWaitMs);
#endif
  if (!lock.locked()) {
    LOG(WARNING) << "lm: ImportTsv timed out waiting for user_lm.bin lock";
    return false;
  }

  const uint32_t dst_global_tick = AtomicLoadU32(&header()->global_tick);
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line.empty() || line[0] == '#')
      continue;

    std::vector<std::string> cols;
    std::stringstream ss(line);
    std::string field;
    while (std::getline(ss, field, '\t')) {
      cols.push_back(field);
    }
    if (cols.size() != 8)
      continue;

    unsigned order_u = 0;
    int commits_i = 0;
    float dee_f = 0.0f;
    unsigned long long row_tick_ull = 0;
    unsigned flags_u = 0;
    int delta_q_i = 0;
    try {
      order_u = static_cast<unsigned>(std::stoul(cols[0]));
      commits_i = std::stoi(cols[3]);
      dee_f = std::stof(cols[4]);
      row_tick_ull = std::stoull(cols[5]);
      flags_u = static_cast<unsigned>(std::stoul(cols[6]));
      delta_q_i = std::stoi(cols[7]);
    } catch (...) {
      continue;
    }
    if (order_u > 3u)
      continue;
    const std::string& ctx = cols[1];
    const std::string& word = cols[2];
    if (ctx.empty() || ctx.size() >= 36u ||
        !IsValidChineseTargetWord(word, 1, 7, 23)) {
      continue;
    }
    if (order_u == 0u) {
      if (ctx != word)
        continue;
    } else {
      if (!HasCjkCharacter(ctx))
        continue;
    }
    if (!std::isfinite(dee_f) || dee_f < 0.0f)
      continue;

    const uint32_t row_tick = static_cast<uint32_t>(
        std::min<unsigned long long>(row_tick_ull, UINT32_MAX));
    const uint32_t age =
        (src_global_tick >= row_tick) ? (src_global_tick - row_tick) : 0u;
    uint32_t mapped_tick = 0u;
    float adjusted_dee = dee_f;
    if (dst_global_tick >= age) {
      mapped_tick = dst_global_tick - age;
    } else {
      mapped_tick = 0u;
      const double pre_decayed =
          rime::algo::formula_d(0.0, static_cast<double>(age - dst_global_tick),
                                static_cast<double>(dee_f), 0.0);
      adjusted_dee = (std::isfinite(pre_decayed) && pre_decayed > 0.0)
                         ? static_cast<float>(pre_decayed)
                         : 0.0f;
    }

    // Ensure slot/target exists, then merge fields with normalized tick/decay.
    if (!UpsertUnderLock(static_cast<uint8_t>(order_u), ctx, word, 0.0, false,
                         dst_global_tick, std::nullopt)) {
      continue;
    }
    const uint64_t hash =
        HashOrderAndContext(static_cast<uint8_t>(order_u), ctx);
    const size_t bucket_idx = static_cast<size_t>(hash & (kUserLmBuckets - 1u));
    UserNgramBucket* bucket = &buckets()[bucket_idx];
    for (size_t w = 0; w < kUserLmWays; ++w) {
      UserNgramSlot* dst = &bucket->ways[w];
      if (dst->count == 0 || dst->ctx_hash != hash ||
          dst->order != static_cast<uint8_t>(order_u) ||
          dst->ctx_len != ctx.size() ||
          std::memcmp(dst->ctx_text, ctx.data(), ctx.size()) != 0) {
        continue;
      }
      UserNgramSlot copy{};
      std::memcpy(&copy, dst, sizeof(UserNgramSlot));
      for (uint8_t i = 0; i < copy.count; ++i) {
        auto& t = copy.targets[i];
        if (t.text_len == word.size() &&
            std::memcmp(t.text, word.data(), word.size()) == 0) {
          const double cur_dee = ReadDecayedDee(t, dst_global_tick);
          const double imp_dee =
              rime::algo::formula_d(0.0, static_cast<double>(dst_global_tick),
                                    static_cast<double>(adjusted_dee),
                                    static_cast<double>(mapped_tick));
          if (std::isfinite(imp_dee) && imp_dee >= cur_dee) {
            t.dee = adjusted_dee;
            t.last_tick = mapped_tick;
          }
          t.commits = std::max<int16_t>(
              t.commits,
              static_cast<int16_t>(std::clamp(commits_i, 0, INT16_MAX)));
          uint8_t clean_flags = static_cast<uint8_t>(flags_u & 0x07u);
          if ((clean_flags & kTargetFlagBlocked) != 0) {
            clean_flags &= static_cast<uint8_t>(~kTargetFlagPinned);
            t.flags &= static_cast<uint8_t>(~kTargetFlagPinned);
          } else if ((clean_flags & kTargetFlagPinned) != 0) {
            t.flags &= static_cast<uint8_t>(~kTargetFlagBlocked);
          }
          t.flags |= clean_flags;
          if (t.manual_delta_q == 0 && delta_q_i != 0) {
            t.manual_delta_q =
                static_cast<int8_t>(std::clamp(delta_q_i, -127, 127));
          }
          EnforceProtectedCap(&copy, static_cast<int>(i));
          WriteSlotUnderLock(dst, copy);
          break;
        }
      }
      break;
    }
  }
  header()->updated_epoch_ms = CurrentEpochMs();
  RebuildGlobalBloom();
  SyncGlobalBloomToHeaderUnderLock();
  return true;
}

uint32_t UserNgramStore::global_tick() const {
  return base_ ? AtomicLoadU32(&header()->global_tick) : 0u;
}

}  // namespace rime::lm
