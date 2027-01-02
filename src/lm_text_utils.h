// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM_TEXT_UTILS_H_
#define RIME_LM_TEXT_UTILS_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace rime::lm {

inline bool DecodeNextUtf8(std::string_view s, size_t* pos, uint32_t* cp) {
  if (!pos || *pos >= s.size())
    return false;
  const size_t i = *pos;
  const uint8_t b0 = static_cast<uint8_t>(s[i]);
  if (b0 < 0x80u) {
    *cp = b0;
    *pos = i + 1;
    return true;
  }
  if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
    if ((b1 & 0xC0u) == 0x80u) {
      const uint32_t val = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
      if (val >= 0x80u) {
        *cp = val;
        *pos = i + 2;
        return true;
      }
    }
  } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
    const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
      const uint32_t val =
          ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
      if (val >= 0x800u && !(val >= 0xD800u && val <= 0xDFFFu)) {
        *cp = val;
        *pos = i + 3;
        return true;
      }
    }
  } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
    const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
    const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u &&
        (b3 & 0xC0u) == 0x80u) {
      const uint32_t val = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                           ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
      if (val >= 0x10000u && val <= 0x10FFFFu) {
        *cp = val;
        *pos = i + 4;
        return true;
      }
    }
  }
  // Invalid byte: consume 1 byte and emit replacement codepoint.
  *cp = 0xFFFDu;
  *pos = i + 1;
  return true;
}

inline size_t EncodeUtf8ToBuffer(uint32_t cp, char* out, size_t out_cap) {
  if (cp < 0x80u) {
    if (out_cap < 1)
      return 0;
    out[0] = static_cast<char>(cp);
    return 1;
  }
  if (cp < 0x800u) {
    if (out_cap < 2)
      return 0;
    out[0] = static_cast<char>(0xC0u | (cp >> 6));
    out[1] = static_cast<char>(0x80u | (cp & 0x3Fu));
    return 2;
  }
  if (cp < 0x10000u) {
    if (out_cap < 3)
      return 0;
    out[0] = static_cast<char>(0xE0u | (cp >> 12));
    out[1] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
    out[2] = static_cast<char>(0x80u | (cp & 0x3Fu));
    return 3;
  }
  if (cp <= 0x10FFFFu) {
    if (out_cap < 4)
      return 0;
    out[0] = static_cast<char>(0xF0u | (cp >> 18));
    out[1] = static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
    out[3] = static_cast<char>(0x80u | (cp & 0x3Fu));
    return 4;
  }
  return 0;
}

inline void EncodeUtf8(uint32_t cp, std::string* out) {
  char buf[4];
  const size_t n = EncodeUtf8ToBuffer(cp, buf, sizeof(buf));
  if (n > 0) {
    out->append(buf, n);
  }
}

inline bool IsCjkCodepoint(uint32_t cp) {
  return (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
         (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x20000u && cp <= 0x323AFu);
}

inline size_t CountUtf8Codepoints(std::string_view s) {
  size_t pos = 0;
  size_t n = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(s, &pos, &cp)) {
    ++n;
  }
  return n;
}

inline std::string_view SliceUtf8ViewByCodepoints(std::string_view s,
                                                  size_t start_cp,
                                                  size_t count_cp) {
  if (count_cp == 0 || s.empty())
    return {};
  size_t pos = 0;
  size_t idx = 0;
  size_t byte_begin = s.size();
  size_t byte_end = s.size();
  uint32_t cp = 0;
  while (pos < s.size()) {
    if (idx == start_cp)
      byte_begin = pos;
    if (idx == start_cp + count_cp) {
      byte_end = pos;
      break;
    }
    DecodeNextUtf8(s, &pos, &cp);
    ++idx;
  }
  if (idx == start_cp)
    byte_begin = pos;
  if (byte_begin >= s.size())
    return {};
  return s.substr(byte_begin, byte_end - byte_begin);
}

inline std::string SliceUtf8ByCodepoints(std::string_view s,
                                         size_t start_cp,
                                         size_t count_cp) {
  return std::string(SliceUtf8ViewByCodepoints(s, start_cp, count_cp));
}

inline bool HasCjkCharacter(std::string_view s) {
  if (s.size() >= 3u) {
    const uint8_t b0 = static_cast<uint8_t>(s[0]);
    if (b0 >= 0xE5u && b0 <= 0xE9u &&
        (static_cast<uint8_t>(s[1]) & 0xC0u) == 0x80u &&
        (static_cast<uint8_t>(s[2]) & 0xC0u) == 0x80u) {
      return true;
    }
  }
  size_t pos = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(s, &pos, &cp)) {
    if (IsCjkCodepoint(cp))
      return true;
  }
  return false;
}

inline bool IsValidChineseTargetWord(std::string_view s,
                                     size_t min_chars = 1,
                                     size_t max_chars = 7,
                                     size_t max_bytes = 23) {
  if (s.empty() || s.size() > max_bytes)
    return false;
  size_t pos = 0;
  size_t count = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(s, &pos, &cp)) {
    if (!IsCjkCodepoint(cp))
      return false;
    ++count;
    if (count > max_chars)
      return false;
  }
  return count >= min_chars && count <= max_chars;
}

inline bool IsSentenceBoundaryCodepoint(uint32_t cp) {
  return cp == 0x3002u /* 。 */ || cp == 0xFF1Fu /* ？ */ ||
         cp == 0xFF01u /* ！ */ || cp == '\n' || cp == '\r' || cp == '?' ||
         cp == '!';
}

inline bool HasTrailingSentenceBoundary(std::string_view raw_utf8) {
  size_t pos = 0;
  uint32_t cp = 0;
  uint32_t last_non_space = 0;
  bool found = false;
  while (DecodeNextUtf8(raw_utf8, &pos, &cp)) {
    if (cp == ' ' || cp == '\t' || cp == 0x3000u || cp == 0x00A0u) {
      continue;
    }
    last_non_space = cp;
    found = true;
  }
  return found && IsSentenceBoundaryCodepoint(last_non_space);
}

// Zero-allocation clause cleaner: keeps active clause after last sentence
// boundary, retains only CJK characters and fullwidth Chinese comma (，),
// never converts ASCII ',' to '，', strips leading commas, and bounds tail
// length via a fixed 64-codepoint stack ring buffer.
inline std::string_view CleanContextTailToBuffer(std::string_view raw_utf8,
                                                 char* out_buf,
                                                 size_t out_cap,
                                                 size_t max_chars = 32) {
  if (raw_utf8.empty() || !out_buf || out_cap == 0 || max_chars == 0) {
    return {};
  }
  size_t pos = 0;
  size_t clause_start = 0;
  uint32_t cp = 0;
  while (DecodeNextUtf8(raw_utf8, &pos, &cp)) {
    if (IsSentenceBoundaryCodepoint(cp)) {
      clause_start = pos;
    }
  }
  std::string_view clause = raw_utf8.substr(clause_start);
  std::array<uint32_t, 64> ring{};
  const size_t cap = std::min<size_t>(max_chars, ring.size());
  size_t write_pos = 0;
  size_t total = 0;
  pos = 0;
  while (DecodeNextUtf8(clause, &pos, &cp)) {
    if (IsCjkCodepoint(cp)) {
      ring[write_pos] = cp;
      write_pos = (write_pos + 1) % cap;
      ++total;
    } else if (cp == 0xFF0Cu /* ， */) {
      if (total > 0 && ring[(write_pos + cap - 1) % cap] != 0xFF0Cu) {
        ring[write_pos] = 0xFF0Cu;
        write_pos = (write_pos + 1) % cap;
        ++total;
      }
    }
  }
  if (total == 0)
    return {};
  size_t kept = std::min<size_t>(total, cap);
  size_t read_pos = (total > cap) ? write_pos : 0;
  while (kept > 0 && ring[read_pos] == 0xFF0Cu) {
    read_pos = (read_pos + 1) % cap;
    --kept;
  }
  if (kept == 0)
    return {};
  size_t out_len = 0;
  for (size_t i = 0; i < kept; ++i) {
    const uint32_t c = ring[(read_pos + i) % cap];
    const size_t n =
        EncodeUtf8ToBuffer(c, out_buf + out_len, out_cap - out_len);
    if (n == 0)
      break;
    out_len += n;
  }
  return std::string_view(out_buf, out_len);
}

inline std::string CleanContextTail(std::string_view raw_utf8,
                                    size_t max_chars = 32) {
  char buf[256];
  return std::string(
      CleanContextTailToBuffer(raw_utf8, buf, sizeof(buf), max_chars));
}

struct CjkSuffixViews {
  std::string_view
      s[3];  // s[0]=S1 (1 char), s[1]=S2 (2 chars), s[2]=S3 (3 chars)
  uint8_t max_order = 0;
};

// Zero-allocation extraction of trailing contiguous CJK suffixes S1..S3
// (each < 36 bytes). Returned string_views alias `cleaned_utf8`.
inline CjkSuffixViews ExtractCjkSuffixViews1To3(std::string_view cleaned_utf8) {
  CjkSuffixViews res;
  if (cleaned_utf8.empty())
    return res;
  std::array<size_t, 4> run_starts{};
  size_t run_len = 0;
  size_t pos = 0;
  uint32_t cp = 0;
  while (pos < cleaned_utf8.size()) {
    const size_t start = pos;
    DecodeNextUtf8(cleaned_utf8, &pos, &cp);
    if (IsCjkCodepoint(cp)) {
      if (run_len < 3) {
        run_starts[run_len++] = start;
      } else {
        run_starts[0] = run_starts[1];
        run_starts[1] = run_starts[2];
        run_starts[2] = start;
      }
    } else {
      run_len = 0;
    }
  }
  for (size_t k = 1; k <= run_len; ++k) {
    const size_t byte_start = run_starts[run_len - k];
    std::string_view sub = cleaned_utf8.substr(byte_start);
    if (sub.size() < 36) {
      res.s[k - 1] = sub;
      res.max_order = static_cast<uint8_t>(k);
    }
  }
  return res;
}

}  // namespace rime::lm

#endif  // RIME_LM_TEXT_UTILS_H_
