#!/usr/bin/env python3
"""Step 2: Build 16,384 Marisa vocabulary (key_id-ordered), unigram_logp, and embedded S2T/T2S tables."""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
from typing import Dict, List, Set, Tuple

import marisa_trie
import numpy as np

from prepare_corpus import DEFAULT_BLACKLIST, is_cjk, iter_rime_dict_entries

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "，"]

# Core high-frequency one-to-many s2t disambiguation overrides guaranteed priority.
CORE_S2T_PHRASES = [
    "头发", "出发", "后面", "皇后", "吃面", "里面", "干净", "干活",
    "发现", "发展", "发生", "发动", "发表", "发挥", "发布", "发送",
    "面条", "面包", "面对", "面积", "面临", "面试", "表面", "方面",
    "以后", "然后", "最后", "后来", "后果", "后悔", "背后", "前后",
    "干嘛", "干什么", "工作干", "饼干", "烘干", "干燥", "干涉", "干扰",
    "公里", "这里", "那里", "哪里", "心里", "家里", "手里", "眼里",
    "皇后", "天后", "太后", "王后", "理发", "白发", "长发", "短发",
    "发烧", "发财", "发芽", "发型", "发夹", "发展", "出发", "批发",
    "复杂", "复习", "回复", "恢复", "重复", "往复", "反反复复", "答复",
    "云彩", "白云", "乌云", "风云", "云南", "云计算", "人云亦云",
    "钟表", "时钟", "闹钟", "分钟", "秒钟", "钟头", "一点钟", "一见钟情",
    "台风", "台湾", "台北", "舞台", "阳台", "平台", "后台", "前台",
    "松鼠", "轻松", "放松", "松树", "松散", "宽松", "松手",
    "准时", "准备", "标准", "准确", "批准", "水准", "瞄准",
    "出丑", "丑陋", "小丑", "丑闻", "丑时",
    "谷物", "山谷", "稻谷", "硅谷", "五谷", "河谷",
    "联系", "关系", "系统", "系列", "系数", "系鞋带", "中文系",
    "只有", "只是", "只要", "只能", "一只", "船只", "只身",
    "划船", "计划", "规划", "划算", "划分", "策划",
    "斗争", "战斗", "奋斗", "北斗", "烟斗", "漏斗",
    "萝卜", "占卜", "前景", "办法", "法律", "方法", "做法", "想法",
    "纪录", "记录", "纪念", "世纪", "年纪", "纪律",
    "板凳", "老板", "木板", "黑板", "地板", "平板",
]


def load_rime_whitelist(rime_dict_dir: Path | None) -> Tuple[List[str], Set[str]]:
    single_chars: List[str] = []
    seen_chars: Set[str] = set()
    multi_words: Set[str] = set()
    for word in iter_rime_dict_entries(rime_dict_dir):
        if len(word) == 1:
            if word not in seen_chars:
                seen_chars.add(word)
                single_chars.append(word)
        elif 2 <= len(word) <= 4:
            multi_words.add(word)
    return single_chars, multi_words


def fmm_segment(text: str, trie: marisa_trie.Trie) -> List[str]:
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        rem = text[i : min(n, i + 8)]
        prefixes = trie.prefixes(rem)
        if prefixes:
            best = max(prefixes, key=len)
            out.append(best)
            i += len(best)
        else:
            out.append("<UNK>")
            i += 1
    return out


def parse_opencc_char_file(path: Path) -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    if not path.exists():
        return mapping
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "\t" not in s:
                continue
            src, dst_all = s.split("\t", 1)
            dst = dst_all.split(" ")[0].strip()
            if len(src) != 1 or len(dst) != 1:
                continue
            sc, dc = ord(src), ord(dst)
            if sc <= 0xFFFF and dc <= 0xFFFF and sc != dc:
                mapping[sc] = dc
    return mapping


def load_opencc_s2t_phrase_keys(opencc_dir: Path | None) -> Set[str]:
    keys: Set[str] = set()
    if not opencc_dir or not opencc_dir.exists():
        return keys
    path = opencc_dir / "STPhrases.txt"
    if not path.exists():
        return keys
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "\t" not in s:
                continue
            src = s.split("\t", 1)[0]
            if 2 <= len(src) <= 4 and all(ord(c) <= 0xFFFF for c in src):
                keys.add(src)
    return keys


def parse_opencc_s2t_phrases(
    path: Path,
    s2t_char_map: Dict[int, int],
    phrase_counts: collections.Counter,
    max_phrases: int = 160,
) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 2, 4), dtype=np.uint16)

    candidates: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "\t" not in s:
                continue
            src, dst_all = s.split("\t", 1)
            dst = dst_all.split(" ")[0].strip()
            if not (2 <= len(src) <= 4) or len(src) != len(dst):
                continue
            if not all(ord(c) <= 0xFFFF for c in src) or not all(ord(c) <= 0xFFFF for c in dst):
                continue
            char_fallback = "".join(chr(s2t_char_map.get(ord(c), ord(c))) for c in src)
            if dst != char_fallback:
                candidates[src] = dst

    core_set = set(CORE_S2T_PHRASES)
    scored: List[Tuple[int, int, str, str]] = []
    for src, dst in candidates.items():
        prio = 1 if src in core_set else 0
        freq = int(phrase_counts.get(src, 0))
        scored.append((prio, freq, src, dst))
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    selected = scored[:max_phrases]

    rows: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []
    for _, _, src, dst in selected:
        sk = tuple(ord(src[i]) if i < len(src) else 0 for i in range(4))
        dk = tuple(ord(dst[i]) if i < len(dst) else 0 for i in range(4))
        rows.append((sk, dk))
    rows.sort(key=lambda r: r[0])

    arr = np.zeros((len(rows), 2, 4), dtype=np.uint16)
    for idx, (sk, dk) in enumerate(rows):
        arr[idx, 0, :] = sk
        arr[idx, 1, :] = dk
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Marisa key_id-aligned vocab and S2T/T2S tables")
    parser.add_argument("--train-txt", type=Path, required=True)
    parser.add_argument("--rime-dict-dir", type=Path, default=None)
    parser.add_argument("--opencc-dir", type=Path, default=None)
    parser.add_argument("--blacklist-file", type=Path, default=None)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.vocab_size < 16 or args.vocab_size > 16384:
        raise SystemExit("Error: --vocab-size must be in [16, 16384]")

    blacklist = set(DEFAULT_BLACKLIST)
    if args.blacklist_file and args.blacklist_file.exists():
        with args.blacklist_file.open("r", encoding="utf-8") as f:
            for line in f:
                w = line.strip()
                if w and not w.startswith("#"):
                    blacklist.add(w)

    dict_chars, dict_words = load_rime_whitelist(args.rime_dict_dir)
    opencc_src_keys = load_opencc_s2t_phrase_keys(args.opencc_dir)
    tracked_ngrams: Set[str] | None = (dict_words | opencc_src_keys) if dict_words else None

    char_counts: collections.Counter = collections.Counter()
    ngram_counts: collections.Counter = collections.Counter()

    with args.train_txt.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            for seg in s.split("，"):
                if not seg:
                    continue
                for ch in seg:
                    if is_cjk(ch):
                        char_counts[ch] += 1
                n = len(seg)
                if tracked_ngrams is not None:
                    for length in (2, 3, 4):
                        if n < length:
                            break
                        for i in range(0, n - length + 1):
                            sub = seg[i : i + length]
                            if sub in tracked_ngrams:
                                ngram_counts[sub] += 1
                else:
                    for length in (2, 3, 4):
                        if n < length:
                            break
                        for i in range(0, n - length + 1):
                            sub = seg[i : i + length]
                            if all(is_cjk(c) for c in sub):
                                ngram_counts[sub] += 1

    tokens: List[str] = list(SPECIAL_TOKENS)
    token_set: Set[str] = set(tokens)

    # 1. Single CJK characters (up to 6600, prioritizing corpus frequency then Rime dict chars).
    max_single_budget = min(6600, max(16, int(args.vocab_size * 0.42)))
    single_added = 0
    for ch, _ in char_counts.most_common():
        if single_added >= max_single_budget or len(tokens) >= args.vocab_size:
            break
        if ch not in token_set:
            tokens.append(ch)
            token_set.add(ch)
            single_added += 1
    for ch in dict_chars:
        if single_added >= max_single_budget or len(tokens) >= args.vocab_size:
            break
        if ch not in token_set:
            tokens.append(ch)
            token_set.add(ch)
            single_added += 1

    # 2. Multi-char words intersected with Rime whitelist (or corpus n-grams if no whitelist).
    def is_safe_word(w: str) -> bool:
        for bad in blacklist:
            if bad and bad in w:
                return False
        return True

    if dict_words:
        # Strictly enforce Rime dictionary whitelist for multi-char words.
        ranked_multi = [
            (cnt, w) for w, cnt in ngram_counts.items()
            if w in dict_words and w not in token_set and is_safe_word(w)
        ]
        ranked_multi.sort(key=lambda x: (-x[0], x[1]))
        for _, w in ranked_multi:
            if len(tokens) >= args.vocab_size:
                break
            tokens.append(w)
            token_set.add(w)

        # Deterministic fill from remaining Rime whitelist words if slots remain.
        for w in sorted(dict_words):
            if len(tokens) >= args.vocab_size:
                break
            if w not in token_set and is_safe_word(w):
                tokens.append(w)
                token_set.add(w)
    else:
        # Fallback when no Rime dictionary whitelist is provided: corpus n-grams (freq >= 2).
        for w, cnt in ngram_counts.most_common():
            if len(tokens) >= args.vocab_size:
                break
            if cnt < 2 or w in token_set or not is_safe_word(w):
                continue
            tokens.append(w)
            token_set.add(w)

    # Final fallback: CJK Unified Ideographs so vocab reaches exact vocab_size.
    for cp in range(0x4E00, 0x9FFF + 1):
        if len(tokens) >= args.vocab_size:
            break
        ch = chr(cp)
        if ch not in token_set:
            tokens.append(ch)
            token_set.add(ch)

    assert len(tokens) == args.vocab_size, f"Expected {args.vocab_size}, got {len(tokens)}"

    # Build Marisa trie and align EVERY index directly to post-build trie[token] key_id!
    trie = marisa_trie.Trie(tokens)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    marisa_path = args.out_dir / "vocab.marisa"
    trie.save(str(marisa_path))

    id_to_token = [""] * args.vocab_size
    for tok in tokens:
        kid = int(trie[tok])
        id_to_token[kid] = tok

    special_ids = {
        "pad": int(trie["<PAD>"]),
        "bos": int(trie["<BOS>"]),
        "eos": int(trie["<EOS>"]),
        "unk": int(trie["<UNK>"]),
        "comma": int(trie["，"]),
    }

    # Second-pass FMM over train.txt to compute unigram_logp[0..V-1].
    counts = np.ones((args.vocab_size,), dtype=np.float64)
    with args.train_txt.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            for tok in fmm_segment(s, trie):
                counts[int(trie[tok])] += 1.0
    total = float(counts.sum())
    unigram_logp = np.log(counts / total).astype(np.float32)
    # Clamp <UNK> <= -12.5 to prevent corpus noise from inflating OOV words.
    unk_id = special_ids["unk"]
    unigram_logp[unk_id] = min(float(unigram_logp[unk_id]), -12.5)
    np.save(args.out_dir / "unigram_logp.npy", unigram_logp)

    meta = {
        "vocab_size": args.vocab_size,
        "special_ids": special_ids,
        "id_to_token": id_to_token,
    }
    with (args.out_dir / "vocab_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    # Extract embedded asymmetric BMP S2T/T2S char tables + Top-160 2..4-char s2t overrides.
    s2t_map: Dict[int, int] = {}
    t2s_map: Dict[int, int] = {}
    s2t_phrases = np.zeros((0, 2, 4), dtype=np.uint16)
    if args.opencc_dir and args.opencc_dir.exists():
        s2t_map = parse_opencc_char_file(args.opencc_dir / "STCharacters.txt")
        t2s_map = parse_opencc_char_file(args.opencc_dir / "TSCharacters.txt")
        s2t_phrases = parse_opencc_s2t_phrases(
            args.opencc_dir / "STPhrases.txt", s2t_map, ngram_counts, max_phrases=160
        )

    s2t_pairs = np.array(sorted(s2t_map.items()), dtype=np.uint16).reshape(-1, 2)
    t2s_pairs = np.array(sorted(t2s_map.items()), dtype=np.uint16).reshape(-1, 2)
    np.savez(
        args.out_dir / "s2t_tables.npz",
        s2t_pairs=s2t_pairs,
        t2s_pairs=t2s_pairs,
        s2t_phrases=s2t_phrases,
    )

    print(
        f"[build_vocab] V={args.vocab_size} special_ids={special_ids} "
        f"s2t_pairs={len(s2t_pairs)} t2s_pairs={len(t2s_pairs)} "
        f"s2t_phrases={len(s2t_phrases)} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
