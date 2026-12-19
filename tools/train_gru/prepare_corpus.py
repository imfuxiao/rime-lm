#!/usr/bin/env python3
"""Step 1: Corpus cleaning, safety/PII filtering, sentence splitting, and leak-free splits."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Deque, Iterable, Iterator, List, Set

HTML_TAG_RE = re.compile(r"<[^>]+>")
CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PEM_OR_KEY_RE = re.compile(r"-----\s*BEGIN\s+[A-Z0-9 ]+-----", re.IGNORECASE)
LONG_BASE64_RE = re.compile(r"[A-Za-z0-9+/=]{32,}")
PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ID_CARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
BANK_CARD_RE = re.compile(r"(?<!\d)\d{16,19}(?!\d)")
LONG_DIGITS_RE = re.compile(r"\d{5,}")
EMOJI_SPAM_RE = re.compile(r"[\U0001F300-\U0001FAFF]{4,}")
SENT_SPLIT_RE = re.compile(r"[。？！?!；;\n\r]+")

# Conservative default content-safety blacklist for iOS App Store compliance.
DEFAULT_BLACKLIST = {
    "操你妈", "草泥马", "傻逼", "妈逼", "鸡巴", "约炮", "裸聊", "色情",
    "黄片", "毛片", "嫖娼", "卖淫", "赌博", "博彩", "网赌", "冰毒",
    "海洛因", "办假证", "代开发票", "迷药", "枪支弹药",
}


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0xF900 <= cp <= 0xFAFF)


def normalize_text(text: str) -> str:
    # Fullwidth ASCII -> halfwidth ASCII
    chars = []
    for ch in text:
        cp = ord(ch)
        if 0xFF01 <= cp <= 0xFF5E:
            chars.append(chr(cp - 0xFEE0))
        elif cp == 0x3000:
            chars.append(" ")
        else:
            chars.append(ch)
    s = "".join(chars)
    s = CODE_FENCE_RE.sub(" ", s)
    s = HTML_TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = EMAIL_RE.sub(" ", s)
    # Strip lightweight Markdown formatting while preserving strict CJK-ratio filtering.
    s = re.sub(r"(?m)^\s*#{1,6}\s+", "", s)
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = s.replace(",", "，")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", s)
    return s


def has_pii_or_unsafe(line: str, blacklist: Set[str]) -> bool:
    if PEM_OR_KEY_RE.search(line):
        return True
    if LONG_BASE64_RE.search(line):
        return True
    if PHONE_RE.search(line) or ID_CARD_RE.search(line) or BANK_CARD_RE.search(line):
        return True
    if EMOJI_SPAM_RE.search(line):
        return True
    for bad in blacklist:
        if bad and bad in line:
            return True
    return False


def clean_sentence(raw: str) -> str:
    s = LONG_DIGITS_RE.sub("", raw)
    # Keep only CJK characters and intra-sentence Chinese comma.
    kept: List[str] = []
    for ch in s:
        if is_cjk(ch):
            kept.append(ch)
        elif ch == "，":
            if kept and kept[-1] != "，":
                kept.append("，")
    while kept and kept[0] == "，":
        kept.pop(0)
    while kept and kept[-1] == "，":
        kept.pop()
    cleaned = "".join(kept)
    if not cleaned:
        return ""
    cjk_count = sum(1 for ch in cleaned if is_cjk(ch))
    if cjk_count < 3 or cjk_count > 128:
        return ""
    raw_non_space = sum(1 for ch in raw if not ch.isspace())
    if raw_non_space == 0 or (cjk_count / raw_non_space) < 0.70:
        return ""
    return cleaned


def iter_file_lines(fp: Path) -> Iterator[str]:
    with fp.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if fp.suffix.lower() == ".jsonl":
                try:
                    obj = json.loads(line)
                    if isinstance(obj, list):
                        for utt in obj:
                            if isinstance(utt, str):
                                yield utt
                    elif isinstance(obj, dict):
                        for k in ("text", "content", "sentence", "utterance"):
                            if isinstance(obj.get(k), str):
                                yield obj[k]
                                break
                        if isinstance(obj.get("conversation"), list):
                            for utt in obj["conversation"]:
                                if isinstance(utt, str):
                                    yield utt
                except json.JSONDecodeError:
                    continue
            else:
                yield line


def iter_raw_lines(directory: Path) -> Iterable[str]:
    if not directory or not directory.exists():
        return
    files = sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in {".txt", ".jsonl", ".json", ".tsv"}
    )
    if not files:
        return
    # Round-robin across files so alphabetical order never starves sibling datasets.
    queue: Deque[Iterator[str]] = collections.deque(iter_file_lines(fp) for fp in files)
    try:
        while queue:
            it = queue.popleft()
            try:
                yield next(it)
                queue.append(it)
            except StopIteration:
                pass
    finally:
        for it in queue:
            close_fn = getattr(it, "close", None)
            if close_fn is not None:
                close_fn()


def iter_rime_dict_entries(rime_dict_dir: Path | None) -> Iterable[str]:
    if not rime_dict_dir or not rime_dict_dir.exists():
        return
    for fp in sorted(rime_dict_dir.rglob("*")):
        if not fp.is_file():
            continue
        if not (fp.name.endswith(".dict.yaml") or fp.name == "essay.txt"):
            continue
        in_body = fp.name == "essay.txt"
        with fp.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if not in_body:
                    if s == "...":
                        in_body = True
                    continue
                word = s.split("\t")[0].strip()
                if word and all(is_cjk(c) for c in word):
                    yield word


def load_rime_anchor_phrases(rime_dict_dir: Path | None) -> Set[str]:
    anchors: Set[str] = set()
    for word in iter_rime_dict_entries(rime_dict_dir):
        if 2 <= len(word) <= 4:
            anchors.add(word)
    return anchors


def extract_sentences(directory: Path | None, blacklist: Set[str], max_bytes: int) -> List[str]:
    if not directory or not directory.exists():
        return []
    out: List[str] = []
    acc_bytes = 0
    for raw_line in iter_raw_lines(directory):
        if has_pii_or_unsafe(raw_line, blacklist):
            continue
        norm = normalize_text(raw_line)
        for seg in SENT_SPLIT_RE.split(norm):
            seg = seg.strip()
            if not seg or has_pii_or_unsafe(seg, blacklist):
                continue
            cleaned = clean_sentence(seg)
            if cleaned and not has_pii_or_unsafe(cleaned, blacklist):
                out.append(cleaned)
                acc_bytes += len(cleaned.encode("utf-8")) + 1
                if acc_bytes >= max_bytes:
                    return out
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare cleaned Chinese corpus splits for MicroImeGRU")
    parser.add_argument("--spoken-dir", type=Path, default=None)
    parser.add_argument("--written-dir", type=Path, default=None)
    parser.add_argument("--rime-dict-dir", type=Path, default=None)
    parser.add_argument("--blacklist-file", type=Path, default=None)
    parser.add_argument("--max-mb", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    blacklist = set(DEFAULT_BLACKLIST)
    if args.blacklist_file and args.blacklist_file.exists():
        with args.blacklist_file.open("r", encoding="utf-8") as f:
            for line in f:
                w = line.strip()
                if w and not w.startswith("#"):
                    blacklist.add(w)

    target_bytes = int(max(0.05, args.max_mb) * 1024 * 1024)
    # Over-collect slightly before dedup and 50/35/15 mixture sampling.
    spoken_raw = extract_sentences(args.spoken_dir, blacklist, int(target_bytes * 1.2))
    written_raw = extract_sentences(args.written_dir, blacklist, int(target_bytes * 1.0))

    # Deduplicate by 64-bit normalized hash across all sources.
    seen: Set[bytes] = set()

    def dedup(items: List[str]) -> List[str]:
        res: List[str] = []
        for s in items:
            h = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
            if h not in seen:
                seen.add(h)
                res.append(s)
        return res

    spoken = dedup(spoken_raw)
    written = dedup(written_raw)
    if not spoken and not written:
        raise SystemExit("Error: no valid sentences found in --spoken-dir or --written-dir")

    anchors = load_rime_anchor_phrases(args.rime_dict_dir)
    anchored: List[str] = []
    if anchors:
        for s in spoken + written:
            hit = False
            for length in (2, 3, 4):
                for i in range(0, max(0, len(s) - length + 1)):
                    if s[i : i + length] in anchors:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                anchored.append(s)

    rng.shuffle(spoken)
    rng.shuffle(written)
    rng.shuffle(anchored)

    def take_by_bytes(pool: List[str], budget: int) -> List[str]:
        if not pool or budget <= 0:
            return []
        res: List[str] = []
        used = 0
        for s in pool:
            b = len(s.encode("utf-8")) + 1
            res.append(s)
            used += b
            if used >= budget:
                break
        return res

    # Mix 50% spoken + 35% written + 15% Rime-anchored life sentences.
    spoken_budget = int(target_bytes * 0.50)
    written_budget = int(target_bytes * 0.35)
    anchor_budget = int(target_bytes * 0.15)

    chosen_spoken = take_by_bytes(spoken, spoken_budget if written else target_bytes)
    chosen_written = take_by_bytes(written, written_budget if spoken else target_bytes)
    chosen_anchor = take_by_bytes(anchored, anchor_budget)

    # Keep test_spoken strictly from spoken pool (or combined if spoken empty) and disjoint from train/val.
    spoken_pool = chosen_spoken if chosen_spoken else chosen_written
    n_total = len(chosen_spoken) + len(chosen_written)
    n_test = min(max(20, int(n_total * 0.005)), max(1, len(spoken_pool) // 5))
    test_spoken = spoken_pool[:n_test]
    test_set = set(test_spoken)

    remaining = [s for s in (chosen_spoken[n_test:] + chosen_written) if s not in test_set]
    # Add anchored re-weighted sentences only to training pool (never leak into val/test).
    rng.shuffle(remaining)
    n_val = min(max(20, int(len(remaining) * 0.005)), max(1, len(remaining) // 5))
    val_sents = remaining[:n_val]
    val_set = set(val_sents)
    train_sents = remaining[n_val:] + [s for s in chosen_anchor if s not in test_set and s not in val_set]
    rng.shuffle(train_sents)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("train.txt", train_sents), ("val.txt", val_sents), ("test_spoken.txt", test_spoken)):
        out_path = args.out_dir / name
        with out_path.open("w", encoding="utf-8") as f:
            for s in data:
                f.write(s + "\n")

    print(
        f"[prepare_corpus] train={len(train_sents)} val={len(val_sents)} "
        f"test_spoken={len(test_spoken)} anchors={len(anchors)} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
