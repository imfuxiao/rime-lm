#!/usr/bin/env python3
"""Step 7b: Offline evaluation gate on test_spoken.txt directly from exported lm.bin."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np

from build_vocab import fmm_segment
from export_bin import LmBinSimulator


def logsumexp_1d(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate exported lm.bin on test_spoken.txt")
    parser.add_argument("--lm-bin", type=Path, required=True)
    parser.add_argument("--test-txt", type=Path, required=True)
    parser.add_argument(
        "--max-sents",
        type=int,
        default=0,
        help="Optional sentence cap (0 evaluates full test file)",
    )
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument(
        "--enforce-gates",
        action="store_true",
        help="Exit non-zero if production quality gates fail",
    )
    args = parser.parse_args()

    sim = LmBinSimulator(args.lm_bin)
    special_ids = {sim.pad_id, sim.bos_id, sim.eos_id, sim.unk_id, sim.comma_id}
    special_strs = {"<PAD>", "<BOS>", "<EOS>", "<UNK>", "，"}

    sents: List[str] = []
    with args.test_txt.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                sents.append(s)
            if args.max_sents > 0 and len(sents) >= args.max_sents:
                break

    logz_vals: List[float] = []
    n_pred = 0
    hit1 = 0
    hit3 = 0
    hit5 = 0
    total_tokens = 0
    multi_char_tokens = 0
    total_chars = 0
    evaluated_sents = 0

    for sent in sents:
        toks = fmm_segment(sent, sim.trie)
        if not toks:
            continue
        evaluated_sents += 1
        tids = [int(sim.trie[t]) for t in toks]
        total_tokens += len(tids)
        multi_char_tokens += sum(1 for t in toks if t not in special_strs and len(t) >= 2)
        total_chars += len(sent)

        h_fp16 = np.zeros((sim.num_layers, sim.hidden_dim), dtype=np.float16)
        sim.step_token(sim.bos_id, h_fp16)

        for target_id in tids:
            logits = sim.logits_from_h(h_fp16[-1])
            logz_vals.append(logsumexp_1d(logits))

            if target_id not in special_ids:
                masked = logits.copy()
                for sid in special_ids:
                    masked[sid] = -1e9
                top5 = np.argpartition(-masked, 5)[:5]
                top5 = top5[np.argsort(-masked[top5])]
                n_pred += 1
                if target_id == int(top5[0]):
                    hit1 += 1
                if target_id in top5[:3]:
                    hit3 += 1
                if target_id in top5[:5]:
                    hit5 += 1

            sim.step_token(target_id, h_fp16)

    logz_arr = np.asarray(logz_vals, dtype=np.float64) if logz_vals else np.zeros((1,))
    mean_logz = float(np.mean(logz_arr))
    std_logz = float(np.std(logz_arr))
    top1_rate = hit1 / max(1, n_pred)
    top3_rate = hit3 / max(1, n_pred)
    top5_rate = hit5 / max(1, n_pred)
    chars_per_tok = total_chars / max(1, total_tokens)
    seg_word_ratio = multi_char_tokens / max(1, total_tokens)
    avg_words_per_sent = total_tokens / max(1, evaluated_sents)

    report = {
        "lm_bin": str(args.lm_bin),
        "file_bytes": args.lm_bin.stat().st_size,
        "sentences_evaluated": evaluated_sents,
        "predictions_evaluated": n_pred,
        "mean_logZ": mean_logz,
        "abs_mean_logZ": abs(mean_logz),
        "std_logZ": std_logz,
        "top1_hit_rate": top1_rate,
        "top3_hit_rate": top3_rate,
        "top5_hit_rate": top5_rate,
        "avg_chars_per_token": chars_per_tok,
        "segmentation_word_ratio": seg_word_ratio,
        "avg_words_per_sentence": avg_words_per_sent,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        with args.report_json.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    if args.enforce_gates:
        failures: List[str] = []
        if abs(mean_logz) >= 0.08:
            failures.append(f"abs_mean_logZ={abs(mean_logz):.4f} >= 0.08")
        if std_logz >= 0.10:
            failures.append(f"std_logZ={std_logz:.4f} >= 0.10")
        if top5_rate < 0.32:
            failures.append(f"top5_hit_rate={top5_rate:.4f} < 0.32")
        if failures:
            raise SystemExit("Offline evaluation gates FAILED: " + "; ".join(failures))


if __name__ == "__main__":
    main()
