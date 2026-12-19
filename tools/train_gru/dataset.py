#!/usr/bin/env python3
"""Step 3: Pre-tokenized uint16 binary shards & dynamic augmentation DataLoader."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import marisa_trie
import numpy as np
import torch
from torch.utils.data import Dataset

from build_vocab import fmm_segment


def encode_corpus_to_shard(
    txt_path: Path,
    trie: marisa_trie.Trie,
    out_tokens: Path,
    out_offsets: Path,
) -> int:
    tokens_list: List[int] = []
    offsets: List[int] = [0]
    with txt_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            ids = [int(trie[tok]) for tok in fmm_segment(s, trie)]
            if not ids:
                continue
            tokens_list.extend(ids)
            offsets.append(len(tokens_list))

    np.asarray(tokens_list, dtype=np.uint16).tofile(out_tokens)
    np.asarray(offsets, dtype=np.uint64).tofile(out_offsets)
    return len(offsets) - 1


class TokenShardDataset(Dataset):
    """Streaming uint16 shard dataset with 12% Word-to-Char Dropout & 20% Prefix Truncation."""

    def __init__(
        self,
        shard_dir: Path,
        split: str,
        vocab_meta: dict,
        max_seq_len: int = 64,
        word_dropout: float = 0.12,
        prefix_trunc: float = 0.20,
        augment: bool = True,
    ) -> None:
        self.tokens = np.memmap(shard_dir / f"{split}_tokens.bin", dtype=np.uint16, mode="r")
        self.offsets = np.memmap(shard_dir / f"{split}_offsets.bin", dtype=np.uint64, mode="r")
        self.num_sents = max(0, len(self.offsets) - 1)
        self.max_seq_len = max_seq_len
        self.word_dropout = word_dropout if augment else 0.0
        self.prefix_trunc = prefix_trunc if augment else 0.0

        sp = vocab_meta["special_ids"]
        self.pad_id = int(sp["pad"])
        self.bos_id = int(sp["bos"])
        self.eos_id = int(sp["eos"])
        self.unk_id = int(sp["unk"])
        self.id_to_token: List[str] = vocab_meta["id_to_token"]
        tok_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.id_to_token)}

        self.word_to_char_ids: Dict[int, List[int]] = {}
        special_set = set(sp.values())
        for tid, tok in enumerate(self.id_to_token):
            if tid in special_set or len(tok) <= 1:
                continue
            cids = [tok_to_id.get(ch, self.unk_id) for ch in tok]
            self.word_to_char_ids[tid] = cids

    def __len__(self) -> int:
        return self.num_sents

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        if idx < 0:
            return [], []
        start = int(self.offsets[idx])
        end = int(self.offsets[idx + 1])
        raw = self.tokens[start:end].tolist()

        if self.word_dropout > 0.0:
            seq: List[int] = []
            for tid in raw:
                if tid in self.word_to_char_ids and random.random() < self.word_dropout:
                    seq.extend(self.word_to_char_ids[tid])
                else:
                    seq.append(tid)
        else:
            seq = raw

        # 20% intra-sentence prefix truncation aligning Poet's 2-word Line::context() window.
        if self.prefix_trunc > 0.0 and len(seq) >= 4 and random.random() < self.prefix_trunc:
            k = random.randint(1, len(seq) - 2)
            seq = seq[k:]

        # Bound length to max_seq_len including <BOS> and <EOS>.
        seq = seq[: self.max_seq_len - 2]
        full = [self.bos_id] + seq + [self.eos_id]
        return full[:-1], full[1:]


def make_collate_fn(pad_id: int, b_to_t: Optional[Dict[int, int]] = None):
    def collate(batch: List[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor]:
        if b_to_t is not None and len(batch) in b_to_t:
            target_t = int(b_to_t[len(batch)])
        else:
            target_t = max(1, max((len(x) for x, _ in batch), default=1))
        x_tensor = torch.full((len(batch), target_t), pad_id, dtype=torch.long)
        y_tensor = torch.full((len(batch), target_t), pad_id, dtype=torch.long)
        for i, (xs, ys) in enumerate(batch):
            if not xs:
                continue
            L = min(len(xs), target_t)
            x_tensor[i, :L] = torch.tensor(xs[:L], dtype=torch.long)
            y_tensor[i, :L] = torch.tensor(ys[:L], dtype=torch.long)
        return x_tensor, y_tensor

    return collate


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-tokenize train/val corpora into uint16 shards")
    parser.add_argument("--vocab-dir", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    trie = marisa_trie.Trie()
    trie.load(str(args.vocab_dir / "vocab.marisa"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        src = args.corpus_dir / f"{split}.txt"
        if not src.exists():
            continue
        n = encode_corpus_to_shard(
            src,
            trie,
            args.out_dir / f"{split}_tokens.bin",
            args.out_dir / f"{split}_offsets.bin",
        )
        print(f"[dataset] encoded {split}: {n} sentences -> {args.out_dir}")


if __name__ == "__main__":
    main()
