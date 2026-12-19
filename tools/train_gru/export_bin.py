#!/usr/bin/env python3
"""Step 7a: Export 64B-aligned lm.bin (Per-Channel INT8 + IEEE CRC32), run integer sim & export C++ golden vectors."""

from __future__ import annotations

import argparse
import json
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import marisa_trie
import numpy as np
import torch

from build_vocab import fmm_segment
from model import MicroImeGRU

LM_MAGIC = b"RIMELM01"
LM_VERSION = 1
LM_ENDIAN = 0x01020304
FLAG_SELF_NORMALIZED = 1 << 0
FLAG_WEIGHT_TIED = 1 << 1
FLAG_PER_CHANNEL_INT8 = 1 << 2
FLAG_HAS_S2T_TABLE = 1 << 3

HEADER_FMT = "<8sIIIIIIIIQQQQQQQQQQHHHH"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 128


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(buf: bytearray) -> None:
    rem = len(buf) & 63
    if rem:
        buf.extend(b"\x00" * (64 - rem))


def quantize_per_row_int8(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize [R, C] float32 weight matrix into int8 Q[R, C] and float16 scale[R]."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    max_abs = np.max(np.abs(w), axis=-1)
    scale_fp16 = np.where(max_abs < 1e-12, 0.0, np.maximum(max_abs / 127.0, 1e-7)).astype(np.float16)
    scale_f32 = scale_fp16.astype(np.float32)[:, None]
    safe_scale = np.where(scale_f32 > 0.0, scale_f32, 1.0)
    q = np.where(scale_f32 > 0.0, np.clip(np.rint(w / safe_scale), -127.0, 127.0), 0.0).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scale_fp16.view(np.uint16))


def quantize_vector_int8(x: np.ndarray) -> Tuple[np.ndarray, np.float32]:
    x = np.asarray(x, dtype=np.float32)
    max_abs = np.max(np.abs(x))  # keep as np.float32 for bit-exact fdiv parity with C++ & PyTorch
    if float(max_abs) < 1e-12 or not np.isfinite(float(max_abs)):
        return np.zeros(x.shape, dtype=np.int8), np.float32(0.0)
    scale = np.float32(max_abs / np.float32(127.0))
    inv_scale = np.float32(np.float32(127.0) / max_abs)
    q = np.clip(np.rint(x * inv_scale), -127.0, 127.0).astype(np.int8)
    return q, scale


def sigmoid_f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(
        x >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0))),
        np.exp(np.clip(x, -80.0, 80.0)) / (1.0 + np.exp(np.clip(x, -80.0, 80.0))),
    ).astype(np.float32)


class LmBinSimulator:
    """Pure NumPy int8 x int8 -> int32 reader/simulator matching C++ GruModel bit-for-bit."""

    def __init__(self, bin_path: Path) -> None:
        raw = bin_path.read_bytes()
        assert len(raw) >= HEADER_SIZE
        hdr = struct.unpack_from(HEADER_FMT, raw, 0)
        (
            magic, version, endian, flags, file_crc32,
            vocab_size, embed_dim, hidden_dim, num_layers,
            trie_off, trie_sz, stats_off, vocab_off, gru_off,
            proj_off, norm_off, s2t_off, s2t_phrase_off, total_sz,
            s2t_cnt, t2s_cnt, phrase_cnt, _,
        ) = hdr

        assert magic == LM_MAGIC, f"Bad magic: {magic!r}"
        assert version == LM_VERSION
        assert endian == LM_ENDIAN
        assert total_sz == len(raw), f"Size mismatch: {total_sz} != {len(raw)}"
        calc_crc = zlib.crc32(raw[HEADER_SIZE:]) & 0xFFFFFFFF
        assert calc_crc == file_crc32, f"CRC mismatch: {calc_crc:#x} != {file_crc32:#x}"

        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.flags = int(flags)

        # Load embedded marisa trie via closed temp file (Windows-safe).
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".marisa", delete=False) as tf:
                tf.write(raw[trie_off : trie_off + trie_sz])
                tmp_path = Path(tf.name)
            self.trie = marisa_trie.Trie()
            self.trie.load(str(tmp_path))
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        assert len(self.trie) == self.vocab_size
        self.pad_id = int(self.trie["<PAD>"])
        self.bos_id = int(self.trie["<BOS>"])
        self.eos_id = int(self.trie["<EOS>"])
        self.unk_id = int(self.trie["<UNK>"])
        self.comma_id = int(self.trie["，"])

        V, E, H = self.vocab_size, self.embed_dim, self.hidden_dim
        bias_bytes = align64(V * 2)
        self.vocab_bias = np.frombuffer(raw, dtype=np.float16, count=V, offset=stats_off).astype(np.float32)
        self.unigram_logp = np.frombuffer(raw, dtype=np.float16, count=V, offset=stats_off + bias_bytes).astype(np.float32)

        vq_bytes = align64(V * E)
        self.vocab_q = np.frombuffer(raw, dtype=np.int8, count=V * E, offset=vocab_off).reshape(V, E)
        self.vocab_q_f32 = np.ascontiguousarray(self.vocab_q, dtype=np.float32)
        self.vocab_scale = np.frombuffer(raw, dtype=np.float16, count=V, offset=vocab_off + vq_bytes).astype(np.float32)

        self.layers = []
        p = gru_off
        for l in range(self.num_layers):
            in_d = E if l == 0 else H
            out_d = 3 * H
            wih_q = np.frombuffer(raw, dtype=np.int8, count=out_d * in_d, offset=p).reshape(out_d, in_d)
            wih_q_f32 = np.ascontiguousarray(wih_q, dtype=np.float32)
            p += align64(out_d * in_d)
            wih_s = np.frombuffer(raw, dtype=np.float16, count=out_d, offset=p).astype(np.float32)
            p += align64(out_d * 2)
            bih = np.frombuffer(raw, dtype=np.float32, count=out_d, offset=p).copy()
            p += align64(out_d * 4)

            whh_q = np.frombuffer(raw, dtype=np.int8, count=out_d * H, offset=p).reshape(out_d, H)
            whh_q_f32 = np.ascontiguousarray(whh_q, dtype=np.float32)
            p += align64(out_d * H)
            whh_s = np.frombuffer(raw, dtype=np.float16, count=out_d, offset=p).astype(np.float32)
            p += align64(out_d * 2)
            bhh = np.frombuffer(raw, dtype=np.float32, count=out_d, offset=p).copy()
            p += align64(out_d * 4)
            self.layers.append((wih_q, wih_q_f32, wih_s, bih, whh_q, whh_q_f32, whh_s, bhh))

        pq_bytes = align64(E * H)
        self.proj_q = np.frombuffer(raw, dtype=np.int8, count=E * H, offset=proj_off).reshape(E, H)
        self.proj_q_f32 = np.ascontiguousarray(self.proj_q, dtype=np.float32)
        self.proj_scale = np.frombuffer(raw, dtype=np.float16, count=E, offset=proj_off + pq_bytes).astype(np.float32)
        self.rms_w = np.frombuffer(raw, dtype=np.float32, count=E, offset=norm_off).copy()

    def step_token(self, token_id: int, h_fp16: np.ndarray) -> None:
        H = self.hidden_dim
        for l, (_wih_q, wih_q_f32, wih_s, bih, _whh_q, whh_q_f32, whh_s, bhh) in enumerate(self.layers):
            if l == 0:
                x_q = self.vocab_q[token_id]
                x_scale = np.float32(self.vocab_scale[token_id])
            else:
                h0_f32 = h_fp16[0].astype(np.float32)
                x_q, x_scale = quantize_vector_int8(h0_f32)

            # For K <= 256 and int8 in [-127, 127], max |dot| = 4,129,024 < 2^24,
            # so float32 BLAS matvec is bit-exact to int32 accumulation.
            dot_x = wih_q_f32 @ x_q.astype(np.float32)
            gx = dot_x * (wih_s * x_scale) + bih

            h_prev = h_fp16[l].astype(np.float32)
            h_q, h_scale = quantize_vector_int8(h_prev)
            dot_h = whh_q_f32 @ h_q.astype(np.float32)
            gh = dot_h * (whh_s * h_scale) + bhh

            r = sigmoid_f32(gx[:H] + gh[:H])
            z = sigmoid_f32(gx[H : 2 * H] + gh[H : 2 * H])
            n = np.tanh(gx[2 * H :] + r * gh[2 * H :]).astype(np.float32)
            h_new = ((np.float32(1.0) - z) * n + z * h_prev).astype(np.float32)
            h_fp16[l] = h_new.astype(np.float16)

    def logits_from_h(self, h_top_fp16: np.ndarray, return_u_q: bool = False):
        h1_f32 = h_top_fp16.astype(np.float32)
        h1_q, h1_scale = quantize_vector_int8(h1_f32)
        dot_p = self.proj_q_f32 @ h1_q.astype(np.float32)
        proj = dot_p * (self.proj_scale * h1_scale)
        inv_rms = np.float32(1.0 / np.sqrt(float(np.mean(proj * proj)) + 1e-5))
        u = proj * inv_rms * self.rms_w
        u_q, u_scale = quantize_vector_int8(u)
        dot_v = self.vocab_q_f32 @ u_q.astype(np.float32)
        logits = dot_v * (self.vocab_scale * u_scale) + self.vocab_bias
        if return_u_q:
            return logits, u_q, u_scale
        return logits

    def forward_token_ids(self, token_ids: List[int], return_u_q: bool = False):
        h_fp16 = np.zeros((self.num_layers, self.hidden_dim), dtype=np.float16)
        for tid in token_ids:
            self.step_token(tid, h_fp16)
        return self.logits_from_h(h_fp16[-1], return_u_q=return_u_q)


def pack_lm_bin(
    ckpt_path: Path,
    vocab_dir: Path,
    out_bin: Path,
) -> Tuple[MicroImeGRU, dict, float]:
    with (vocab_dir / "vocab_meta.json").open("r", encoding="utf-8") as f:
        vocab_meta = json.load(f)
    V = int(vocab_meta["vocab_size"])
    E, H, L = 128, 256, 2
    unigram_logp = np.load(vocab_dir / "unigram_logp.npy").astype(np.float32)
    unk_id = int(vocab_meta["special_ids"]["unk"])
    unigram_logp[unk_id] = min(float(unigram_logp[unk_id]), -12.5)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = MicroImeGRU(vocab_size=V, embed_dim=E, hidden_dim=H, unigram_logp=unigram_logp)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    kappa = float(ckpt.get("kappa_cohesion", 2.8))

    marisa_bytes = (vocab_dir / "vocab.marisa").read_bytes()
    s2t_npz = np.load(vocab_dir / "s2t_tables.npz")
    s2t_pairs = np.ascontiguousarray(s2t_npz["s2t_pairs"], dtype=np.uint16).reshape(-1, 2)
    t2s_pairs = np.ascontiguousarray(s2t_npz["t2s_pairs"], dtype=np.uint16).reshape(-1, 2)
    s2t_phrases = np.ascontiguousarray(s2t_npz["s2t_phrases"], dtype=np.uint16).reshape(-1, 2, 4)

    buf = bytearray(HEADER_SIZE)

    # 1. Embedded Marisa Trie
    pad64(buf)
    trie_offset = len(buf)
    trie_size = len(marisa_bytes)
    buf.extend(marisa_bytes)

    # 2. Vocab Stats: vocab_bias_fp16[V] + 64B-aligned unigram_logp_fp16[V]
    pad64(buf)
    vocab_stats_offset = len(buf)
    bias_fp16 = model.vocab_bias.detach().numpy().astype(np.float16).view(np.uint16)
    uni_fp16 = unigram_logp.astype(np.float16).view(np.uint16)
    buf.extend(bias_fp16.tobytes())
    pad64(buf)
    buf.extend(uni_fp16.tobytes())

    # 3. Vocab Matrix: int8 Q_vocab[V][E] + 64B-aligned scale_fp16[V]
    pad64(buf)
    vocab_matrix_offset = len(buf)
    q_vocab, s_vocab = quantize_per_row_int8(model.vocab_weight.detach().numpy())
    buf.extend(q_vocab.tobytes())
    pad64(buf)
    buf.extend(s_vocab.tobytes())

    # 4. 2-Layer GRU (W_ih + W_hh per layer)
    pad64(buf)
    gru_layers_offset = len(buf)
    for gru in (model.gru0, model.gru1):
        wih_q, wih_s = quantize_per_row_int8(gru.weight_ih_l0.detach().numpy())
        bih = np.ascontiguousarray(gru.bias_ih_l0.detach().numpy(), dtype=np.float32)
        whh_q, whh_s = quantize_per_row_int8(gru.weight_hh_l0.detach().numpy())
        bhh = np.ascontiguousarray(gru.bias_hh_l0.detach().numpy(), dtype=np.float32)
        for arr in (wih_q, wih_s, bih, whh_q, whh_s, bhh):
            pad64(buf)
            buf.extend(arr.tobytes())

    # 5. proj_out: int8[E][H] + scale_fp16[E]
    pad64(buf)
    proj_out_offset = len(buf)
    q_proj, s_proj = quantize_per_row_int8(model.proj_out.weight.detach().numpy())
    buf.extend(q_proj.tobytes())
    pad64(buf)
    buf.extend(s_proj.tobytes())

    # 6. RMSNorm weight float32[E]
    pad64(buf)
    norm_offset = len(buf)
    rms_w = np.ascontiguousarray(model.rms_norm.weight.detach().numpy(), dtype=np.float32)
    buf.extend(rms_w.tobytes())

    # 7. Embedded S2T / T2S Char Table
    flags = FLAG_SELF_NORMALIZED | FLAG_WEIGHT_TIED | FLAG_PER_CHANNEL_INT8
    s2t_table_offset = 0
    s2t_phrase_offset = 0
    if len(s2t_pairs) > 0 or len(t2s_pairs) > 0:
        flags |= FLAG_HAS_S2T_TABLE
        pad64(buf)
        s2t_table_offset = len(buf)
        buf.extend(s2t_pairs.tobytes())
        pad64(buf)
        buf.extend(t2s_pairs.tobytes())

    if len(s2t_phrases) > 0:
        flags |= FLAG_HAS_S2T_TABLE
        pad64(buf)
        s2t_phrase_offset = len(buf)
        buf.extend(s2t_phrases.tobytes())

    pad64(buf)
    total_file_size = len(buf)
    crc32 = zlib.crc32(memoryview(buf)[HEADER_SIZE:]) & 0xFFFFFFFF

    header = struct.pack(
        HEADER_FMT,
        LM_MAGIC,
        LM_VERSION,
        LM_ENDIAN,
        flags,
        crc32,
        V,
        E,
        H,
        L,
        trie_offset,
        trie_size,
        vocab_stats_offset,
        vocab_matrix_offset,
        gru_layers_offset,
        proj_out_offset,
        norm_offset,
        s2t_table_offset,
        s2t_phrase_offset,
        total_file_size,
        len(s2t_pairs),
        len(t2s_pairs),
        len(s2t_phrases),
        0,
    )
    buf[:HEADER_SIZE] = header

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = out_bin.with_suffix(".bin.tmp")
    tmp_bin.write_bytes(buf)
    tmp_bin.replace(out_bin)
    print(f"[export_bin] wrote {out_bin} ({total_file_size / (1024 * 1024):.3f} MB, crc32={crc32:#010x})")
    return model, vocab_meta, kappa


def verify_and_export_vectors(
    model: MicroImeGRU,
    vocab_meta: dict,
    out_bin: Path,
    out_vectors: Path | None,
    kappa: float,
) -> None:
    sim = LmBinSimulator(out_bin)
    id_to_tok = vocab_meta["id_to_token"]
    special_set = set(vocab_meta["special_ids"].values())

    test_contexts = [
        "",
        "我",
        "今天",
        "今天天气",
        "我们",
        "中国",
        "中文",
        "你好",
        "明天",
        "现在",
        "已经",
        "可以",
        "需要",
        "一起",
        "大家",
        "工作",
        "时间",
        "问题",
        "没有",
        "因为，所以",
    ]

    max_diff = 0.0
    cases = []
    with torch.no_grad():
        for ctx in test_contexts:
            toks = fmm_segment(ctx, sim.trie) if ctx else []
            tids = [sim.bos_id] + [int(sim.trie[t]) for t in toks]
            sim_logits, u_q, u_scale = sim.forward_token_ids(tids, return_u_q=True)

            # Machine-verify exact 0-bit parity between float32 BLAS dot and int32 dot.
            int32_dot = (sim.vocab_q.astype(np.int32) @ u_q.astype(np.int32)).astype(np.float32)
            f32_dot = sim.vocab_q_f32 @ u_q.astype(np.float32)
            int_blas_diff = float(np.max(np.abs(int32_dot - f32_dot)))
            assert int_blas_diff == 0.0, f"int32 vs f32 BLAS dot mismatch: {int_blas_diff}"

            inp = torch.tensor([tids], dtype=torch.long)
            pt_logits = model(inp, qat=True)[0, -1].numpy().astype(np.float32)

            diff = float(np.max(np.abs(sim_logits - pt_logits)))
            if diff > max_diff:
                max_diff = diff

            # Mask special tokens for Top-5 golden vector check.
            masked = sim_logits.copy()
            for sid in special_set:
                masked[sid] = -1e9
            top5_ids = np.argsort(-masked)[:5].tolist()
            top5 = [
                {"id": int(i), "text": id_to_tok[i], "logit": float(sim_logits[i])}
                for i in top5_ids
            ]
            cases.append({"context": ctx, "token_ids": tids, "top5": top5})

    print(f"[export_bin] NumPy int8 sim vs PyTorch QAT max logit diff = {max_diff:.6f}")
    assert max_diff < 5e-3, f"Quantized simulation diff too large: {max_diff:.6f} >= 5e-3"

    if out_vectors is not None:
        out_vectors.parent.mkdir(parents=True, exist_ok=True)
        vec_payload = {
            "vocab_size": sim.vocab_size,
            "special_ids": vocab_meta["special_ids"],
            "kappa_cohesion": kappa,
            "max_py_qat_diff": max_diff,
            "cases": cases,
        }
        with out_vectors.open("w", encoding="utf-8") as f:
            json.dump(vec_payload, f, ensure_ascii=False, indent=2)
        print(f"[export_bin] wrote golden vectors -> {out_vectors}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack lm.bin and export C++ golden test vectors")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--vocab-dir", type=Path, required=True)
    parser.add_argument("--out-bin", type=Path, required=True)
    parser.add_argument("--out-vectors", type=Path, default=None)
    args = parser.parse_args()

    model, vocab_meta, kappa = pack_lm_bin(args.ckpt, args.vocab_dir, args.out_bin)
    verify_and_export_vectors(model, vocab_meta, args.out_bin, args.out_vectors, kappa)


if __name__ == "__main__":
    main()
