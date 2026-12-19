#!/usr/bin/env python3
"""Step 4~6: Train Transformer teacher, MicroImeGRU student (online Top-32 KD + SN), and INT8 QAT."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import TokenShardDataset, make_collate_fn
from model import MicroImeGRU, TransformerTeacher


def select_device(explicit: Optional[str]) -> torch.device:
    if explicit:
        return torch.device(explicit)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_student_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int,
    sn_lambda: float,
    teacher_logits: Optional[torch.Tensor] = None,
    kd_alpha: float = 0.0,
    kd_temp: float = 2.0,
    kd_topk: int = 32,
) -> tuple[torch.Tensor, float, float]:
    B, T, V = logits.shape
    mask = targets != pad_id
    flat_logits = logits.reshape(-1, V)
    flat_targets = targets.reshape(-1)
    flat_mask = mask.reshape(-1)

    ce_loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=pad_id)

    valid_logits = flat_logits[flat_mask].float()
    if valid_logits.numel() > 0:
        logz = torch.logsumexp(valid_logits, dim=-1)
        sn_loss = (logz * logz).mean()
        mean_abs_logz = float(logz.abs().mean().item())
    else:
        sn_loss = torch.zeros((), device=logits.device)
        mean_abs_logz = 0.0

    if teacher_logits is not None and kd_alpha > 0.0 and valid_logits.numel() > 0:
        valid_t = teacher_logits.reshape(-1, V)[flat_mask].float()
        k = min(kd_topk, V)
        t_vals, t_idx = torch.topk(valid_t, k=k, dim=-1)
        t_probs = F.softmax(t_vals / kd_temp, dim=-1)
        full_s_log_probs = F.log_softmax(valid_logits / kd_temp, dim=-1)
        s_log_probs = torch.gather(full_s_log_probs, dim=-1, index=t_idx)
        kd_loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (kd_temp * kd_temp)
        total = (1.0 - kd_alpha) * ce_loss + kd_alpha * kd_loss + sn_lambda * sn_loss
    else:
        total = ce_loss + sn_lambda * sn_loss

    return total, float(ce_loss.item()), mean_abs_logz


@torch.no_grad()
def evaluate_ce(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    pad_id: int,
    is_student: bool,
    qat: bool,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in val_loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x, qat=qat) if is_student else model(x)
        V = logits.size(-1)
        mask = y != pad_id
        n = int(mask.sum().item())
        if n == 0:
            continue
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), ignore_index=pad_id, reduction="sum")
        total_loss += float(loss.item())
        total_tokens += n
    model.train()
    return total_loss / max(1, total_tokens)


@torch.no_grad()
def calibrate_kappa_cohesion(
    model: MicroImeGRU,
    val_loader: DataLoader,
    vocab_meta: dict,
    unigram_logp: np.ndarray,
    device: torch.device,
) -> float:
    """Estimate median per-tail-char cohesion offset kappa_cohesion on validation multi-char words."""
    model.eval()
    id_to_tok = vocab_meta["id_to_token"]
    tok_to_id = {t: i for i, t in enumerate(id_to_tok)}
    sp = vocab_meta["special_ids"]
    special_set = set(sp.values())
    unk_id = int(sp["unk"])

    residuals = []
    for x, y in val_loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x, qat=True).float()
        B, T = y.shape
        for b in range(B):
            for t in range(T):
                tid = int(y[b, t].item())
                if tid in special_set:
                    continue
                word = id_to_tok[tid]
                if len(word) < 2:
                    continue
                c0_id = tok_to_id.get(word[0], unk_id)
                if c0_id == unk_id:
                    continue
                word_lp = float(logits[b, t, tid].item())
                c0_lp = float(logits[b, t, c0_id].item())
                tail_uni = sum(float(unigram_logp[tok_to_id.get(ch, unk_id)]) for ch in word[1:])
                per_char_res = (word_lp - c0_lp - tail_uni) / (len(word) - 1)
                if math.isfinite(per_char_res):
                    residuals.append(per_char_res)
        if len(residuals) >= 4000:
            break

    if not residuals:
        return 2.8
    kappa = float(np.median(np.asarray(residuals, dtype=np.float64)))
    return float(np.clip(kappa, 0.5, 6.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MicroImeGRU teacher / student / QAT")
    parser.add_argument("--stage", choices=["teacher", "student", "qat"], required=True)
    parser.add_argument("--vocab-dir", type=Path, required=True)
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--no-teacher", action="store_true")
    parser.add_argument("--teacher-ckpt", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--kd-alpha", type=float, default=0.5)
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--kd-topk", type=int, default=32)
    parser.add_argument("--sn-lambda", type=float, default=0.2)
    parser.add_argument("--word-dropout", type=float, default=0.12)
    parser.add_argument("--prefix-trunc", type=float, default=0.20)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional cap for rapid Spike runs")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    print(f"[train] stage={args.stage} device={device}")

    with (args.vocab_dir / "vocab_meta.json").open("r", encoding="utf-8") as f:
        vocab_meta = json.load(f)
    vocab_size = int(vocab_meta["vocab_size"])
    pad_id = int(vocab_meta["special_ids"]["pad"])
    unigram_logp = np.load(args.vocab_dir / "unigram_logp.npy")

    train_ds = TokenShardDataset(
        args.shard_dir,
        "train",
        vocab_meta,
        word_dropout=args.word_dropout,
        prefix_trunc=args.prefix_trunc,
        augment=True,
    )
    val_ds = TokenShardDataset(
        args.shard_dir,
        "val",
        vocab_meta,
        word_dropout=0.0,
        prefix_trunc=0.0,
        augment=False,
    )
    collate = make_collate_fn(pad_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = max(1, int(math.ceil(args.epochs * steps_per_epoch)))
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)

    default_lr = {"teacher": 6e-4, "student": 1e-3, "qat": 1e-4}[args.stage]
    lr = args.lr if args.lr is not None else default_lr

    teacher: Optional[TransformerTeacher] = None
    if args.stage == "teacher":
        model: torch.nn.Module = TransformerTeacher(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
        ).to(device)
    else:
        model = MicroImeGRU(
            vocab_size=vocab_size,
            embed_dim=128,
            hidden_dim=256,
            unigram_logp=unigram_logp,
        ).to(device)
        if args.resume and args.resume.exists():
            ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["state_dict"])
            print(f"[train] resumed student weights from {args.resume}")

        if not args.no_teacher and args.teacher_ckpt and args.teacher_ckpt.exists():
            t_ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True)
            t_cfg = t_ckpt.get("config", {})
            teacher = TransformerTeacher(
                vocab_size=vocab_size,
                d_model=int(t_cfg.get("d_model", args.d_model)),
                n_layers=int(t_cfg.get("n_layers", args.n_layers)),
                n_heads=int(t_cfg.get("n_heads", args.n_heads)),
            ).to(device)
            teacher.load_state_dict(t_ckpt["state_dict"])
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            print(f"[train] loaded frozen online teacher from {args.teacher_ckpt}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    warmup_steps = min(1000 if args.stage != "teacher" else 2000, max(1, total_steps // 10))
    min_lr_ratio = 0.05 if args.stage != "qat" else 0.1

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_bf16 = args.bf16 and (device.type in {"cuda", "cpu"})
    is_qat = args.stage == "qat"
    kd_alpha = 0.0 if (args.no_teacher or teacher is None) else args.kd_alpha

    global_step = 0
    best_val_ce = float("inf")
    best_state_dict = None
    is_student = args.stage != "teacher"
    model.train()
    while global_step < total_steps:
        for x, y in train_loader:
            if global_step >= total_steps:
                break
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)

            if args.stage == "teacher":
                if use_bf16:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        logits = model(x)
                        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), ignore_index=pad_id)
                else:
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), ignore_index=pad_id)
                ce_val = float(loss.item())
                abs_logz = 0.0
            else:
                t_logits = None
                if teacher is not None and kd_alpha > 0.0:
                    with torch.no_grad():
                        if use_bf16:
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                                t_logits = teacher(x)
                        else:
                            t_logits = teacher(x)

                if use_bf16 and not is_qat:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        logits = model(x, qat=False)
                        loss, ce_val, abs_logz = compute_student_loss(
                            logits, y, pad_id, args.sn_lambda, t_logits, kd_alpha, args.kd_temp, args.kd_topk
                        )
                else:
                    logits = model(x, qat=is_qat)
                    loss, ce_val, abs_logz = compute_student_loss(
                        logits, y, pad_id, args.sn_lambda, t_logits, kd_alpha, args.kd_temp, args.kd_topk
                    )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            if global_step == 1 or global_step % max(1, total_steps // 5) == 0 or global_step == total_steps:
                print(
                    f"[train:{args.stage}] step={global_step}/{total_steps} "
                    f"loss={loss.item():.4f} ce={ce_val:.4f} |logZ|={abs_logz:.4f}"
                )

            if global_step % steps_per_epoch == 0 or global_step == total_steps:
                cur_val_ce = evaluate_ce(
                    model, val_loader, device, pad_id, is_student=is_student, qat=is_qat
                )
                print(
                    f"[train:{args.stage}] eval@step={global_step} "
                    f"val_ce={cur_val_ce:.4f} val_ppl={math.exp(min(20.0, cur_val_ce)):.2f}"
                )
                if cur_val_ce < best_val_ce:
                    best_val_ce = cur_val_ce
                    best_state_dict = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    val_ce = best_val_ce if math.isfinite(best_val_ce) else evaluate_ce(
        model, val_loader, device, pad_id, is_student=is_student, qat=is_qat
    )
    print(f"[train:{args.stage}] best val_ce={val_ce:.4f} val_ppl={math.exp(min(20.0, val_ce)):.2f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "teacher":
        out_ckpt = args.out_dir / "teacher.pt"
        payload = {
            "stage": "teacher",
            "config": {
                "vocab_size": vocab_size,
                "d_model": args.d_model,
                "n_layers": args.n_layers,
                "n_heads": args.n_heads,
            },
            "val_ce": val_ce,
            "state_dict": model.state_dict(),
        }
    elif args.stage == "student":
        out_ckpt = args.out_dir / "student_fp32.pt"
        payload = {
            "stage": "student",
            "config": {"vocab_size": vocab_size, "embed_dim": 128, "hidden_dim": 256, "num_layers": 2},
            "val_ce": val_ce,
            "state_dict": model.state_dict(),
        }
    else:
        kappa = calibrate_kappa_cohesion(model, val_loader, vocab_meta, unigram_logp, device)
        print(f"[train:qat] calibrated kappa_cohesion={kappa:.4f}")
        out_ckpt = args.out_dir / "student_qat.pt"
        payload = {
            "stage": "qat",
            "config": {"vocab_size": vocab_size, "embed_dim": 128, "hidden_dim": 256, "num_layers": 2},
            "val_ce": val_ce,
            "kappa_cohesion": kappa,
            "state_dict": model.state_dict(),
        }

    torch.save(payload, out_ckpt)
    print(f"[train] saved -> {out_ckpt}")


if __name__ == "__main__":
    main()
