#!/usr/bin/env python3
"""Step 0: Fetch permissive-licensed (MIT / Apache-2.0 / CC-BY-4.0) Chinese corpora and local dicts."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional

import pyarrow.parquet as pq

MS_BASE = "https://www.modelscope.cn/datasets"
GH_THU = "https://github.com/thu-coai"

APPROVED_WANXIANG_DICTS = [
    "zi.dict.yaml",
    "jichu.dict.yaml",
    "duoyin.dict.yaml",
    "diming.dict.yaml",
    "mingren.dict.yaml",
]

APPROVED_OPENCC_FILES = [
    "STCharacters.txt",
    "TSCharacters.txt",
    "STPhrases.txt",
]

CJK_SPACE_RE = re.compile(
    r"(?<=[\u3400-\u9fff\uf900-\ufaff，。？！；：、])\s+(?=[\u3400-\u9fff\uf900-\ufaff，。？！；：、])"
)
CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)


def count_cjk(text: str) -> int:
    n = 0
    for ch in text:
        cp = ord(ch)
        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0xF900 <= cp <= 0xFAFF):
            n += 1
    return n


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def download_file(
    url: str,
    dst: Path,
    max_bytes: Optional[int] = None,
    retries: int = 5,
    timeout: int = 120,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        if max_bytes is None or dst.stat().st_size >= int(max_bytes * 0.95):
            print(f"[fetch] cached: {dst.name} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")
            return dst

    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, retries + 1):
        if tmp.exists() and tmp.stat().st_size == 0:
            tmp.unlink()
        cmd = [
            "curl",
            "-fsSL",
            "--connect-timeout",
            "20",
            "--max-time",
            str(max(timeout, 300)),
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "-A",
            "Mozilla/5.0 (rime-lm-trainer/1.0)",
        ]
        if max_bytes is not None:
            cmd.extend(["-r", f"0-{max_bytes - 1}"])
            if tmp.exists():
                tmp.unlink()
        elif tmp.exists() and tmp.stat().st_size > 0:
            cmd.extend(["-C", "-"])
        cmd.extend(["-o", str(tmp), url])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            if max_bytes is not None and tmp.stat().st_size > max_bytes:
                with tmp.open("r+b") as f:
                    f.truncate(max_bytes)
            tmp.replace(dst)
            print(f"[fetch] downloaded: {dst.name} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")
            return dst
        if tmp.exists():
            tmp.unlink()
        err_msg = (proc.stderr or "").strip().splitlines()[-1:] or [f"rc={proc.returncode}"]
        print(f"[fetch] attempt {attempt}/{retries} failed for {dst.name}: {err_msg[0]}")
        if attempt == retries:
            raise RuntimeError(f"Failed to download {url}: {proc.stderr}")
        time.sleep(min(15, 2 * attempt))
    return dst


def iter_chat_strings(obj) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k in ("content", "value", "text", "utterance", "message", "output", "response", "instruction", "prompt"):
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                yield v
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from iter_chat_strings(item)


def iter_parquet_texts(parquet_path: Path, preferred_cols: List[str]) -> Iterable[str]:
    pf = pq.ParquetFile(parquet_path)
    cols = pf.schema_arrow.names
    selected = [c for c in preferred_cols if c in cols]
    if not selected:
        selected = cols
    for batch in pf.iter_batches(batch_size=2048, columns=selected):
        for col in selected:
            py_col = batch.column(col).to_pylist()
            for val in py_col:
                for txt in iter_chat_strings(val):
                    cleaned = CODE_FENCE_RE.sub("\n", txt)
                    for line in cleaned.splitlines():
                        line = line.strip()
                        if len(line) >= 3 and count_cjk(line) >= 3:
                            yield line


def write_capped_lines(lines: Iterable[str], out_path: Path, max_mb: float) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_bytes = int(max_mb * 1024 * 1024)
    written_lines = 0
    written_bytes = 0
    tmp = out_path.with_suffix(".txt.part")
    with tmp.open("w", encoding="utf-8") as f:
        for line in lines:
            s = line.replace("\r", " ").replace("\n", " ").strip()
            if not s:
                continue
            b = len(s.encode("utf-8")) + 1
            f.write(s + "\n")
            written_lines += 1
            written_bytes += b
            if written_bytes >= max_bytes:
                break
    tmp.replace(out_path)
    print(f"[fetch] wrote {out_path.name}: {written_lines} lines ({written_bytes / (1024 * 1024):.2f} MB)")
    return written_lines, written_bytes


def extract_crosswoz_turns(data) -> Iterable[str]:
    if isinstance(data, dict):
        if "messages" in data and isinstance(data["messages"], list):
            for msg in data["messages"]:
                if isinstance(msg, dict):
                    txt = msg.get("content") or msg.get("utterance") or msg.get("text")
                    if isinstance(txt, str) and count_cjk(txt) >= 3:
                        yield txt
                elif isinstance(msg, (list, tuple)) and len(msg) >= 2 and isinstance(msg[1], str):
                    if count_cjk(msg[1]) >= 3:
                        yield msg[1]
            return
        if "turns" in data and isinstance(data["turns"], list):
            for turn in data["turns"]:
                if isinstance(turn, dict):
                    txt = turn.get("utterance") or turn.get("content") or turn.get("text")
                    if isinstance(txt, str) and count_cjk(txt) >= 3:
                        yield txt
            return
        for k, v in data.items():
            if k in {"goal", "user_state", "user_state_init", "sys_state", "dialog_act", "metadata", "domains"}:
                continue
            yield from extract_crosswoz_turns(v)
    elif isinstance(data, list):
        for item in data:
            yield from extract_crosswoz_turns(item)


def iter_crosswoz_zips(zip_paths: List[Path]) -> Iterable[str]:
    for zip_path in zip_paths:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for name in sorted(zf.namelist()):
                if name.endswith("/") or "__MACOSX" in name:
                    continue
                raw = zf.read(name)
                if name.endswith(".json.zip") or name.endswith(".zip"):
                    with zipfile.ZipFile(io.BytesIO(raw), "r") as inner:
                        for iname in sorted(inner.namelist()):
                            if iname.endswith(".json"):
                                data = json.loads(inner.read(iname).decode("utf-8", errors="ignore"))
                                yield from extract_crosswoz_turns(data)
                elif name.endswith(".json"):
                    data = json.loads(raw.decode("utf-8", errors="ignore"))
                    yield from extract_crosswoz_turns(data)


def iter_kdconv_json(json_paths: List[Path]) -> Iterable[str]:
    for jp in json_paths:
        data = json.loads(jp.read_text(encoding="utf-8", errors="ignore"))
        if not isinstance(data, list):
            continue
        for dlg in data:
            if not isinstance(dlg, dict):
                continue
            for msg in dlg.get("messages", []):
                if isinstance(msg, dict) and isinstance(msg.get("message"), str):
                    s = msg["message"].strip()
                    if count_cjk(s) >= 3:
                        yield s


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch permissive-licensed corpora and local dicts")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--wanxiang-dicts-dir",
        type=Path,
        default=Path("/Users/morse/Documents/github.com/imfuxiao/wanxiang-mini/dicts"),
    )
    parser.add_argument(
        "--opencc-dir",
        type=Path,
        default=Path("/Users/morse/Documents/github.com/imfuxiao/librime/deps/opencc/data/dictionary"),
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    cache_dir = out_dir / "_cache"
    spoken_dir = out_dir / "spoken"
    written_dir = out_dir / "written"
    rime_dir = out_dir / "rime_dicts"
    opencc_dir = out_dir / "opencc"
    for d in (cache_dir, spoken_dir, written_dir, rime_dir, opencc_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Local CC-BY-4.0 wanxiang Chinese dictionaries (5 approved core files only).
    for fname in APPROVED_WANXIANG_DICTS:
        src = args.wanxiang_dicts_dir / fname
        if not src.exists():
            raise SystemExit(f"Missing required wanxiang dict: {src}")
        link_or_copy(src, rime_dir / fname)
    print(f"[fetch] linked {len(APPROVED_WANXIANG_DICTS)} wanxiang dicts -> {rime_dir}")

    # 2. Local Apache-2.0 OpenCC plain-text tables.
    for fname in APPROVED_OPENCC_FILES:
        src = args.opencc_dir / fname
        if not src.exists():
            raise SystemExit(f"Missing required OpenCC file: {src}")
        link_or_copy(src, opencc_dir / fname)
    print(f"[fetch] linked {len(APPROVED_OPENCC_FILES)} OpenCC tables -> {opencc_dir}")

    # 3. Spoken corpora (Apache-2.0 via ModelScope CDN & official thu-coai GitHub).
    smoltalk_spoken = [
        ("everyday.parquet", "01_smoltalk_everyday.txt", 35.0),
        ("advice-seeking.parquet", "02_smoltalk_advice.txt", 35.0),
        ("planning.parquet", "03_smoltalk_planning.txt", 35.0),
        ("role-playing.parquet", "04_smoltalk_dialogue.txt", 35.0),
    ]
    for pq_name, out_name, cap_mb in smoltalk_spoken:
        pq_file = download_file(
            f"{MS_BASE}/opencsg/smoltalk-chinese/resolve/master/{pq_name}",
            cache_dir / f"smoltalk_{pq_name}",
        )
        write_capped_lines(
            iter_parquet_texts(pq_file, ["messages", "conversations", "content", "text"]),
            spoken_dir / out_name,
            max_mb=cap_mb,
        )

    crosswoz_zips = [
        download_file(
            f"{GH_THU}/CrossWOZ/raw/master/data/crosswoz/{split}.json.zip",
            cache_dir / f"crosswoz_{split}.json.zip",
        )
        for split in ("train", "val")
    ]
    write_capped_lines(iter_crosswoz_zips(crosswoz_zips), spoken_dir / "05_crosswoz.txt", max_mb=25.0)

    kdconv_paths: List[Path] = []
    for domain in ("travel", "film", "music"):
        for split in ("train", "dev"):
            p = download_file(
                f"{GH_THU}/KdConv/raw/master/data/{domain}/{split}.json",
                cache_dir / f"kdconv_{domain}_{split}.json",
            )
            kdconv_paths.append(p)
    write_capped_lines(iter_kdconv_json(kdconv_paths), spoken_dir / "06_kdconv.txt", max_mb=25.0)

    # 4. Written corpora (Apache-2.0 via ModelScope CDN).
    fineweb_files: List[Path] = []
    for idx in range(10):
        shard = f"00000{idx}.parquet"
        p = download_file(
            f"{MS_BASE}/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/master/4_5/{shard}",
            cache_dir / f"fineweb_4_5_{shard}",
        )
        fineweb_files.append(p)

    def iter_all_fineweb() -> Iterable[str]:
        for fp in fineweb_files:
            yield from iter_parquet_texts(fp, ["text", "content"])

    write_capped_lines(iter_all_fineweb(), written_dir / "01_fineweb_edu_zh.txt", max_mb=90.0)

    smoltalk_written_files: List[Path] = []
    for pq_name in ("information-seeking.parquet", "summary.parquet"):
        smoltalk_written_files.append(
            download_file(
                f"{MS_BASE}/opencsg/smoltalk-chinese/resolve/master/{pq_name}",
                cache_dir / f"smoltalk_{pq_name}",
            )
        )

    def iter_smoltalk_written() -> Iterable[str]:
        for fp in smoltalk_written_files:
            yield from iter_parquet_texts(fp, ["messages", "conversations", "content", "text"])

    write_capped_lines(iter_smoltalk_written(), written_dir / "02_smoltalk_written.txt", max_mb=40.0)
    print(f"[fetch] ALL corpus sources ready under {out_dir}")


if __name__ == "__main__":
    main()
