"""Download and prepare public TB Chest X-ray datasets (NLM Montgomery & optional Shenzhen).

Primary source:
- Montgomery County CXR Set (U.S. National Library of Medicine / NIH)
  Public archive mirror: https://www.kaggle.com/api/v1/datasets/download/raddar/tuberculosis-chest-xrays-montgomery
  GitHub fallback mirror: https://github.com/EgoEquusFebrianto/notmine_MontgomerySet/archive/refs/heads/main.zip

Optional Shenzhen Hospital CXR Set (--include-shenzhen):
- https://www.kaggle.com/api/v1/datasets/download/raddar/tuberculosis-chest-xrays-shenzhen

Original NLM publication & citation:
  Jaeger S, et al. "Two public chest X-ray datasets for computer-aided screening of
  pulmonary diseases." Quant Imaging Med Surg. 2014;4(6):475-477.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Tuple

from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = MODEL_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST_PATH = DATA_DIR / "dataset_manifest.json"

MONTGOMERY_SOURCES = [
    (
        "kaggle_montgomery",
        "https://www.kaggle.com/api/v1/datasets/download/raddar/tuberculosis-chest-xrays-montgomery",
    ),
    (
        "github_montgomery",
        "https://github.com/EgoEquusFebrianto/notmine_MontgomerySet/archive/refs/heads/main.zip",
    ),
]

SHENZHEN_SOURCES = [
    (
        "kaggle_shenzhen",
        "https://www.kaggle.com/api/v1/datasets/download/raddar/tuberculosis-chest-xrays-shenzhen",
    ),
]


def _download_file(url: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000_000:
        print(f"[{label}] Reusing existing archive: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    tmp_dest = dest.with_suffix(".zip.part")
    print(f"[{label}] Downloading from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "tb-detection-dataset-downloader/1.0"})
    t0 = time.time()
    downloaded = 0
    last_print = 0.0

    with urllib.request.urlopen(req, timeout=60) as resp:
        total_hdr = resp.headers.get("Content-Length")
        total_bytes = int(total_hdr) if total_hdr and total_hdr.isdigit() else None
        with open(tmp_dest, "wb") as out:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if now - last_print >= 5.0:
                    elapsed = max(0.1, now - t0)
                    speed_kb = (downloaded / 1024.0) / elapsed
                    if total_bytes:
                        pct = 100.0 * downloaded / total_bytes
                        print(
                            f"[{label}] {downloaded/1e6:.1f} / {total_bytes/1e6:.1f} MB "
                            f"({pct:.1f}%) @ {speed_kb:.0f} KB/s",
                            flush=True,
                        )
                    else:
                        print(
                            f"[{label}] {downloaded/1e6:.1f} MB @ {speed_kb:.0f} KB/s",
                            flush=True,
                        )
                    last_print = now

    tmp_dest.replace(dest)
    elapsed = max(0.1, time.time() - t0)
    print(f"[{label}] Completed {dest.stat().st_size / 1e6:.1f} MB in {elapsed:.1f}s")


def _infer_label_from_path(img_path: Path) -> str | None:
    """Infer 'Normal' or 'TB' from NLM Montgomery/Shenzhen filenames or folder names."""
    stem = img_path.stem
    parts = [p.lower() for p in img_path.parts]
    if any("mask" in p for p in parts):
        return None
    if stem.endswith("_0"):
        return "Normal"
    if stem.endswith("_1"):
        return "TB"
    if "normal" in parts:
        return "Normal"
    if "tb" in parts or "tuberculosis" in parts:
        return "TB"
    return None


def _extract_and_resize(
    zip_path: Path,
    extract_dir: Path,
    out_dir: Path,
    resize_to: int = 384,
) -> Tuple[int, int]:
    """Extract CXR images from zip and save resized RGB PNGs into Normal/ and TB/."""
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    print(f"Extracting {zip_path.name} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    normal_dir = out_dir / "Normal"
    tb_dir = out_dir / "TB"
    normal_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    n_normal = 0
    n_tb = 0
    candidates: List[Path] = [
        p
        for p in extract_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]

    for img_path in sorted(candidates):
        label = _infer_label_from_path(img_path)
        if label is None:
            continue
        target_folder = tb_dir if label == "TB" else normal_dir
        out_path = target_folder / f"{img_path.stem}.png"
        try:
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                im.thumbnail((resize_to, resize_to), Image.Resampling.BILINEAR)
                im.save(out_path, format="PNG", optimize=True)
            if label == "TB":
                n_tb += 1
            else:
                n_normal += 1
        except Exception as exc:
            print(f"Skipping unreadable image {img_path.name}: {exc}")

    shutil.rmtree(extract_dir, ignore_errors=True)
    return n_normal, n_tb


def download_and_prepare(include_shenzhen: bool = False, keep_zip: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if PROCESSED_DIR.exists():
        existing_normal = list((PROCESSED_DIR / "Normal").glob("*.png")) if (PROCESSED_DIR / "Normal").exists() else []
        existing_tb = list((PROCESSED_DIR / "TB").glob("*.png")) if (PROCESSED_DIR / "TB").exists() else []
        if len(existing_normal) >= 50 and len(existing_tb) >= 40 and not include_shenzhen:
            print(
                f"Processed dataset already present: {len(existing_normal)} Normal, "
                f"{len(existing_tb)} TB in {PROCESSED_DIR}"
            )
            return

    used_sources = []
    total_normal = 0
    total_tb = 0

    # 1. Montgomery County CXR Set
    mont_zip = RAW_DIR / "montgomery_cxr.zip"
    mont_ok = False
    for name, url in MONTGOMERY_SOURCES:
        try:
            _download_file(url, mont_zip, name)
            n_norm, n_tb = _extract_and_resize(mont_zip, RAW_DIR / "mont_tmp", PROCESSED_DIR)
            total_normal += n_norm
            total_tb += n_tb
            used_sources.append({"dataset": "Montgomery County CXR Set (NLM)", "mirror": name, "url": url})
            mont_ok = True
            if not keep_zip and mont_zip.exists():
                mont_zip.unlink()
            break
        except Exception as exc:
            print(f"[{name}] Download/extract failed: {exc}")

    if not mont_ok:
        raise RuntimeError(
            "Failed to download Montgomery County CXR Set automatically. "
            "Please download NLM-MontgomeryCXRSet.zip manually from "
            "https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip "
            f"or Kaggle (raddar/tuberculosis-chest-xrays-montgomery) into {mont_zip}."
        )

    # 2. Optional Shenzhen Hospital CXR Set
    if include_shenzhen:
        shen_zip = RAW_DIR / "shenzhen_cxr.zip"
        for name, url in SHENZHEN_SOURCES:
            try:
                _download_file(url, shen_zip, name)
                n_norm, n_tb = _extract_and_resize(shen_zip, RAW_DIR / "shen_tmp", PROCESSED_DIR)
                total_normal += n_norm
                total_tb += n_tb
                used_sources.append({"dataset": "Shenzhen Hospital CXR Set (NLM)", "mirror": name, "url": url})
                if not keep_zip and shen_zip.exists():
                    shen_zip.unlink()
                break
            except Exception as exc:
                print(f"[{name}] Optional Shenzhen download failed: {exc}")

    manifest = {
        "sources": used_sources,
        "citation": (
            "Jaeger S, Candemir S, Antani S, Wang YX, Lu PX, Thoma G. "
            "Two public chest X-ray datasets for computer-aided screening of pulmonary diseases. "
            "Quant Imaging Med Surg. 2014;4(6):475-477."
        ),
        "counts": {
            "Normal": total_normal,
            "TB": total_tb,
            "Total": total_normal + total_tb,
        },
        "processed_dir": str(PROCESSED_DIR),
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Dataset ready! Normal={total_normal}, TB={total_tb}, Total={total_normal + total_tb}")
    print(f"Manifest written to {MANIFEST_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download public NLM TB Chest X-ray dataset.")
    parser.add_argument(
        "--include-shenzhen",
        action="store_true",
        help="Also download the 3.5 GB Shenzhen Hospital CXR Set.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep raw downloaded zip archives after extracting resized PNGs.",
    )
    args = parser.parse_args()
    try:
        download_and_prepare(include_shenzhen=args.include_shenzhen, keep_zip=args.keep_zip)
    except Exception as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)
