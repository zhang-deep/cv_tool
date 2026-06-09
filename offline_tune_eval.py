#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
offline_tune_eval.py

离线调参评估脚本（最小侵入版）：
- 不修改 marker_detector.py
- 支持两种数据源：
  1) --csv all_abnormal.csv （读取 URL 列，可按异常类型过滤）
  2) --image-dir ./images （本地图片目录）
- 网格搜索输出：
  - tuning_runs.csv
  - best_config.json
  - topk_configs.json
  - best_failures.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import cv2
import numpy as np

import marker_detector as md

CORNER_NAMES = ("TL", "TR", "BR", "BL")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# -----------------------------
# 参数结构
# -----------------------------
@dataclass(frozen=True)
class TunableConfig:
    min_area_ratio: float = 0.000008
    max_area_ratio: float = 0.0025
    solidity_min: float = 0.42
    vertex_min: int = 3
    vertex_max: int = 6
    margin_ratio: float = 0.22
    morph_open_iter: int = 1
    morph_kernel: int = 3
    clarity_threshold: float = 25.0


# -----------------------------
# 数据加载
# -----------------------------
def load_sources_from_csv(
    csv_path: Path,
    url_col: str = "URL",
    abnormal_type_col: str = "异常类型",
    include_types: list[str] | None = None,
    max_records: int | None = None,
    first_page_only: bool = True,
) -> list[str]:
    include_set = {x.strip() for x in include_types or [] if x.strip()}
    sources: list[str] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV 缺少表头: {csv_path}")
        if url_col not in reader.fieldnames:
            raise ValueError(f"CSV 中不存在列: {url_col}")

        for row in reader:
            if include_set:
                t = (row.get(abnormal_type_col) or "").strip()
                if t not in include_set:
                    continue

            raw = (row.get(url_col) or "").strip()
            if not raw:
                continue

            parts = [x.strip() for x in raw.split(",") if x.strip()]
            if not parts:
                continue

            if first_page_only:
                sources.append(parts[0])
            else:
                sources.extend(parts)

            if max_records is not None and len(sources) >= max_records:
                break

    return sources


def load_sources_from_dir(image_dir: Path, recursive: bool = True, max_records: int | None = None) -> list[str]:
    if not image_dir.exists():
        raise ValueError(f"目录不存在: {image_dir}")

    pattern = "**/*" if recursive else "*"
    files = [p for p in image_dir.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    files = sorted(files)

    if max_records is not None:
        files = files[:max_records]

    return [str(p) for p in files]


# -----------------------------
# 可调版检测逻辑（不改主文件）
# -----------------------------
def collect_candidates_tunable(gray: np.ndarray, cfg: TunableConfig) -> list[dict[str, Any]]:
    h, w = gray.shape[:2]
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    k = max(1, int(cfg.morph_kernel))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    if cfg.morph_open_iter > 0:
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=int(cfg.morph_open_iter))

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = w * h * cfg.min_area_ratio
    max_area = w * h * cfg.max_area_ratio

    candidates: list[dict[str, Any]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 5 or bh < 5:
            continue
        if md._is_scanner_frame(x, y, bw, bh, area, w, h):
            continue

        peri = cv2.arcLength(contour, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(contour, 0.12 * peri, True)
        vc = len(approx)
        if vc < cfg.vertex_min or vc > cfg.vertex_max:
            continue

        rect_area = bw * bh
        solidity = (area / rect_area) if rect_area else 0.0
        if solidity < cfg.solidity_min:
            continue

        m = cv2.moments(contour)
        if m["m00"]:
            cx = m["m10"] / m["m00"]
            cy = m["m01"] / m["m00"]
        else:
            cx = x + bw / 2.0
            cy = y + bh / 2.0

        shape = "triangle" if vc == 3 else "rectangle"
        candidates.append(
            {
                "center": {"x": round(float(cx), 2), "y": round(float(cy), 2)},
                "bbox": {"x": int(x), "y": int(y), "width": int(bw), "height": int(bh)},
                "area": round(float(area), 2),
                "solidity": round(float(solidity), 3),
                "vertex_count": int(vc),
                "shape": shape,
            }
        )

    return candidates


def detect_tunable(image: np.ndarray, cfg: TunableConfig) -> dict[str, Any]:
    if image is None or image.size == 0:
        raise ValueError("空图像")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    clarity = md._laplacian_clarity(gray)

    candidates = collect_candidates_tunable(gray, cfg)
    corners: dict[str, dict[str, Any] | None] = {}
    markers: list[dict[str, Any]] = []

    for corner in CORNER_NAMES:
        picked = md._pick_corner_marker(
            candidates,
            corner,
            width=w,
            height=h,
            margin_ratio=cfg.margin_ratio,
        )
        corners[corner] = picked
        if picked is not None:
            markers.append(picked)

    found_count = len(markers)
    result: dict[str, Any] = {
        "success": found_count >= 3,
        "found_count": found_count,
        "expected_count": 4,
        "image_size": {"width": int(w), "height": int(h)},
        "clarity_score": round(float(clarity), 2),
        "is_clear_enough": clarity >= cfg.clarity_threshold,
        "markers": markers,
        "corners": corners,
        "all_candidates_count": len(candidates),
    }
    if clarity < cfg.clarity_threshold:
        result["warning"] = (
            f"图像清晰度偏低 (clarity_score={clarity:.1f} < {cfg.clarity_threshold})，"
            "定位结果仅供参考。"
        )
    return result


# -----------------------------
# 评估与打分（无真值代理指标）
# -----------------------------
def evaluate_config(cfg: TunableConfig, sources: list[str]) -> dict[str, Any]:
    total = 0
    hit4 = 0
    hit3p = 0
    mean_found_list: list[float] = []
    cand_counts: list[int] = []
    corner_hit_counts = {c: 0 for c in CORNER_NAMES}
    clarity_low_cnt = 0
    failures: list[dict[str, Any]] = []

    for src in sources:
        try:
            img = md.load_image(src)
            det = detect_tunable(img, cfg)
        except Exception as exc:
            failures.append({"source": src, "reason": f"exception: {exc}"})
            continue

        total += 1
        found = int(det.get("found_count", 0))
        mean_found_list.append(found)
        cand_counts.append(int(det.get("all_candidates_count", 0)))

        if found >= 3:
            hit3p += 1
        if found == 4:
            hit4 += 1

        if not bool(det.get("is_clear_enough", False)):
            clarity_low_cnt += 1

        corners = det.get("corners", {})
        for c in CORNER_NAMES:
            if corners.get(c) is not None:
                corner_hit_counts[c] += 1

        if found < 3:
            failures.append(
                {
                    "source": src,
                    "reason": "found_count<3",
                    "found_count": found,
                    "candidates": int(det.get("all_candidates_count", 0)),
                    "clarity_score": det.get("clarity_score"),
                }
            )

    if total == 0:
        return {
            "total": 0,
            "valid_total": 0,
            "score": -1e9,
            "failures": failures,
        }

    hit4_rate = hit4 / total
    hit3p_rate = hit3p / total
    mean_found = mean(mean_found_list) if mean_found_list else 0.0
    mean_cands = mean(cand_counts) if cand_counts else 0.0
    low_clarity_rate = clarity_low_cnt / total

    # 角均衡性：四角命中率标准差越小越好
    corner_rates = [corner_hit_counts[c] / total for c in CORNER_NAMES]
    corner_mean = sum(corner_rates) / 4.0
    corner_std = math.sqrt(sum((x - corner_mean) ** 2 for x in corner_rates) / 4.0)

    # 候选惩罚：候选太多通常误检风险上升，15以内不罚，之后线性轻罚
    cand_penalty = max(0.0, (mean_cands - 15.0) / 20.0)

    # 无真值代理评分（可按你业务再调权重）
    score = (
        0.55 * hit4_rate
        + 0.30 * hit3p_rate
        + 0.10 * (mean_found / 4.0)
        - 0.03 * cand_penalty
        - 0.02 * corner_std
        - 0.02 * low_clarity_rate
    )

    return {
        "total": total,
        "valid_total": total,
        "hit4": hit4,
        "hit3p": hit3p,
        "hit4_rate": round(hit4_rate, 6),
        "hit3p_rate": round(hit3p_rate, 6),
        "mean_found": round(mean_found, 6),
        "mean_candidates": round(mean_cands, 6),
        "corner_hit_TL": corner_hit_counts["TL"],
        "corner_hit_TR": corner_hit_counts["TR"],
        "corner_hit_BR": corner_hit_counts["BR"],
        "corner_hit_BL": corner_hit_counts["BL"],
        "corner_balance_std": round(corner_std, 6),
        "low_clarity_rate": round(low_clarity_rate, 6),
        "score": round(score, 8),
        "failures": failures,
    }


def build_grid(args: argparse.Namespace) -> list[TunableConfig]:
    min_area_ratios = args.min_area_ratios
    max_area_ratios = args.max_area_ratios
    solidity_mins = args.solidity_mins
    margin_ratios = args.margin_ratios
    clarity_thresholds = args.clarity_thresholds
    morph_open_iters = args.morph_open_iters
    vertex_ranges = args.vertex_ranges

    cfgs: list[TunableConfig] = []
    for (
        min_r,
        max_r,
        smin,
        margin,
        cth,
        open_iter,
        vpair,
    ) in itertools.product(
        min_area_ratios,
        max_area_ratios,
        solidity_mins,
        margin_ratios,
        clarity_thresholds,
        morph_open_iters,
        vertex_ranges,
    ):
        vmin, vmax = vpair
        if min_r >= max_r:
            continue
        cfgs.append(
            TunableConfig(
                min_area_ratio=min_r,
                max_area_ratio=max_r,
                solidity_min=smin,
                vertex_min=vmin,
                vertex_max=vmax,
                margin_ratio=margin,
                morph_open_iter=open_iter,
                morph_kernel=args.morph_kernel,
                clarity_threshold=cth,
            )
        )
    return cfgs


def save_runs_csv(rows: list[dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_csv.write_text("", encoding="utf-8")
        return

    # 展平 cfg 字段
    flat_rows: list[dict[str, Any]] = []
    for r in rows:
        row = dict(r)
        cfg = row.pop("cfg")
        row.update({f"cfg_{k}": v for k, v in cfg.items()})
        # failures 另存，不塞 CSV
        row.pop("failures", None)
        flat_rows.append(row)

    fieldnames = list(flat_rows[0].keys())
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(flat_rows)


def save_failures_csv(failures: list[dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not failures:
        out_csv.write_text("", encoding="utf-8")
        return

    keys = sorted(set().union(*(d.keys() for d in failures)))
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(failures)


def parse_vertex_ranges(raw: list[str]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s in raw:
        s = s.strip()
        if "-" not in s:
            raise ValueError(f"vertex-range 需形如 3-6，当前: {s}")
        a, b = s.split("-", 1)
        vmin, vmax = int(a), int(b)
        if vmin > vmax:
            raise ValueError(f"vertex-range 非法: {s}")
        out.append((vmin, vmax))
    return out


def parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="离线调参评估：四角定位点检测")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=Path, help="CSV 文件路径（例如 all_abnormal.csv）")
    src.add_argument("--image-dir", type=Path, help="图片目录")

    parser.add_argument("--url-col", default="URL")
    parser.add_argument("--abnormal-type-col", default="异常类型")
    parser.add_argument("--include-types", default="", help="异常类型过滤，逗号分隔")
    parser.add_argument("--first-page-only", action="store_true", help="CSV 多图 URL 时只取第一张")
    parser.add_argument("--recursive", action="store_true", help="目录模式下递归搜图")
    parser.add_argument("--max-records", type=int, default=None)

    parser.add_argument("--out-dir", type=Path, default=Path("tuning_outputs"))
    parser.add_argument("--topk", type=int, default=20)

    # 网格参数（默认一版小网格）
    parser.add_argument("--min-area-ratios", default="0.000006,0.000008,0.000012")
    parser.add_argument("--max-area-ratios", default="0.0020,0.0025,0.0030")
    parser.add_argument("--solidity-mins", default="0.40,0.46,0.52")
    parser.add_argument("--margin-ratios", default="0.20,0.24,0.28")
    parser.add_argument("--clarity-thresholds", default="20,25,30,35")
    parser.add_argument("--morph-open-iters", default="0,1,2")
    parser.add_argument("--vertex-ranges", nargs="+", default=["3-6", "3-5"])
    parser.add_argument("--morph-kernel", type=int, default=3)

    args = parser.parse_args()

    args.min_area_ratios = parse_float_list(args.min_area_ratios)
    args.max_area_ratios = parse_float_list(args.max_area_ratios)
    args.solidity_mins = parse_float_list(args.solidity_mins)
    args.margin_ratios = parse_float_list(args.margin_ratios)
    args.clarity_thresholds = parse_float_list(args.clarity_thresholds)
    args.morph_open_iters = parse_int_list(args.morph_open_iters)
    args.vertex_ranges = parse_vertex_ranges(args.vertex_ranges)

    if args.csv:
        include_types = [x.strip() for x in args.include_types.split(",") if x.strip()]
        sources = load_sources_from_csv(
            csv_path=args.csv,
            url_col=args.url_col,
            abnormal_type_col=args.abnormal_type_col,
            include_types=include_types or None,
            max_records=args.max_records,
            first_page_only=args.first_page_only or True,  # 默认只跑第一张
        )
    else:
        sources = load_sources_from_dir(
            image_dir=args.image_dir,
            recursive=args.recursive,
            max_records=args.max_records,
        )

    if not sources:
        raise ValueError("没有可评估的样本，请检查输入参数。")

    cfgs = build_grid(args)
    if not cfgs:
        raise ValueError("参数网格为空，请检查网格范围。")

    rows: list[dict[str, Any]] = []
    for i, cfg in enumerate(cfgs, start=1):
        metrics = evaluate_config(cfg, sources)
        rows.append(
            {
                "run_id": i,
                "cfg": asdict(cfg),
                **metrics,
            }
        )
        if i % 20 == 0 or i == len(cfgs):
            print(f"[progress] {i}/{len(cfgs)}")

    rows.sort(key=lambda x: x["score"], reverse=True)
    best = rows[0]
    topk = rows[: max(1, args.topk)]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    save_runs_csv(rows, args.out_dir / "tuning_runs.csv")

    (args.out_dir / "best_config.json").write_text(
        json.dumps(
            {
                "best_run_id": best["run_id"],
                "best_score": best["score"],
                "cfg": best["cfg"],
                "metrics": {k: v for k, v in best.items() if k not in {"cfg", "failures"}},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    (args.out_dir / "topk_configs.json").write_text(
        json.dumps(
            [
                {
                    "run_id": r["run_id"],
                    "score": r["score"],
                    "cfg": r["cfg"],
                    "hit4_rate": r.get("hit4_rate"),
                    "hit3p_rate": r.get("hit3p_rate"),
                    "mean_candidates": r.get("mean_candidates"),
                }
                for r in topk
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    save_failures_csv(best.get("failures", []), args.out_dir / "best_failures.csv")

    print("\n=== DONE ===")
    print(f"samples: {len(sources)}")
    print(f"grid_size: {len(cfgs)}")
    print(f"best_score: {best['score']}")
    print(f"best_cfg: {json.dumps(best['cfg'], ensure_ascii=False)}")
    print(f"outputs: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()



"""
python offline_tune_eval.py \
  --image-dir marker_outputs \
  --recursive \
  --max-records 500 \
  --out-dir tuning_outputs_dir



python offline_tune_eval.py \
  --csv all_abnormal.csv \
  --include-types "定位点异常-已处理" \
  --max-records 300 \
  --out-dir tuning_outputs_csv

"""


