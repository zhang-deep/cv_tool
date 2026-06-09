"""
答题卡四角定位点检测（简单版）。

思路：二值化提取深色块 → 轮廓筛选（面积、实心度、顶点数）→ 在四个角区域内
选最靠近外缘的候选块。适用于扫描较清晰的答卷；模糊卷可结合 clarity_score 人工跳过。
"""

from __future__ import annotations

import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CORNER_NAMES = ("TL", "TR", "BR", "BL")


def _parse_image_sources(source: str) -> list[str]:
    return [part.strip() for part in source.split(",") if part.strip()]


def _safe_filename_from_url(url: str, index: int) -> str:
    name = url.rstrip("/").split("/")[-1]
    name = re.sub(r"[^\w.\-]", "_", name)
    if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
        name = f"sheet_{index}.png"
    return name


def load_image(source: str) -> np.ndarray:
    """从本地路径或 HTTP(S) URL 读取 BGR 图像。"""
    source = source.strip()
    path = Path(source)
    if path.exists():
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"无法读取图像文件: {source}")
        return image

    request = urllib.request.Request(
        source,
        headers={"User-Agent": "marker-detector/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
    except urllib.error.URLError as exc:
        raise ValueError(f"下载图像失败: {source}") from exc

    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"图像解码失败: {source}")
    return image


def _laplacian_clarity(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _is_scanner_frame(x: int, y: int, bw: int, bh: int, area: float, w: int, h: int) -> bool:
    if area > 0.08 * w * h:
        return True
    if bw > 0.85 * w or bh > 0.85 * h:
        return True
    touches_left = x <= 2
    touches_top = y <= 2
    touches_right = x + bw >= w - 2
    touches_bottom = y + bh >= h - 2
    if touches_left and touches_top and (touches_right or touches_bottom):
        return True
    if touches_left and touches_bottom and touches_right:
        return True
    return False


def _collect_marker_candidates(gray: np.ndarray) -> list[dict[str, Any]]:
    h, w = gray.shape[:2]
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = w * h * 0.0000099
    max_area = w * h * 0.0025
    candidates: list[dict[str, Any]] = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 5 or bh < 5:
            continue
        if _is_scanner_frame(x, y, bw, bh, area, w, h):
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.12 * peri, True)
        vertex_count = len(approx)
        if vertex_count < 3 or vertex_count > 6:
            continue

        rect_area = bw * bh
        solidity = area / rect_area if rect_area else 0.0
        if solidity < 0.42:
            continue

        moments = cv2.moments(contour)
        if moments["m00"]:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            cx = x + bw / 2.0
            cy = y + bh / 2.0

        shape = "triangle" if vertex_count == 3 else "rectangle"
        candidates.append(
            {
                "center": {"x": round(cx, 2), "y": round(cy, 2)},
                "bbox": {"x": int(x), "y": int(y), "width": int(bw), "height": int(bh)},
                "area": round(float(area), 2),
                "solidity": round(float(solidity), 3),
                "vertex_count": vertex_count,
                "shape": shape,
            }
        )

    return candidates


def _pick_corner_marker(
    candidates: list[dict[str, Any]],
    corner: str,
    width: int,
    height: int,
    margin_ratio: float = 0.30,
) -> dict[str, Any] | None:
    margin_x = width * margin_ratio
    margin_y = height * margin_ratio

    def in_zone(item: dict[str, Any]) -> bool:
        cx = item["center"]["x"]
        cy = item["center"]["y"]
        if corner == "TL":
            return cx < margin_x and cy < margin_y
        if corner == "TR":
            return cx > width - margin_x and cy < margin_y
        if corner == "BL":
            return cx < margin_x and cy > height - margin_y
        if corner == "BR":
            return cx > width - margin_x and cy > height - margin_y
        return False

    def outer_score(item: dict[str, Any]) -> float:
        cx = item["center"]["x"]
        cy = item["center"]["y"]
        if corner == "TL":
            return max(cx, cy)
        if corner == "TR":
            return max(width - cx, cy)
        if corner == "BL":
            return max(cx, height - cy)
        return max(width - cx, height - cy)

    zone_items = [item for item in candidates if in_zone(item)]
    if not zone_items:
        return None

    zone_items.sort(key=lambda item: (outer_score(item), -item["area"]))
    best = zone_items[0]
    return {**best, "corner": corner}


def detect_markers_in_image(
    image: np.ndarray,
    *,
    clarity_threshold: float = 35.0,
) -> dict[str, Any]:
    """在单张答题卡图像上检测四角定位点。"""
    if image is None or image.size == 0:
        raise ValueError("空图像")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    clarity = _laplacian_clarity(gray)

    candidates = _collect_marker_candidates(gray)
    corners: dict[str, dict[str, Any] | None] = {}
    markers: list[dict[str, Any]] = []

    for corner in CORNER_NAMES:
        picked = _pick_corner_marker(candidates, corner, width, height)
        corners[corner] = picked
        if picked is not None:
            markers.append(picked)

    found_count = len(markers)
    result: dict[str, Any] = {
        "success": found_count >= 3,
        "found_count": found_count,
        "expected_count": 4,
        "image_size": {"width": int(width), "height": int(height)},
        "clarity_score": round(clarity, 2),
        "is_clear_enough": clarity >= clarity_threshold,
        "markers": markers,
        "corners": corners,
        "all_candidates_count": len(candidates),
    }
    if clarity < clarity_threshold:
        result["warning"] = (
            f"图像清晰度偏低 (clarity_score={clarity:.1f} < {clarity_threshold})，"
            "定位结果仅供参考。"
        )
    return result


def _draw_annotations(image: np.ndarray, detection: dict[str, Any]) -> np.ndarray:
    canvas = image.copy()
    color_map = {
        "TL": (0, 0, 255),
        "TR": (0, 165, 255),
        "BR": (0, 200, 0),
        "BL": (255, 0, 0),
    }
    for marker in detection.get("markers", []):
        corner = marker.get("corner", "?")
        color = color_map.get(corner, (255, 255, 0))
        bbox = marker["bbox"]
        x, y, bw, bh = bbox["x"], bbox["y"], bbox["width"], bbox["height"]
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, 2)
        cx = int(marker["center"]["x"])
        cy = int(marker["center"]["y"])
        cv2.circle(canvas, (cx, cy), 5, color, -1)
        label = f"{corner} {marker.get('shape', '')}"
        cv2.putText(
            canvas,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    info = (
        f"found {detection.get('found_count', 0)}/4  "
        f"clarity {detection.get('clarity_score', 0)}"
    )
    cv2.putText(
        canvas,
        info,
        (12, height := canvas.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )
    return canvas


def detect_answer_sheet_markers(
    source: str,
    *,
    save_annotated_image: bool = False,
    annotated_output_dir: str | Path = "marker_outputs",
    clarity_threshold: float = 35.0,
) -> dict[str, Any]:
    """
    从 URL（可逗号分隔多图）或本地路径检测定位点。

    与 cv_tool.classify_and_detect_markers 对接：默认处理第一张图（正面）。
    """
    urls = _parse_image_sources(source)
    if not urls:
        return {"success": False, "error": "未提供有效图像地址", "pages": []}

    pages: list[dict[str, Any]] = []
    for index, url in enumerate(urls):
        page_result: dict[str, Any] = {"source": url, "page_index": index}
        try:
            image = load_image(url)
            detection = detect_markers_in_image(
                image,
                clarity_threshold=clarity_threshold,
            )
            page_result.update(detection)

            if save_annotated_image:
                out_dir = Path(annotated_output_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                annotated = _draw_annotations(image, detection)
                out_path = out_dir / f"marker_{_safe_filename_from_url(url, index)}"
                cv2.imwrite(str(out_path), annotated)
                page_result["annotated_path"] = str(out_path.resolve())
        except ValueError as exc:
            page_result["success"] = False
            page_result["error"] = str(exc)
        pages.append(page_result)

    primary = pages[0]
    return {
        "success": bool(primary.get("success")),
        "found_count": primary.get("found_count", 0),
        "expected_count": 4,
        "image_size": primary.get("image_size"),
        "clarity_score": primary.get("clarity_score"),
        "is_clear_enough": primary.get("is_clear_enough", False),
        "markers": primary.get("markers", []),
        "corners": primary.get("corners", {}),
        "warning": primary.get("warning"),
        "error": primary.get("error"),
        "annotated_path": primary.get("annotated_path"),
        "pages": pages,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="答题卡四角定位点检测")
    parser.add_argument("source", help="图像 URL 或本地路径（多图可用逗号分隔）")
    parser.add_argument(
        "-o",
        "--output-dir",
        default="marker_outputs",
        help="标注图输出目录",
    )
    parser.add_argument(
        "--clarity-threshold",
        type=float,
        default=25.0,
        help="清晰度阈值（Laplacian 方差）",
    )
    args = parser.parse_args()

    result = detect_answer_sheet_markers(
        args.source,
        save_annotated_image=True,
        annotated_output_dir=args.output_dir,
        clarity_threshold=args.clarity_threshold,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
