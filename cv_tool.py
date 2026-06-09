from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

from marker_detector import detect_answer_sheet_markers


def classify_abnormal_by_types(
    abnormal_types: list[str],
    csv_path: str | Path = "all_abnormal.csv",
) -> dict[str, Any]:
    """
    读取异常 CSV，按异常类型分类并返回结构化数据。

    Args:
        abnormal_types: 需要分类的异常类型列表。
        csv_path: CSV 文件路径，默认读取当前目录下的 all_abnormal.csv。

    Returns:
        结构化结果，包含总数、命中类型数、各类型明细和未命中类型列表。
    """
    target_types = [item.strip() for item in abnormal_types if item and item.strip()]
    type_set = set(target_types)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("CSV 文件缺少表头。")
        if "异常类型" not in reader.fieldnames:
            raise ValueError("CSV 文件中不存在 '异常类型' 列。")

        for row in reader:
            abnormal_type = (row.get("异常类型") or "").strip()
            if abnormal_type in type_set:
                grouped[abnormal_type].append(
                    {
                        "id": row.get("id"),
                        "url": row.get("URL"),
                        "批改结果": row.get("批改结果"),
                        "模版id": row.get("模版id"),
                        "是否缺考": row.get("是否缺考"),
                        "异常类型": abnormal_type,
                    }
                )

    result = {
        "total_records": sum(len(items) for items in grouped.values()),
        "requested_types": target_types,
        "matched_type_count": len(grouped),
        "not_found_types": [t for t in target_types if t not in grouped],
        "data": dict(grouped),
    }

    return result, grouped


def classify_and_detect_markers(
    abnormal_types: list[str],
    csv_path: str | Path = "all_abnormal.csv",
    max_records: int | None = None,
    save_annotated_image: bool = False,
    annotated_output_dir: str | Path = "marker_outputs",
) -> dict[str, Any]:
    """
    先按异常类型筛选记录，再对每条记录中的 URL 做四角定位点检测。

    Args:
        abnormal_types: 需要筛选的异常类型列表。
        csv_path: CSV 文件路径。
        max_records: 最多处理的记录数（None 表示全部处理）。
        save_annotated_image: 是否把检测结果画到图上并保存。
        annotated_output_dir: 标注图保存目录。

    Returns:
        在 classify_abnormal_by_types 的结构上增加 marker_detection 结果。
    """
    structured, grouped = classify_abnormal_by_types(abnormal_types, csv_path)

    processed = 0
    reached_limit = False
    for records in grouped.values():
        for record in records:
            if max_records is not None and processed >= max_records:
                reached_limit = True
                break
            if "000002_de19db0aa8f63100fc24475439285b43" not in record["url"] and \
                "000007_4da2975a5a7587f1455a4289918b83b4" not in record["url"] and \
                "000035_36d23a25f3b80d6ea6e2272387ce20f2" not in record["url"] and \
                "000087_0f5cd76d03e978c983cc5df7a7320b74" not in record["url"] and \
                "000103_92a0f69fd5e7cb05a40c628d8868b765" not in record["url"] and \
                "000104_656aaa921fae9cd538b95bcd89d7a571" not in record["url"] and \
                "000119_696092804be77ddfec5cebb24411529b" not in record["url"] and \
                "000135_fa5bf307b85615701201d656968b9fa2" not in record["url"] and \
                "000148_bc6020b252ce339ae5a5ebcd8be89490" not in record["url"] and \
                "000207_f475de27428f63c1b461155f915b20b5" not in record["url"] and \
                "rotation_180_000136_6f0cf268300234892cbc1223a4bc4953" not in record["url"] and \
                "000001_2f86cbe85379c4dc1fc90f94c881f6e0" not in record["url"]:
                continue  # 演示：该条 CSV 含正面+反面两张图（逗号分隔 URL）
            print(record["url"],record["模版id"] ,record["异常类型"])
            print("--"*100)
            record["marker_detection"] = detect_answer_sheet_markers(
                record["url"],
                save_annotated_image=save_annotated_image,
                annotated_output_dir=annotated_output_dir,
            )
            processed += 1
        if reached_limit:
            break

    structured["processed_for_marker_detection"] = processed
    structured["max_records"] = max_records
    structured["limit_reached"] = reached_limit
    structured["data"] = dict(grouped)
    return structured


if __name__ == "__main__":
    demo_types = [
        # "标题异常-已处理",
        "定位点异常-已处理",
        # "结构异常-已处理",
        # "考号异常-已处理",
        # "考号重复-已处理",
        # "客观题异常-已处理",
        # "缺考异常-已处理",
    ]
    structured = classify_and_detect_markers(
        demo_types,
        max_records=20,
        save_annotated_image=True,
    )
    print(
        {
            "total_records": structured["total_records"],
            "matched_type_count": structured["matched_type_count"],
            "not_found_types": structured["not_found_types"],
            "processed_for_marker_detection": structured["processed_for_marker_detection"],
            "limit_reached": structured["limit_reached"],
        }
    )


    # for key, value in grouped.items():
    #     if key!="客观题异常-已处理": #客观题异常-已处理
    #         continue
    #     for item in value:
    #         urls = item["url"].split(",")
    #         print(item["id"], "https://images.weserv.nl/?url="+urls[0], item["异常类型"])
    #         print("-" * 100)