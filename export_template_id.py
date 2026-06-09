# -*- coding: utf-8 -*-
"""
考试扫描批次数据导出工具。

功能概述
--------
根据template_id输出JSON模版信息


用法示例
--------
::

    python export_template_id.py --template_id  8016504
    python export_paper_batch.py --start "2025-01-01" --end "2025-03-31" --all-tables -o output.csv
    python export_paper_batch.py --start 1735660800 --end 1738252799 --time-field scan_time -o out.csv


-------------------
"""

from __future__ import annotations

import argparse
import calendar
import csv
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """
    构建命令行参数解析器。

    Returns
    -------
    argparse.ArgumentParser
        配置好全部选项的解析器实例。
    """
    parser = argparse.ArgumentParser(
        description="从 edu_paper_batch_info 按月分表合并导出 CSV"
    )
    parser.add_argument(
        "--template_id",
        required=True,
        help="模版id",
    )
   
    return parser


def export_tem_id(template_id):
    import requests
    import json

    url = "https://api.yue.fangaoyun.com/paper.template.detail"


    headers = {
        "Content-Type": "application/json",  # 声明发送的数据格式为 JSON
        "Authorization": "token lYhypqAYpaedA5-7WEXAXPmf8X512GrHqtr8caK8osw"  # 注意格式通常为 "token your_token"
    }

    # 包含具体的模板 ID
    payload = {
        "template_id": template_id  # 根据你的需求，这里填入具体的 ID 数字
    }

    # 将 Python 字典自动转换为 JSON 字符串发送
    response = requests.post(url, headers=headers, data=json.dumps(payload))

    print("状态码:", response.status_code)
    print("返回内容:", response.text)

    # 可选：解析 JSON 数据
    try:
        result = response.json()
        if result.get("code") == 200:
            # print("请求成功，数据:", result.get("data"))
            return result.get("data")
        else:
            print("接口报错:", result.get("msg"))
    except json.JSONDecodeError:
        print("返回内容不是有效的 JSON 格式")
    

def main() -> int:
    """
    程序入口：解析参数、执行导出、返回进程退出码。

    Returns
    -------
    int
        ``0`` 表示成功，``1`` 表示失败（供 ``SystemExit`` 使用）。
    """
    parser = build_parser()
    args = parser.parse_args()

    result = export_tem_id(args.template_id)
    print("请求成功，数据:", result)

    return 0


if __name__ == "__main__":
    # 直接运行本脚本时执行 main，并以返回值作为进程退出码
    raise SystemExit(main())
