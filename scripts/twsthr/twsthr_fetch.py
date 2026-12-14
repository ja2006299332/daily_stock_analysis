# -*- coding: utf-8 -*-
"""抓取神秘金字塔（norway.twsthr.info）個股股權分散週資料，存成 CSV。

只取頁面上的「週資料主表」：
    資料日期、集保總張數、總股東人數、平均張數/人、>400張大股東持有張數、
    >400張大股東持有百分比、>400張大股東人數、400~600/600~800/800~1000/>1000張人數、
    >1000張大股東持有百分比、收盤價

原始資料來源依網站頁尾為台灣集保結算所（持股）與 Google Finance（股價）。
網站聲明資料僅供研究參考；請保持低頻抓取（預設每檔間隔 3 秒）。

用法：
    python scripts/twsthr/twsthr_fetch.py \
        --universe scripts/twsthr/universe_50.txt --out .tmp/twsthr/raw
"""

from __future__ import annotations

import argparse
import io
import logging
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests

logger = logging.getLogger("twsthr_fetch")

BASE_URL = "https://norway.twsthr.info/StockHolders.aspx"
USER_AGENT = "Mozilla/5.0 (research script)"

# 網頁表頭（去空白後）→ 程式欄位名
COLUMN_MAP = {
    "資料日期": "date",
    "集保總張數": "total_lots",
    "總股東人數": "holders",
    "平均張數/人": "avg_lots",
    ">400張大股東持有張數": "big400_lots",
    ">400張大股東持有百分比": "big400_pct",
    ">400張大股東人數": "big400_count",
    "400~600張人數": "n400_600",
    "600~800張人數": "n600_800",
    "800~1000張人數": "n800_1000",
    ">1000張人數": "n1000",
    ">1000張大股東持有百分比": "big1000_pct",
    "收盤價": "close",
}
COLUMNS = list(COLUMN_MAP.values())


def _norm(text: object) -> str:
    return re.sub(r"\s+", "", str(text))


def parse_weekly_table(html: str) -> pd.DataFrame:
    """從頁面 HTML 解析週資料主表。找不到表格時丟出 ValueError（不靜默回空）。"""
    try:
        tables = pd.read_html(io.StringIO(html))
    except ValueError as exc:  # 頁面完全沒有 <table>
        raise ValueError("頁面中找不到任何表格") from exc

    for table in tables:
        cells = table.astype(str).map(_norm)
        header_rows = cells.index[cells.apply(
            lambda r: "資料日期" in r.values and "總股東人數" in r.values, axis=1)]
        if len(header_rows) == 0:
            continue
        header = cells.loc[header_rows[0]]
        col_index = {}
        for pos, name in header.items():
            if name in COLUMN_MAP:
                col_index[COLUMN_MAP[name]] = pos
        missing = [c for c in COLUMNS if c not in col_index]
        if missing:
            raise ValueError(f"週資料表缺少欄位: {missing}")

        body = table.loc[header_rows[0] + 1:, [col_index[c] for c in COLUMNS]]
        body.columns = COLUMNS
        date_str = body["date"].astype(str).str.replace(r"\.0$", "", regex=True)
        body = body[date_str.str.fullmatch(r"\d{8}")].copy()
        body["date"] = pd.to_datetime(date_str[body.index], format="%Y%m%d")
        for col in COLUMNS[1:]:
            body[col] = pd.to_numeric(
                body[col].astype(str).str.replace(",", ""), errors="coerce")
        body = body.dropna(subset=["holders", "big1000_pct", "close"])
        if body.empty:
            raise ValueError("週資料表沒有任何有效資料列")
        return body.sort_values("date").reset_index(drop=True)

    raise ValueError("找不到週資料主表（表頭含『資料日期』與『總股東人數』）")


def fetch_html(stock: str, session: requests.Session, retries: int = 3,
               timeout: float = 20.0) -> str:
    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(BASE_URL, params={"stock": stock}, timeout=timeout)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "utf-8"
            return resp.text
        except requests.RequestException as exc:
            last_exc = exc
            wait = 5 * attempt
            logger.warning("%s 第 %d 次失敗: %s，%d 秒後重試", stock, attempt, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"{stock} 抓取失敗: {last_exc}")


def read_universe(path: Path) -> List[str]:
    codes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            codes.append(line)
    return codes


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--universe", type=Path,
                        default=Path(__file__).with_name("universe_50.txt"))
    parser.add_argument("--out", type=Path, default=Path(".tmp/twsthr/raw"))
    parser.add_argument("--delay", type=float, default=3.0, help="每檔之間的等待秒數")
    parser.add_argument("--refresh", action="store_true", help="忽略快取，重新抓取")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    codes = read_universe(args.universe)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    failed = []
    for i, code in enumerate(codes, 1):
        out_file = args.out / f"{code}.csv"
        if out_file.exists() and not args.refresh:
            logger.info("[%d/%d] %s 已有快取，略過", i, len(codes), code)
            continue
        try:
            df = parse_weekly_table(fetch_html(code, session))
        except (RuntimeError, ValueError) as exc:
            logger.error("[%d/%d] %s 失敗: %s", i, len(codes), code, exc)
            failed.append(code)
        else:
            df.to_csv(out_file, index=False)
            logger.info("[%d/%d] %s %d 週 (%s ~ %s)", i, len(codes), code, len(df),
                        df["date"].min().date(), df["date"].max().date())
        time.sleep(args.delay)

    logger.info("完成：成功 %d，失敗 %d %s", len(codes) - len(failed), len(failed),
                failed or "")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
