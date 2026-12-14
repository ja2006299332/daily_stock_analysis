# 股權分散籌碼回測（神秘金字塔週資料）

研究用的獨立腳本，**不接入**主分析流程、Web 或通知。

資料只取自 `https://norway.twsthr.info/StockHolders.aspx?stock=<代號>` 的週資料主表。依網站頁尾，持股資料原始來源是台灣集保結算所，股價來源是 Google Finance。網站聲明資料僅供研究參考。

## 檔案

| 檔案 | 用途 |
| --- | --- |
| `scripts/twsthr/universe_50.txt` | 預設 50 檔股票清單（大型權值股） |
| `scripts/twsthr/twsthr_fetch.py` | 抓取並解析週資料，每檔存一個 CSV（預設每檔間隔 3 秒，已有快取的略過） |
| `scripts/twsthr/twsthr_backtest.py` | 回測規則 C（橫向排名）與規則 A（單檔連續訊號） |
| `tests/test_twsthr_backtest.py` | 離線測試：解析、進場時點（防止偷看答案）、出場上限 |

## 用法

```bash
python scripts/twsthr/twsthr_fetch.py --out .tmp/twsthr/raw          # 加 --refresh 可重抓
python scripts/twsthr/twsthr_backtest.py --data .tmp/twsthr/raw --out .tmp/twsthr/result
```

`.tmp/` 已被 `.gitignore` 忽略，抓下來的資料不會進版控。

## 規則

- **進場時點**：第 t 週的持股資料要等到週末才拿得到，所以一律用**下一個資料日的收盤價**進場。
- **規則 C**：分數 = 排名百分位（近 4 週 >1000 張比例的變化）+ 排名百分位（−近 4 週股東人數變化率）。買前 10% 的股票、等權重、每 4 週換股。基準是同一期間全部股票的等權重報酬。
- **規則 A**：>1000 張比例連續 3 週上升，而且股東人數連續 3 週下降時進場。任一條件連續 2 週反轉就出場，最多持有 8 週。
- **成本**：預設來回 0.585%（手續費 0.1425%×2 + 證交稅 0.3%）。可用 `--cost` 調整。

## 已知限制

- 收盤價沒有還原除權息。
- 股票清單是今天的大型股，所以有存活者偏差。
- 網站只提供約 3 年（約 170 週）的持股資料。
- 規則 A 的交易時間會重疊，所以 t 值會高估顯著性。
