// ============================================================
// 匯出 1 分鐘 K 線（XQ 交易腳本，不會下單）
// 用法：
//   1. XQ「策略回測」新增交易腳本，貼上本檔
//   2. 商品：台指期近月（含夜盤），例如 FITXN*1.TF（以你 XQ 中截圖策略用的商品為準）
//   3. 頻率：1 分鐘；回測區間 2020/01/02 ~ 2026/01/02（與截圖相同）
//   4. 執行回測後，到下面的路徑把 CSV 檔傳給我
// 注意：路徑資料夾需先建立；若 print 輸出逗號後多空白，不影響我這邊解析。
// ============================================================
var: intrabarpersist lastKey(0);

if CurrentBar = 1 then
    print(file("C:\XQExport\TX_1min.csv"), "date,time,open,high,low,close,volume");

// 每根 K 棒只寫一次
if Date * 1000000 + Time <> lastKey then begin
    print(file("C:\XQExport\TX_1min.csv"),
          Date, ",", Time, ",", Open, ",", High, ",", Low, ",", Close, ",", Volume);
    lastKey = Date * 1000000 + Time;
end;
