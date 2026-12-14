// ============================================================
// 策略 B：近 5 個交易日日盤收盤上漲 → 13:44 買進 1 口，抱到夜盤收盤（04:59）賣出
// 研究依據：期交所 TX 近月日資料 2020/01/02~2026/01/02 回測（Python）
//   同截圖成本（每邊 128 元、無滑價）：淨利 2,243,432、最大回撤 -344,344、獲利因子 1.36、853 筆
//   ※ 尚未贏過截圖策略（淨利/回撤 6.5 < 21.1），僅供在 XQ 驗證模擬是否一致
// 執行：商品 FITXN*1.TF（含夜盤），頻率 1 分鐘
// 需在 XQ 驗證的地方：K 棒 Time 代表開始或結束時間、夜盤跨日的 Date 標記
// ============================================================
input: Lots(1, "口數"), LookbackDays(5, "比較幾個交易日前的日盤收盤");
var: intrabarpersist dayCount(0);
array: dayClose[50](0);

// 1) 每天日盤最後一根（13:44 那根）記錄日盤收盤
if Time = 134400 then begin
    // 推進陣列（最新放在 [1]）
    value1 = 50;
    while value1 > 1 begin
        dayClose[value1] = dayClose[value1 - 1];
        value1 = value1 - 1;
    end;
    dayClose[1] = Close;
    dayCount = dayCount + 1;

    // 2) 進場：今天日盤收盤 > N 個交易日前的日盤收盤
    if dayCount > LookbackDays and Position = 0
       and dayClose[1] > dayClose[LookbackDays + 1] then
        SetPosition(Lots, MARKET);
end;

// 3) 出場：夜盤最後一根（04:59）平倉
if Time = 045900 and Position > 0 then
    SetPosition(0, MARKET);
