// ============================================================
// 組合策略：夜盤順勢多單（附停損）＋ 日盤大跳空向下做空
// 研究依據：期交所 TX 近月「日盤 / 夜盤」開高低收，2020/01/02~2026/01/02（Python 模擬）
//   參數只用 2020~2022 挑選，2023~2025 與 2026 當作驗證
//   成本：每邊 128 元、無滑價（同截圖設定）
//   全期：淨利 2,968,808、最大回撤 -263,000、淨利/回撤 11.3、獲利因子 1.43、967 筆
//   2026 樣本外：淨利 4,635,728、回撤 -478,304、比值 9.7、獲利因子 2.27
//   ※ 仍未達截圖的淨利/回撤 21.1；夜盤停損是用夜盤最低價模擬，實際 1 分鐘回測可能不同
//
// 規則
//  A. 13:44 那根：若今日日盤收盤 > 10 個交易日前的日盤收盤 → 買進 Lots 口
//     夜盤中價格 <= 進場價 - StopPts → 停損；否則 04:59 那根平倉
//  B. 08:45 開盤：若「日盤開盤 - 夜盤收盤」<= -GapPts → 放空 Lots 口，13:44 那根平倉
//
// 執行：商品 FITXN*1.TF（含夜盤），頻率 1 分鐘
// 需在 XQ 驗證：K 棒 Time 代表開始或結束時間（影響 134400 / 045900 / 開盤第一根判斷）
// ============================================================
input: Lots(1, "口數"), LookbackDays(10, "比較幾個交易日前的日盤收盤"),
       StopPts(60, "夜盤多單停損點數"), GapPts(50, "日盤跳空向下幾點做空");
var: intrabarpersist dayCount(0), intrabarpersist nightEntry(0),
     intrabarpersist nightClose(0), intrabarpersist dayOpened(false), intrabarpersist inNight(false);
array: dayClose[50](0);

// --- 夜盤：記錄夜盤最後價、處理停損與 04:59 平倉
if Time >= 150000 or Time < 050000 then begin
    inNight = true;
    dayOpened = false;
    nightClose = Close;
    if Position > 0 and Close <= nightEntry - StopPts then
        SetPosition(0, MARKET);
    if Time = 045900 and Position > 0 then
        SetPosition(0, MARKET);
end;

// --- 日盤開盤第一根：判斷跳空做空
if Time >= 084500 and Time < 134500 and not dayOpened then begin
    dayOpened = true;
    if inNight and nightClose > 0 and Position = 0 and Open - nightClose <= -GapPts then
        SetPosition(-Lots, MARKET);
    inNight = false;
end;

// --- 日盤最後一根（13:44）：平日盤空單、記錄收盤、決定夜盤多單
if Time = 134400 then begin
    value1 = 50;
    while value1 > 1 begin
        dayClose[value1] = dayClose[value1 - 1];
        value1 = value1 - 1;
    end;
    dayClose[1] = Close;
    dayCount = dayCount + 1;

    if dayCount > LookbackDays and dayClose[1] > dayClose[LookbackDays + 1] then begin
        SetPosition(Lots, MARKET);   // 若手上是空單會直接反手
        nightEntry = Close;
    end else if Position <> 0 then
        SetPosition(0, MARKET);
end;
