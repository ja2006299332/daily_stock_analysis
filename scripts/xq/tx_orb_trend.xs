// ============================================================
// 台指期 日盤開盤區間突破 ＋ 趨勢過濾 ＋ 停損（1 分鐘，XQ 交易腳本）
//
// 想法：
//   1. 開盤後前 ORMinutes 分鐘的最高/最低 = 開盤區間
//   2. 趨勢過濾（只看昨天以前的日線，不偷看）：昨收 > 20 日均線 → 只做多；否則只做空
//      ※ 研究依據：期交所日資料顯示「開盤跳空/趨勢方向」對日盤有延續性（t≈2，兩段資料同向）
//   3. 突破區間就進場，每天最多一次；停損放在區間另一側（或 StopPts 點，取較近者）
//   4. 獲利時用移動停利（從進場後最高/最低回落 TrailPts 點出場）
//   5. 13:40 前全部平倉，不留倉
//
// 商品：FITX*1.TF（台指期近月日盤），頻率 1 分鐘
// 我無法在此執行 XQ，以下需在 XQ 驗證：Time 為 K 棒開始或結束時間、GetField 日線序列取值寫法
//
// 避免過度調參（截圖策略的風險）：
//   - 先用 2020/01/02~2022/12/31 調參數，選定後「不再改」，
//     再只跑一次 2023/01/01~2026/01/02 看結果；兩段都賺才算數
//   - 交易成本請另外加滑價 1 點/邊 測一次
// ============================================================
input: ORMinutes(15, "開盤區間分鐘數"),
       StopPts(60, "最大停損點數"),
       TrailPts(80, "移動停利回落點數"),
       LastEntryTime(123000, "最後進場時間"),
       ExitTime(134000, "強制平倉時間"),
       Lots(1, "口數");

var: intrabarpersist orHigh(0), intrabarpersist orLow(0),
     intrabarpersist tradedToday(false), intrabarpersist dayKey(0),
     intrabarpersist entryPx(0), intrabarpersist bestPx(0),
     intrabarpersist trendUp(false), maSum(0), i(0);

// ---- 每天第一根 K 棒：重設、計算趨勢（只用昨天以前的日線）
if Date <> dayKey then begin
    dayKey = Date;
    orHigh = High; orLow = Low;
    tradedToday = false;
    maSum = 0;
    for i = 1 to 20 begin
        maSum = maSum + GetField("Close", "D")[i];
    end;
    trendUp = GetField("Close", "D")[1] > maSum / 20;
end;

// ---- 開盤區間（08:45 起 ORMinutes 分鐘）
if Time < 084500 + ORMinutes * 100 then begin
    orHigh = MaxList(orHigh, High);
    orLow  = MinList(orLow, Low);
end
else begin
    // ---- 進場
    if Position = 0 and not tradedToday and Time <= LastEntryTime then begin
        if trendUp and Close > orHigh then begin
            SetPosition(Lots, MARKET);
            tradedToday = true; entryPx = Close; bestPx = Close;
        end
        else if (not trendUp) and Close < orLow then begin
            SetPosition(-Lots, MARKET);
            tradedToday = true; entryPx = Close; bestPx = Close;
        end;
    end;

    // ---- 出場：停損 / 移動停利 / 收盤前平倉
    if Position > 0 then begin
        bestPx = MaxList(bestPx, High);
        if Close <= MaxList(orLow, entryPx - StopPts)
           or Close <= bestPx - TrailPts
           or Time >= ExitTime then SetPosition(0, MARKET);
    end
    else if Position < 0 then begin
        bestPx = MinList(bestPx, Low);
        if Close >= MinList(orHigh, entryPx + StopPts)
           or Close >= bestPx + TrailPts
           or Time >= ExitTime then SetPosition(0, MARKET);
    end;
end;
