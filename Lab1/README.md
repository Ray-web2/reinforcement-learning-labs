# Lab 1 — 2048 / Temporal Difference Learning

遊戲是在 4×4 棋盤上合併相同數字的 **2048**。透過 TD learning 學習棋盤價值，並比較 state 與 afterstate 兩種表示方式。

`td_state.cpp` 與 `td_afterstate.cpp` 分別實作 state 與 afterstate 的 TD 學習，報告位於同目錄 PDF。

可在具有 C++ 編譯器的環境中分別編譯：

```bash
g++ -O3 -std=c++11 td_state.cpp -o td_state
g++ -O3 -std=c++11 td_afterstate.cpp -o td_afterstate
./td_state
./td_afterstate
```

訓練參數寫在各檔案的 `main()`；程式會嘗試載入對應 `.bin`，執行訓練並儲存權重。原有大型權重未納入此 repository。
