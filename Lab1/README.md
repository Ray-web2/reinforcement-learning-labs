# Lab 1 — 2048

用 C++ 寫 TD learning，讓模型學會玩 2048。做了 state 和 afterstate 兩個版本，比較不同的棋盤價值學習方式。

## 跑起來的樣子

這局用 afterstate，**120,648 分**，最大方塊 **8192**。

https://github.com/user-attachments/assets/f72c2f23-81f4-44af-877f-70a79a9cb258

## 程式在哪

- `td_state.cpp`：state 版本。
- `td_afterstate.cpp`：afterstate 版本。
- `record_game.cpp`、`render_trace.py`：記錄棋盤，再做成影片。

報告也放在這個資料夾。[選模紀錄](../media/lab1_model_comparison.json)放在 media。

## 怎麼跑

```bash
g++ -O3 -std=c++11 td_state.cpp -o td_state
g++ -O3 -std=c++11 td_afterstate.cpp -o td_afterstate
./td_state
./td_afterstate
```

參數在各程式的 `main()`，執行後會訓練並保存權重。大型 `.bin` 權重沒有放上來。
