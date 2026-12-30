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

## 最佳候選模型示範

[觀看 120,648 分影片，最大方塊 8192](../media/lab1_2048_120648.mp4)。以相同 200 個種子比較六份已保存權重，TD-afterstate 候選模型平均分數最高（44,315.26）；影片展示該模型最高的一局。這是有限測試下的選模結果，不表示所有隨機局都能達到相同分數。

`record_game.cpp` 直接使用原作業的策略與棋盤邏輯，只載入權重，不訓練或存回權重；`render_trace.py` 將實際記錄的棋盤轉成影片（每秒 12 步，無刪減步數）。原始軌跡與比較紀錄在 `media/`。

```bash
g++ -O3 -std=c++11 record_game.cpp -o record_game
./record_game /path/to/td_afterstate.bin evaluation 200 2027
python -m pip install pillow numpy imageio imageio-ffmpeg
python render_trace.py evaluation_best_trace.jsonl evaluation.mp4 --method TD-afterstate
```

比較 state 策略時，編譯加入 `-DRECORD_STATE` 並使用對應的 state 權重。權重 SHA-256 記錄在 [選模結果](../media/lab1_model_comparison.json)。

## 直接播放

### Lab 1 — 2048（120,648 分）

https://github.com/user-attachments/assets/f72c2f23-81f4-44af-877f-70a79a9cb258
