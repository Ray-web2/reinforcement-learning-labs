# Lab 2 — Atari Ms. Pac-Man / DQN

遊戲是 **Ms. Pac-Man**，目標是吃豆子得分並避開鬼。使用 CNN 擷取畫面特徵，搭配 DQN、Double DQN、Dueling 網路與經驗回放學習動作。

`src/main.py` 的 config 控制訓練、測試與參數；`dqn_agent_atari.py` 實作更新，`models/atari_model.py` 定義網路。包含 DQN、Double DQN、Dueling 設定與平行環境配置。

在相容的 Python / PyTorch / Atari 環境中執行：

```bash
cd src
python main.py
```

預設會訓練。測試請在 config 設定 `mode='test'` 和有效的 `checkpoint`。需自行安裝程式所用 Gym/Atari、PyTorch、NumPy、TensorBoard 等依賴及合法取得 ROM；原繳交檔未提供鎖定版本的依賴清單。本次上傳沒有重新執行長時間訓練。

## 最佳候選模型示範

[觀看 DQN — 7630 分影片](../media/lab2_mspacman_7630.mp4)。在完成的四組 Ms. Pac-Man 實驗中，普通 DQN 最佳 checkpoint 的歷史五局驗證平均最高（6090 分），因此選用該權重重新錄製五局。此次五局為 5350、7630、4990、5240、2730 分，展示其中最高分一局，並非平均成績。

`record_best.py` 使用原作業的網路與動作決策，維持 epsilon=0.01，只將環境設定為 `rgb_array` 以保存畫面；每局檢查權重沒有改變。安裝原作業依賴及 `imageio imageio-ffmpeg` 後：

```bash
python record_best.py --weights /path/to/best.pth --out recording --episodes 5 --seed 20000
```

請使用新的輸出目錄。選模紀錄、權重 SHA-256 及各局結果見 [錄影結果](../media/lab2_recording_results.json)。

## 直接播放

### Lab 2 — Ms. Pac-Man（7,630 分）

https://github.com/user-attachments/assets/e57759cb-5c99-47be-b5ed-5e9c194159a2
