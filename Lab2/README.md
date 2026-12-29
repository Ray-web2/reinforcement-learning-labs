# Lab 2 — Atari Ms. Pac-Man / DQN

遊戲是 **Ms. Pac-Man**，目標是吃豆子得分並避開鬼。使用 CNN 擷取畫面特徵，搭配 DQN、Double DQN、Dueling 網路與經驗回放學習動作。

`src/main.py` 的 config 控制訓練、測試與參數；`dqn_agent_atari.py` 實作更新，`models/atari_model.py` 定義網路。包含 DQN、Double DQN、Dueling 設定與平行環境配置。

在相容的 Python / PyTorch / Atari 環境中執行：

```bash
cd src
python main.py
```

預設會訓練。測試請在 config 設定 `mode='test'` 和有效的 `checkpoint`。需自行安裝程式所用 Gym/Atari、PyTorch、NumPy、TensorBoard 等依賴及合法取得 ROM；原繳交檔未提供鎖定版本的依賴清單。本次上傳沒有重新執行長時間訓練。
