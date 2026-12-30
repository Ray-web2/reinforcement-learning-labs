# Lab 2 — Ms. Pac-Man

讓模型看遊戲畫面，學著吃豆子和躲鬼。用了 CNN 和經驗回放，試了 DQN、Double DQN、Dueling DQN。

## 跑起來的樣子

這部用的是 DQN，重錄五場裡最高的一場，**7,630 分**。

https://github.com/user-attachments/assets/e57759cb-5c99-47be-b5ed-5e9c194159a2

## 程式在哪

- `src/main.py`：訓練、測試與參數設定。
- `src/dqn_agent_atari.py`：DQN 更新。
- `src/models/atari_model.py`：神經網路。
- `record_best.py`：載入權重錄影。

報告放在這個資料夾，[錄影成績](../media/lab2_recording_results.json)放在 media。

## 怎麼跑

先準備 PyTorch、Gym/Atari、NumPy、TensorBoard 和 Atari ROM，再執行：

```bash
cd src
python main.py
```

預設是訓練。要測試，在 config 改成 `mode='test'`，並指定 `checkpoint` 權重路徑。
