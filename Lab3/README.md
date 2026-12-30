# Lab 3 — Enduro

讓模型玩 Atari 的賽車遊戲 Enduro，避開其他車並超車。用 CNN 看畫面，搭配 PPO 和 GAE 訓練。

## 跑起來的樣子

這局 **2,345 分**，完整影片大約 30 分鐘。

https://github.com/user-attachments/assets/f9b69bfd-ce51-42cb-b773-c4f0cd8bb3e8

## 程式在哪

- `src/ppo_agent_atari.py`：PPO。
- `src/replay_buffer/gae_replay_buffer.py`：GAE。
- `src/models/atari_model.py`：CNN。
- `report.pdf`：作業報告。

## 怎麼跑

準備好 Atari ROM 後：

```bash
python -m pip install -r src/requirements.txt
python src/main.py --help
python src/main.py --mode train --steps 10000000 --logdir runs/enduro
```

訓練權重沒有放在這裡。
