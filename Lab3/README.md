# Lab 3 — Atari Enduro / PPO

遊戲是 **Enduro**，透過控制賽車超越其他車輛得分。使用 CNN + PPO 學習策略，搭配 GAE 估計優勢。

最高分單場錄影：**2345 分**，[觀看影片（約 30 分鐘）](../media/lab3_enduro_2345.mp4)。

本目錄採用已檢查繳交壓縮檔中的程式與 `report.pdf`，不使用早期 DRAFT 壓縮檔。額外附上工作目錄既有的依賴清單。

主要檔案：`src/ppo_agent_atari.py`（PPO）、`src/replay_buffer/gae_replay_buffer.py`（GAE）、`src/models/atari_model.py`（CNN）。

使用獨立 Python 環境安裝依賴後查看入口參數：

```bash
python -m pip install -r src/requirements.txt
python src/main.py --help
python src/main.py --mode train --steps 10000000 --logdir runs/enduro
```

Atari ROM 需依其授權取得；訓練權重及其餘錄影未包含於 repository。

## 直接播放

### Lab 3 — Enduro（2,345 分）

https://github.com/user-attachments/assets/f9b69bfd-ce51-42cb-b773-c4f0cd8bb3e8
