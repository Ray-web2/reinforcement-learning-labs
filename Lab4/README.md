# Lab 4 — CarRacing

用 TD3 學習連續動作，控制方向、油門和煞車，在隨機賽道上開車。實作了雙 Q 網路、延遲策略更新和目標動作平滑。

## 跑起來的樣子

這局 **933.9 分**。

https://github.com/user-attachments/assets/12a20a6f-facd-4996-8ebe-54227bdb70c4

## 程式在哪

- `src/td3_agent_CarRacing.py`：TD3。
- `src/models/CarRacing_model.py`：神經網路。
- `src/environment_wrapper/CarRacingEnv.py`：環境處理。
- `report.pdf`：作業報告。

## 怎麼跑

準備 PyTorch、Gym/Box2D、OpenCV 和 TensorBoard，再查看執行參數：

```bash
cd src
python main.py --help
```

詳細設定在報告裡，訓練權重沒有放上來。
