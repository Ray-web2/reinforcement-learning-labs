# Lab 4 — CarRacing / TD3

遊戲是 **CarRacing**，需要控制方向、油門與煞車，在隨機賽道上行駛。使用 TD3 的雙 Q 網路、延遲策略更新與目標動作平滑學習連續控制。

最高分單場錄影：**933.9 分**，[觀看影片](../media/lab4_carracing_933_9.mp4)。

本目錄保存繳交版本程式與報告。`src/td3_agent_CarRacing.py` 實作 TD3，`src/models/CarRacing_model.py` 定義網路，`src/environment_wrapper/CarRacingEnv.py` 負責環境包裝。

請使用相容的 Python、PyTorch、Gym/Box2D、OpenCV、TensorBoard 環境；入口及可用參數：

```bash
cd src
python main.py --help
```

訓練權重、TensorBoard 原始紀錄與其餘影片留在本機。依賴版本與實驗設定請參閱 `report.pdf`；本次整理沒有重新執行訓練。

## 直接播放

### Lab 4 — CarRacing（933.9 分）

https://github.com/user-attachments/assets/12a20a6f-facd-4996-8ebe-54227bdb70c4
