# Final — Racing Reinforcement Learning

遊戲是在時間限制內完成盡可能多的賽道路程並避免撞牆。主要 Demo 使用 CNN + 連續動作 PPO，從影像預測馬達與轉向；多賽道 SAC、教師／學生方法為後續實驗。

目前可核對紀錄的最高分單場影片：[Circle — 1.5370](../media/final_circle_1_5370.mp4)、[Austria — 3.1718](../media/final_austria_3_1718.mp4)。分數採 `lap + progress - 1`，並非平均表現。

## 程式與方法

| 檔案 | 用途 |
| --- | --- |
| `racing.py` | 環境建立、原始 PPO 基準、自訂 reward、HTTP client |
| `racing_v2.py` / `racing_v3.py` | 影像處理、離散 PPO、訓練及選模 |
| `racing_continuous.py` / `racing_continuous_full_motor.py` | 連續動作 PPO 與完整 motor 範圍 |
| `client_demo.py` / `client_demo_official.py` | 載入已驗證模型及 Demo 連線 |
| `train_*.py` | 續訓與不同訓練設定 |
| `multitrack_sac*.py` | 多賽道共用 SAC 模型實驗 |
| `privileged_imitation.py` / `vision_student.py` | 使用額外狀態的教師及影像學生實驗 |
| `test_*.py` | 各版本的檢查程式 |

`report/report.pdf` 為既有繳交報告，`report/report.docx` 為可編輯檔。報告描述較早的 PPO 實驗，未更新成後續多賽道或模仿學習結果。方法筆記保留研究過程；其中本機實驗路徑、歷史狀態及舊執行方式不代表本 repository 已附上相應輸出。

## 環境

Final 與各 Lab 使用不同依賴。原訓練環境使用 Linux/WSL、Python 3.10、Stable-Baselines3 2.3.2、PyTorch 2.5.1；`requirements-tested.lock` 保存既有版本紀錄。

本 repository 不重複散布課程提供的完整賽車環境。請將已合法取得的新版 `final_project_env.zip` 解壓至 `vendor/final_project_env/`，確認其中有 `server.py`、`requirements.txt`、`racecar_gym/`、`models/`、`scenarios/`，再從 Final 目錄安裝：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-training.txt
```

訓練與測試使用 `render_mode="rgb_array_birds_eye"`。教師實驗可以讀取額外環境狀態，不能直接作為僅允許影像輸入的 Demo agent；學生實驗也不代表已通過評估。

## Demo

目前收錄兩個各自對應地圖的連續動作 PPO 權重，位於 `demo_models/continuous_full_motor/`。`client_demo.py` 會檢查 manifest 中的 SHA-256，模型只根據輸入影像決策。

在 Final 目錄，啟用已安裝依賴的 Python 環境：

```bash
python client_demo.py --track circle --code ABCDE
python client_demo.py --track austria --code ABCDE
# 或使用實際提供的伺服器網址：
python client_demo.py --track circle --url http://SERVER_IP:PORT
```

每一場使用當次提供的連線資訊。原有 PowerShell 與排程腳本保留本機 WSL Python 路徑；換電腦時請調整路徑，或直接使用以上 Python 指令。

`audit_*`、`diagnose_*`、錄影與報告建置工具中可能引用未收錄的歷史訓練輸出，屬研究備份，不保證在乾淨 checkout 中直接執行。所有既有程式保留原始邏輯，本次整理未重跑模型評估。

## 直接播放

### Final — Circle（1.5370）

https://github.com/user-attachments/assets/230d4381-c3ca-416c-82bc-ad8757edf900

### Final — Austria（3.1718）

https://github.com/user-attachments/assets/01cc6809-4e3f-429e-926b-97241c72b6a1
