# Final — Racecar

這次是讓模型只看影像學會開賽車，在時間內盡量多跑、少撞牆。

從離散動作 PPO 開始，後來改成連續動作，直接控制馬達和轉向。之後也試了多賽道 SAC，以及用額外賽道資訊訓練教師、再讓影像學生模仿的做法。

## 跑起來的樣子

這兩部是連續動作 PPO，各賽道用自己的模型。分數是影片那一場的 `lap + progress - 1`。

### Circle — 1.5370

https://github.com/user-attachments/assets/230d4381-c3ca-416c-82bc-ad8757edf900

### Austria — 3.1718

https://github.com/user-attachments/assets/01cc6809-4e3f-429e-926b-97241c72b6a1

## 程式在哪

- `racing.py`：環境、reward 和連線的基礎版本。
- `racing_v2.py`、`racing_v3.py`：影像處理、離散 PPO 和選模。
- `racing_continuous.py`、`racing_continuous_full_motor.py`：連續動作 PPO。
- `client_demo.py`、`client_demo_official.py`：載入模型，連線跑 Demo。
- `train_*.py`：不同訓練設定與續訓。
- `multitrack_sac*.py`：多賽道 SAC 實驗。
- `privileged_imitation.py`、`vision_student.py`：教師與學生實驗。

Demo 權重在 `demo_models/continuous_full_motor/`。報告在 [report](report)，記錄的是較早的 PPO 版本，後面的實驗還沒補進去。

## 怎麼跑

原本用 Linux/WSL、Python 3.10、Stable-Baselines3 2.3.2 和 PyTorch 2.5.1。完整版本紀錄在 `requirements-tested.lock`。

先把課程環境解壓到 `vendor/final_project_env/`（環境需要另外取得），再從這個資料夾安裝：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-training.txt
```

拿到當次的連線代碼或網址後：

```bash
python client_demo.py --track circle --code ABCDE
python client_demo.py --track austria --code ABCDE
# 也可以直接指定網址
python client_demo.py --track circle --url http://SERVER_IP:PORT
```

Demo 模型只用影像決策，訓練和測試使用 `rgb_array_birds_eye`。教師能讀額外資訊，只用來做訓練實驗。

部分舊腳本會用到本機路徑或沒上傳的訓練紀錄，換電腦時需要調整。
