# 第二版方法與研究依據

## 實測診斷

舊 Circle 最後模型在新版環境連續 300 步輸出 motor=-1，平均速度約 0.00167 m/s。舊 Austria 最後模型在 181 步內幾乎輸出固定 motor=0.0524、steering=-0.0268。這支持策略退化的判斷，但不單獨證明哪個超參數造成退化。

更正先前說明：助教 MotorCompetition 的負 motor 是煞車（targetVelocity=0），不是倒車。

## 查閱來源

- [SB3 2.3.2 PPO 官方文件](https://stable-baselines3.readthedocs.io/en/v2.3.2/modules/ppo.html)：支援離散動作；建議先試 frame stacking；target_kl 可限制過大更新。
- [SB3 RL Tips](https://stable-baselines3.readthedocs.io/en/v2.3.2/guide/rl_tips.html)：獨立評估、處理觀測／動作表示、超參數與多 seed 實驗的重要性。
- [PPO 原始論文](https://arxiv.org/abs/1707.06347)：策略更新與 clipped surrogate objective。
- [SB3 向量環境文件](https://stable-baselines3.readthedocs.io/en/v2.3.2/guide/vec_envs.html)：歷史堆疊與獨立環境。此專案因原環境使用全域 PyBullet 連線，以不同 process 隔離訓練與評估。

以下具體控制組合、reward 係數與課程設計是針對本作業的工程假設，並非論文保證有效的參數。

## 第二版變更

1. 單張 RGB 改為四張 84×84 灰階影像歷史。只使用已收到的競賽影像，沒有加入位置或速度作為模型輸入。
2. PPO categorical policy 在 24 個控制組合中選擇：三種正 motor × 七種轉向，另加三種煞車轉向。轉向範圍仍涵蓋 ±1；油門上限暫設 0.35，較保守，可能限制最佳圈速。
3. 每個決策維持四個模擬步（約 0.08 秒）。訓練、評估、HTTP client 共用同樣的影像採樣與控制節奏；單元測試核對輸入歷史一致。這是 action repeat，不是預錄賽道動作。
4. 訓練 reward = 300 × 有方向進度差 - 每幀 0.002 - 碰撞 2；復活跳躍不獎勵。取消第一版的動作變化懲罰。
5. 訓練課程：第一次碰撞即結束，或 200 幀未增加足夠進度即結束並罰 2。只有訓練改變終止規則；評估及 Demo 使用完整助教原始規則，Austria 仍可復活、依原規則扣時。
6. PPO learning rate 1e-4、epochs 5、clip 0.15、target KL 0.02、entropy 0.02、gamma 0.995、rollout 1024、batch 128。讓更新較保守，並保留探索。
7. 每 25,000 個決策以原始環境做五回合驗證，TensorBoard 加入 official_score_mean、collision_fraction、stationary_fraction。每次保存 checkpoint，保留最高驗證分數模型。

## 訓練預算及限制

每張地圖從新模型訓練 500,000 個決策步，補足 rollout 後是 500,736；每個決策最多四個環境步，因此最多約 200 萬環境步，實際會因終止提早而略少。不能直接把這個決策步數與第一版逐幀步數比較；status.json 另記 environment_frames。

固定 seed 42 訓練，驗證 seed 1000–1004。目前仍以 grid 起點訓練，未做隨機起點課程。未跑多訓練 seed 或保留測試集前，不宣稱穩定泛化。多項變更同時存在，不能把改善單獨歸因於其中一項；正式報告仍應做消融比較。

## 使用方式

WSL 中用 `/tmp/codex-racecar-20261118/venv/bin/python` 執行：

```bash
python racing_v2.py train --track circle --steps 500000 --out runs/my_circle_v2
python racing_v2.py evaluate --track circle --model runs/my_circle_v2/best_model.zip --seed 2000 --episodes 10 --out results/circle_v2_test.csv
python racing_v2.py client --model runs/my_circle_v2/best_model.zip --url http://SERVER:PORT
```

第二版模型必須使用 racing_v2.py client；不可用第一版 racing.py client，因為影像前處理與動作表示不同。每次 server 新回合請重新啟動 client 以清除影像歷史。

TensorBoard 可將 logdir 設為整個 runs 目錄。長訓練每張地圖維持單一連續 run，避免第一版每階段切開紀錄；驗證過程不計入訓練步數。

## 本次驗證紀錄
7 項測試通過，包含影像歷史與 HTTP 控制節奏一致、訓練停滯終止不影響評估、碰撞不產生傳送獎勵。助教原始 Flask server 的完整回合連線測試通過。
各賽道完成 4,096 決策步 pilot（約 1.6 萬環境步），以五個固定 seed 評估：
- circle: 平均分數 0.1033。
- austria: 平均分數 0.0699。

Pilot 只證實訓練、儲存、評估流程可用，尚未優於舊最佳模型；不能宣稱方法已獲改善。正式長訓練從新模型開始，舊模型及 pilot 均保留。
