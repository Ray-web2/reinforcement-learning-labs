# Reinforcement Learning Labs and Final Project

315552041 何雨叡

| 目錄 | 主題 | 內容 |
| --- | --- | --- |
| [Lab1](Lab1) | 2048：TD state / afterstate learning | C++ 程式、報告 |
| [Lab2](Lab2) | Atari Ms. Pac-Man：DQN、Double DQN、Dueling DQN | Python 程式、報告 |
| [Lab3](Lab3) | Atari Enduro：PPO、GAE | 已檢查繳交版本的程式與報告 |
| [Lab4](Lab4) | CarRacing：TD3 | Python 程式、報告 |
| [Final](Final) | 賽車：PPO、連續控制、多賽道 SAC、教師／學生實驗 | 程式、既有報告、兩個 Demo 權重 |

## 遊戲與實作方法

| 作業 | 遊戲在玩什麼？ | 怎麼實作？ |
| --- | --- | --- |
| Lab 1 | **2048**：移動方塊、合併相同數字，累積分數。 | 用 TD learning 更新棋盤價值，比較以「目前狀態」和「動作後狀態」學習的差異。 |
| Lab 2 | **Ms. Pac-Man**：吃豆子得分，同時避開鬼。 | 用 CNN 讀取遊戲影像，搭配 DQN、Double DQN、Dueling 網路與經驗回放學習動作。 |
| Lab 3 | **Enduro**：在不同路況下駕駛，持續超越其他車輛。 | 用 CNN + PPO 學習策略，搭配 GAE 估計動作的優勢，限制每次策略更新的幅度。 |
| Lab 4 | **CarRacing**：控制方向、油門與煞車，沿隨機賽道前進。 | 用 TD3 學習連續控制，透過雙 Q 網路、延遲策略更新及目標動作平滑改善訓練。 |
| Final | **Racecar**：在 Circle、Austria 等賽道中，於時間限制內盡量前進並避免撞牆。 | 主要 Demo 使用 CNN + 連續動作 PPO；另實驗多賽道 SAC 與教師／學生模仿學習。 |

## 模型示範與高分錄影

Lab 1、2 使用比較後選出的最佳候選模型重新錄製；其餘為目前可核對紀錄的高分影片。表格列的是**展示單場分數**，不是平均分數。下方影片可直接點擊播放，表格另保留原始影片連結。

| 作業／賽道 | 單場分數 | 原始影片 |
| --- | ---: | --- |
| Lab 1 — 2048 | 120648（最大方塊 8192） | [觀看 TD-afterstate 影片（約 6 分鐘）](media/lab1_2048_120648.mp4) |
| Lab 2 — Ms. Pac-Man | 7630 | [觀看 DQN 影片（約 79 秒）](media/lab2_mspacman_7630.mp4) |
| Lab 3 — Enduro | 2345 | [觀看完整影片（約 30 分鐘）](media/lab3_enduro_2345.mp4) |
| Lab 4 — CarRacing | 933.9 | [觀看影片（約 13 秒）](media/lab4_carracing_933_9.mp4) |
| Final — Circle | 1.5370 | [觀看影片（約 25 秒）](media/final_circle_1_5370.mp4) |
| Final — Austria | 3.1718 | [觀看影片（約 100 秒）](media/final_austria_3_1718.mp4) |

Lab 1 比較六份權重各 200 局後，選取平均 44,315.26 分的 TD-afterstate 模型，展示其最高分一局；畫面由實際棋盤軌跡呈現，每秒 12 步。Lab 2 選用歷史驗證平均最高的 DQN 權重，再錄五場、展示其中最高分。選模及本次成績見 [Lab 1](media/lab1_model_comparison.json)、[Lab 2](media/lab2_recording_results.json)。Final 分數為 `lap + progress - 1`，不是百分制；影片中的全圖為觀看用畫面，Demo 模型仍以觀測影像決策。Circle 錄影已調整播放速度以對齊約 25 秒的環境時間。成績依據及影片雜湊保存在 [scores.json](media/scores.json)。

### Lab 1 — 2048（120,648 分）

https://github.com/user-attachments/assets/f72c2f23-81f4-44af-877f-70a79a9cb258

### Lab 2 — Ms. Pac-Man（7,630 分）

https://github.com/user-attachments/assets/e57759cb-5c99-47be-b5ed-5e9c194159a2

### Lab 3 — Enduro（2,345 分）

https://github.com/user-attachments/assets/f9b69bfd-ce51-42cb-b773-c4f0cd8bb3e8

### Lab 4 — CarRacing（933.9 分）

https://github.com/user-attachments/assets/12a20a6f-facd-4996-8ebe-54227bdb70c4

### Final — Circle（1.5370）

https://github.com/user-attachments/assets/230d4381-c3ca-416c-82bc-ad8757edf900

### Final — Austria（3.1718）

https://github.com/user-attachments/assets/01cc6809-4e3f-429e-926b-97241c72b6a1

各作業使用獨立環境，請查看各目錄的 README。這是作業與研究程式的整理備份，並非所有實驗共用單一安裝環境。

## 收錄範圍

- Lab 1、2、4 取自現有繳交壓縮檔；Lab 3 使用 `submission_checked` 中的版本。
- Final 保留原有繳交報告，沒有將後續 SAC 或教師／學生實驗改寫成報告結果。
- Final 的 Demo 權重是啟動程式目前指定且有 SHA-256 驗證的版本，不代表已重新比較所有後續實驗。
- 不收錄虛擬環境、replay buffer、完整訓練紀錄、其餘錄影及 Lab 1 大型 `.bin` 權重。這些原始檔仍保留在本機。
- 課程環境、Atari ROM 與第三方資料需另依授權取得；來源與既有版權註記保留於程式中。本 repository 未新增統一的開源授權。
