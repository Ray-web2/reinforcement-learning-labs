# Reinforcement Learning

記錄這門課做過的幾個小遊戲和賽車專題，放一些程式、報告，還有訓練出來的成果。

下面的影片可以直接播放，分數是影片那一局的成績。

## [Lab 1 — 2048](Lab1)

讓模型學著合併方塊，用 TD learning 比較 state 和 afterstate 的做法。這局用的是 afterstate，拿到 **120,648 分**，最大方塊是 **8192**。

https://github.com/user-attachments/assets/f72c2f23-81f4-44af-877f-70a79a9cb258

## [Lab 2 — Ms. Pac-Man](Lab2)

吃豆子、躲鬼。試了 DQN、Double DQN 和 Dueling DQN，用 CNN 讀遊戲畫面。這部是 DQN 跑的 **7,630 分**。

https://github.com/user-attachments/assets/e57759cb-5c99-47be-b5ed-5e9c194159a2

## [Lab 3 — Enduro](Lab3)

讓車子避開其他車、一直往前超車，用的是 PPO + GAE。這局 **2,345 分**，完整影片大約 30 分鐘。

https://github.com/user-attachments/assets/f9b69bfd-ce51-42cb-b773-c4f0cd8bb3e8

## [Lab 4 — CarRacing](Lab4)

用 TD3 學習控制方向、油門和煞車，在隨機賽道上開車。這局 **933.9 分**。

https://github.com/user-attachments/assets/12a20a6f-facd-4996-8ebe-54227bdb70c4

## [Final — Racecar](Final)

從影像學習開賽車，一開始做離散動作 PPO，後來改成連續動作。也試了多賽道 SAC，以及先訓練教師、再讓學生模仿的做法。

下面兩部是連續動作 PPO 的成果。分數用 `lap + progress - 1` 計算。

### Circle — 1.5370

https://github.com/user-attachments/assets/230d4381-c3ca-416c-82bc-ad8757edf900

### Austria — 3.1718

https://github.com/user-attachments/assets/01cc6809-4e3f-429e-926b-97241c72b6a1

---

程式和報告放在各作業資料夾，錄影與成績紀錄放在 [media](media)。各作業的環境不同，執行方式寫在各自的 README。
