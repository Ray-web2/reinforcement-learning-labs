"""Build the evidence-based Chinese course report; no training or evaluation mutation."""
from pathlib import Path
import json,csv,html
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'report';OUT.mkdir(exist_ok=True)
ASSETS=OUT/'assets';ASSETS.mkdir(exist_ok=True)
pdfmetrics.registerFont(TTFont('CJK','C:/Windows/Fonts/msjh.ttc',subfontIndex=0))
pdfmetrics.registerFont(TTFont('CJK-Bold','C:/Windows/Fonts/msjhbd.ttc',subfontIndex=0))
pdfmetrics.registerFontFamily('CJK',normal='CJK',bold='CJK-Bold')
INK=colors.HexColor('#162B40');ACC=colors.HexColor('#176B84');PALE=colors.HexColor('#EDF5F8')
styles={
 'body':ParagraphStyle('body',fontName='CJK',fontSize=10,leading=16,spaceAfter=8,wordWrap='CJK',textColor=INK),
 'h1':ParagraphStyle('h1',fontName='CJK-Bold',fontSize=18,leading=25,spaceAfter=16,textColor=INK,wordWrap='CJK'),
 'h2':ParagraphStyle('h2',fontName='CJK-Bold',fontSize=11.5,leading=18,spaceBefore=9,spaceAfter=6,textColor=ACC,wordWrap='CJK'),
 'small':ParagraphStyle('small',fontName='CJK',fontSize=8.3,leading=12.5,spaceAfter=7,wordWrap='CJK',textColor=colors.HexColor('#4F6070')),
 'cell':ParagraphStyle('cell',fontName='CJK',fontSize=9,leading=13,wordWrap='CJK',textColor=INK),
 'title':ParagraphStyle('title',fontName='CJK-Bold',fontSize=29,leading=39,spaceAfter=20,textColor=INK,wordWrap='CJK')}
story=[];source=[]
def p(text,kind='body'):
    story.append(Paragraph(text,styles[kind]));source.append(dict(type=kind,text=text))
def title(n,text):
    if story:story.append(PageBreak())
    p(f'{n:02d}  {text}','h1')
def table(headers,rows,widths=None):
    data=[[Paragraph(str(c),styles['cell']) for c in row] for row in [headers]+rows]
    t=Table(data,colWidths=widths or [505/len(headers)]*len(headers),hAlign='LEFT',repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),PALE),('VALIGN',(0,0),(-1,-1),'TOP'),
        ('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),
        ('LINEBELOW',(0,0),(-1,0),.7,ACC),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#D5DEE6'))]))
    story.extend([t,Spacer(1,10)]);source.append(dict(type='table',headers=headers,rows=rows))
def fig(path,width=505):
    from PIL import Image as PILImage
    with PILImage.open(path) as im:w,h=im.size
    story.extend([Image(str(path),width=width,height=width*h/w),Spacer(1,6)])
    source.append(dict(type='figure',path=str(path)))

p('Selected Topics in Reinforcement Learning','small')
story.append(Spacer(1,30))
p('以視覺 PPO 學習<br/>雙賽道賽車控制','title')
p('Final Project Report | Circle_cw 與 Austria','h2')
p('學號：110321002　　姓名：何雨叡')
p('報告資料截點：2026 年 12 月 2 日；目前版本供審閱。')
p('摘要','h2')
p('本專案以助教提供的攝影機影像作為唯一策略輸入，使用 Stable-Baselines3 的 Proximal Policy Optimization（PPO）訓練兩個獨立賽車模型。核心設計為四張灰階影像堆疊、24 種離散控制、四幀動作重複、進度導向獎勵，以及混合正常／隨機起點的接續訓練。')
p('研究重點不只在延長訓練，而在觀察策略退步、保存最佳檢查點、分析碰撞與修正評估流程。診斷發現連續 reset 與重新建立物理世界會產生不同初始狀態，因此主要結果改採每回合獨立程序的新環境測試。')
table(['主要結果：每張地圖 20 個新 seed','Circle','Austria'],[
 ['新候選平均環境分數','1.381','2.796'],['全程無碰撞','20/20','18/20'],
 ['無碰撞完整前進至少一圈','20/20','19/20'],['無碰撞完整前進至少兩圈','0/20','19/20']], [285,110,110])
p('結果顯示 Circle 已有穩定完圈能力；Austria 多數回合接近三圈，但仍有首圈碰撞的例外。這些是本地測試，不是正式 Demo 成績或排名；兩張地圖使用不同權重，不主張同模型加分。')
p('閱讀導引','h2')
p('方法介紹：第 2-3 頁；實驗設計與實作：第 4-5 頁；比較與評估：第 6-9 頁；挑戰、學習與未來工作：第 10 頁；重現方式與參考資料：第 11 頁。','small')

title(2,'方法介紹：PPO 與影像策略')
p('任務設定與方法選擇','h2')
p('輸入是單張 3×128×128 RGB 影像；輸出為 motor、steering，範圍皆為 [-1,1]。Circle 環境時間為 25 秒且碰撞結束；Austria 為 100 秒，允許恢復但碰撞扣除剩餘時間。評估使用助教新版環境，而非原始 GitHub 環境。[1]')
p('兩張地圖皆採 CNN-PPO。Circle 著重連續彎道的穩定控制；Austria 路線更複雜、回合較長，另以起點變化增加路段覆蓋。使用相同架構但分開權重，避免單一模型同時適應兩圖的額外難度；目前未測試共享模型。')
p('PPO 是 on-policy actor-critic 方法。Actor 輸出動作分布，critic 估計狀態價值；收集 rollout 後，以優勢估計與 clipping 限制策略更新。概念上的目標為 E[min(r×A, clip(r,1-e,1+e)×A)]，r 為新舊策略機率比、A 為優勢、e 為 clipping 範圍。實際更新由 SB3 執行，並非自行重寫 PPO。[2][3]')
p('影像與動作流程','h2')
p('影像先由 CHW 轉 HWC，轉灰階並縮成 84×84；每四個環境步更新一次影像歷史，堆疊最近四個決策時刻的畫面。第一次以同一張影像填滿歷史。這些歷史約涵蓋 0.24 秒，有助於間接辨識移動，但模型不直接接收速度或座標。SB3 的影像政策再將像素正規化。')
table(['層／處理','輸出形狀或設定'],[
 ['輸入','4×84×84 灰階歷史'],['Conv1 + ReLU','32 通道，kernel 8，stride 4 → 32×20×20'],
 ['Conv2 + ReLU','64 通道，kernel 4，stride 2 → 64×9×9'],['Conv3 + ReLU','64 通道，kernel 3，stride 1 → 64×7×7'],
 ['Flatten → Linear → ReLU','3136 → 256，共享特徵'],['Actor / critic','Linear 256→24 logits / Linear 256→1'],
 ['實測參數量','887,481；SB3 NatureCNN 預設架構，features_dim=256']], [155,350])
p('表 1：由實際載入的新候選模型核對。Actor 與 critic 共用特徵抽取器，不把程式列印出的多個參照誤算成三套 CNN。PPO 支援離散動作，因此使用動作表不代表改用了 DQN。','small')

title(3,'動作與 reward 設計')
p('24 種控制與四幀重複','h2')
p('前進控制以 motor∈{0.05,0.15,0.35}、steering∈{-1,-0.65,-0.3,0,0.3,0.65,1} 組成 21 種；再加入 motor=-0.2 搭配三種轉向的煞車控制，共 24 種。負 motor 在此環境代表煞車，不是倒車。PPO 選出動作編號，再由 ACTIONS 查表。')
p('每次決策最多維持四個環境步，每步 0.02 秒，約每 0.08 秒重新決策；若環境先終止就停止。Demo 的 ServerAgent 使用相同節奏與影像採樣。此設計降低決策頻率，但可能犧牲急彎修正反應，需列為後續比較項目。')
p('以進度差為核心的訓練獎勵','h2')
p('先定義 S(t)=lap(t)+progress(t)-1，d(t)=S(t)-S(t-1)。若發生碰撞或 |d(t)|≥0.1，將有效進度設為 0，避免復活傳送取得獎勵；否則有效進度為 d(t)。每個環境步的獎勵為：')
table(['訓練公式','意義'],[
 ['r(t)=300×有效進度 - 0.002 - 2×碰撞指標','前進加分、倒退扣分；加入小時間成本與碰撞成本'],
 ['停滯終止時額外 -2','未能持續建立新進度時，避免訓練資源耗在停車策略'],
 ['四步 reward 相加','PPO 每個決策步收到最多四個環境步的獎勵總和']], [265,240])
p('例如單步進度增加 0.001 且未碰撞，獎勵為 0.298。程式以 high-water progress 判斷停滯：每次比紀錄增加超過 0.0005 才清零計數；200 個環境步沒有這種改善即停止，約四秒。訓練回合也在首次碰撞時終止。')
p('訓練與評分必須分開','h2')
p('上述提前終止、reward shaping 只存在於訓練 wrapper。Demo 不使用訓練獎勵，仍由助教環境決定終止與最終 S。Austria 官方扣時為 30+10×Σv²，其中 v 包含三個線速度與三個角速度分量，不只是車速。')
p('本設計沒有直接獎勵車道中央、低轉向變化或安全距離。增加前進獎勵可能學到積極但脆弱的路線，所以另用碰撞率與完整圈數評估。碰撞即重置的訓練也沒有直接學習官方恢復後的駕駛行為，是一項限制。')
p('策略只讀影像；進度、速度等環境資訊僅用於 reward 或外部診斷。沒有預錄動作序列，也沒有依賽道座標寫 if-else 轉向控制。')

title(4,'實驗設計與實作：訓練設定')
table(['參數','V2 初訓','混合起點接續','低學習率實驗'],[
 ['演算法／政策','PPO / CnnPolicy','相同','相同'],['learning rate','1e-4','2.5e-5','1e-5'],
 ['rollout / batch','1024 / 128','相同','相同'],['epochs / gamma / GAE lambda','5 / .995 / .95','相同','相同'],
 ['clip range / target KL','.15 / .02','相同','相同'],['entropy coefficient','.02','.005','.005'],
 ['features_dim / action repeat','256 / 4','相同','相同'],['訓練 seed','42','73','73'],
 ['Circle 隨機起點比例','0%','15%','15%'],['Austria 隨機起點比例','0%','先試 40%，後用 10%','10%'],
 ['驗證頻率（決策步）','25,000','長訓練 50,000','50,000']], [174,110,111,110])
p('表 2：主要設定；短期篩選另每 8,192 步驗證，受控 A/B 則固定 32,768 步後比較。當動作提早終止時，一個決策不一定對應四個環境步，不能把兩種步數混用。')
p('訓練與紀錄','h2')
p('每張地圖使用獨立程序與模型，GPU 訓練、CPU deterministic 驗證。長訓練以 24 小時經過時間控制，包含定期驗證；從保存權重與 optimizer 接續，但模擬器及 seed 重新初始化，不是逐位元恢復原 rollout。定期保留 checkpoint、best_model、final_model，並寫入 CSV、JSON 與 TensorBoard。')
p('TensorBoard 記錄 episode reward、長度、policy/value loss、entropy、approximate KL、learning rate，以及正常／隨機起點的分數與碰撞。訓練 reward 不能代替官方分數，loss 下降也不能單獨代表駕駛變好。')
p('軟體與硬體','h2')
p('Windows 主機＋WSL Ubuntu 24.04，Python 3.10，NVIDIA GeForce RTX 4060。核對版本：PyTorch 2.5.1、Stable-Baselines3 2.3.2、Gymnasium 0.28.1、PyBullet 3.1.7、NumPy 1.25.2、OpenCV 4.8.1.78、TensorBoard 2.17.1、Matplotlib 3.8.0。HTTP client 使用 requests；環境 server 使用 Flask。詳細依賴保留於 requirements-tested.lock。')
p('模型、影像前處理、reward wrapper 與 client 分工於 racing.py、racing_v2.py、racing_v3.py；train_low_lr.py 控制後續低學習率實驗。套件負責 PPO 核心與預設 CNN，專案負責任務設計、訓練流程及評估。[3]')

title(5,'實驗設計：比較與資料分離')
p('實驗問題','h2')
p('Q1：影像歷史與離散控制等設計，能否改善早期策略停滯？Q2：短期退步是否代表方法無效？Q3：混合起點與較低學習率能否增加穩定性？Q4：重設環境的方式是否影響評估？')
table(['階段','目的與實作','可支持的比較'],[
 ['V1 → V2','單張 RGB／連續控制，改為四張灰階／24 動作；reward 與 PPO 設定亦改變','歷史版本比較；不能隔離單一設計效果'],
 ['混合起點短訓練','Austria 40% 隨機起點，最多 32,768 決策步','早期診斷，不足以否定長期潛力'],
 ['Austria A/B','皆 10% 隨機起點、相同起始模型／seed／32,768 步；碰撞成本 2 vs 6','單一訓練 seed 的等決策預算比較'],
 ['多輪 24 小時接續','固定設定觀察恢復與後期退步，保存中途檢查點','時間曲線；多輪並非獨立重複試驗'],
 ['低學習率接續','1e-5＋每回合新環境驗證','同時更動評估協定，不能把差異全歸因學習率']], [105,220,180])
p('驗證 seed 與測試 seed','h2')
p('選模使用 grid 1000-1004、random 5000-5004。較早測試使用 2000-2019；11/27 以 6000-6019 比較後進行失敗診斷，因此這批不能再當作未見的最終測試。主要結果使用 8000-8019，模型在測試前固定並保存 SHA-256，各版本使用相同 seed 配對。')
p('主要測試每回合啟動獨立 Python 程序，建立助教原始環境、正常 grid 起點，保留原動作噪音：motor 標準差 .001、steering .01，再 clip 至 [-1,1]。這貼近重啟 server 的環境生命週期，但不測量網路延遲，也不涵蓋助教可能額外調高的噪音或改變起點。[1]')
p('完整一圈定義為首次碰撞前，自實際起點的淨進度至少 1；兩圈至少 2。另記錄全回合碰撞、低進度（終局淨進度 < .1）、靜止比例。隨機起點比較淨進度，避免把初始進度當作模型跑出的成果。')
p('本報告的主要新候選固定為 11/24 接續訓練的最佳權重，也是 11/27 錄影與現有 Demo client 的模型。11/29 之後的候選尚無同等新測試證據，不替換主要結果。')

title(6,'主要評估：每回合全新環境')
table(['模型','平均分數 ± SD','碰撞','無碰撞 ≥1圈','無碰撞 ≥2圈'],[
 ['Circle 原 Demo','1.346 ± .047','0/20','20/20','0/20'],['Circle 新候選','1.381 ± .011','0/20','20/20','0/20'],
 ['Austria 原 Demo','2.466 ± .750','5/20','18/20','17/20'],['Austria 新候選','2.796 ± .494','2/20','19/20','19/20']], [110,135,70,95,95])
p('表 3：每列 20 回合，seed 8000-8019；四組皆沒有終局淨進度 < .1 的回合。SD 為回合間樣本標準差。[D1]','small')
fig(ROOT/'fresh_heldout_20261129/paired_scores.png')
p('圖 1：每條線連結同一 seed 的新舊分數，避免只比較平均而忽略少數大失敗。','small')
p('Circle 新候選在 18/20 個 seed 分數較高，平均差 +0.0345；以 10,000 次配對 bootstrap 得到 95% 區間 [0.0179,0.0578]。這批測試支持小幅改善，兩者皆已穩定完圈。')
p('Austria 新候選在 19/20 個 seed 分數較高，平均差 +0.3306，但區間 [-0.0790,0.7374] 仍包含 0。不能宣稱平均改善已確定。新模型的 seed 8003 在 98.04 秒、完成兩圈後碰撞；8019 在 24.46 秒首圈碰撞。')
p('結果支持新候選作為 Demo 優先選擇，但 20 回合不是保證成功，單一模型的多個環境 seed 也不能代替多個獨立訓練 seed。模型比較應報告不確定性，而非只展示最好影片。[4]')

title(7,'方法比較：成功與失敗實驗')
p('早期版本比較','h2')
table(['版本','Circle 平均分數','Austria 平均分數','測試條件'],[
 ['V1：單張 RGB、連續動作','0.594','0.228','相同 2000-2019 seed'],
 ['V2：歷史影像、離散動作','1.330','2.469','助教修正版，連續 reset']], [195,105,105,100])
p('表 4：V1/V2 使用相同評估條件，但訓練預算、reward、動作表示與訓練環境版本不同，僅能說後期整體系統較好，不能聲稱是影像堆疊或 PPO 超參數單獨造成。[D2]')
p('碰撞懲罰 A/B：較重不一定較好','h2')
table(['Austria','正常分數','正常碰撞','隨機淨進度','隨機碰撞'],[
 ['起始 V2','1.523','3/5','1.571','3/5'],['A：成本 2','0.244','0/5','0.181','2/5'],
 ['B：成本 6','0.720','5/5','0.997','5/5']], [145,90,90,90,90])
p('表 5：A/B 均從同一 V2 權重開始，10% 隨機起點、learning rate 2.5e-5、seed 73、32,768 決策步。當時使用連續 reset，各條件五回合。不同提早終止會造成環境幀數不等，因此公平性限於決策步預算。[D3]')
p('A 的零碰撞主要伴隨進度大幅下降，並非安全快速駕駛；B 的較大懲罰也沒有改善短期碰撞。這次實驗反對「只增加碰撞懲罰就一定更好」的假設，但因只有單一訓練 seed 與短預算，不能排除更長訓練或其他設定有效。')
p('短期篩選的限制','h2')
p('原先設定短期退步就不延長，是為了保護既有模型。後續從 A 組接續 24 小時，卻出現正常起點平均 2.696 的檢查點（同一批五回合，1/5 碰撞）。這說明 32,768 步的表現不足以判斷長期潛力；但後期也再度退步，因此增加預算必須搭配保存與評估，而非直接採用最後權重。')
p('本專案實際比較的是 PPO 的表示、reward、起點分布與訓練流程；沒有完成 DQN、SAC 或多演算法公平比較，不把未執行的實驗列入成果。')

title(8,'訓練曲線與長時間接續')
fig(ASSETS/'learning_curves.png')
p('圖 2：11/23 的 24 小時接續，每點為五回合驗證；橫軸是該 run 新增決策步，不是總歷史訓練量。當時使用連續 reset，曲線只在同協定內解讀。[D4]','small')
p('Austria 在初期低分後快速恢復，也在後期出現多次下降；Circle 同樣非單調改善。這與「訓練越久，最後模型一定越好」不一致。檢查點選模比直接使用 final_model 更適合此任務。')
p('選模指標與盲點','h2')
p('長訓練使用 grid 平均分數 + .25×random 平均淨進度 - .04×grid 碰撞回合數 - .02×random 碰撞回合數作綜合指標。還要求正常分數、隨機淨進度至少保留起始的 95%，正常碰撞與隨機停滯不增加；指標提高超過 .005 才更新 best。這是自訂選模準則，不是官方評分公式。')
p('當起始模型因停住而零碰撞，這個門檻曾排除跑得更遠但有一次碰撞的候選。因此所有檢查點仍保留，報告與後續選模必須同時檢查分數及完圈，而不能只相信 best_model 的檔名。隨機碰撞只在綜合指標扣分，並非所有 run 都有硬性不增加的限制。')
p('較低學習率的已完成實驗','h2')
table(['11/29 起始 → 最佳候選','Circle','Austria'],[
 ['正常起點平均分數','1.386 → 1.368','2.905 → 2.876'],
 ['隨機起點淨進度','.785 → 1.052','2.325 → 2.755'],
 ['隨機低進度回合','2/5 → 1/5','1/5 → 0/5'],
 ['新增決策步數','4,016,344','3,670,077']], [255,125,125])
p('表 6：learning rate=1e-5，每回合新物理世界驗證。候選在隨機起點較好，正常起點未提高；Austria 最後完整驗證仍降至 1.062、5/5 碰撞，故低學習率未消除退步。與前輪比較同時涉及驗證協定變化，不能宣稱純學習率因果效果。[D5]','small')
p('12/01 的下一輪 24 小時訓練在本報告截點仍進行中，不列為已完成比較，也不以其候選取代第 6 頁的固定模型。')

title(9,'失敗分析：彎道與 reset 差異')
table(['Seed','首圈碰撞時間','撞前進度','撞前速度','官方扣時'],[
 ['6005','18.84 s','52.5%','2.40 m/s','118.46 s'],
 ['6013','17.02 s','50.6%','2.55 m/s','110.94 s'],
 ['6016','19.00 s','54.9%','2.45 m/s','143.27 s']], [70,110,100,110,115])
p('表 7：按原順序重播 6000-6019，全部 20 回合的碰撞與結束時間重現。三次首圈失敗集中在前兩個評分彎道之後的路段，扣時皆超過剩餘時間，因此即使恢復位置也立即結束。[D6]','small')
fig(ROOT/'failure_analysis_ordered_20261127/focused_comparison.png')
p('圖 3：同一段路的軌跡、速度與控制；叉號為碰撞前一幀，避免誤用恢復後位置。','small')
p('成功對照 6000 在相同進度約 2.47、2.65、2.65 m/s，並不比失敗回合慢。6005 與 6016 的位置差約 .99、1.67 m，朝向差約 43、39 度，撞前仍維持最大轉向。這支持路線偏差與修正能力不足的假設，但不是證明因果的反事實實驗。')
p('重新開環境後，同樣 seed 6005、6016 可跑滿無碰撞；6013 改在第二圈才撞。連續 reset 的初始 x 約 .502，新環境約 .700，初始速度、角速度與第一個動作亦不同。程式 reset 放回車身但不重建整個世界；尚未逐一隔離內部物理狀態的影響，不自行修改助教環境。')
p('因此原連續 reset 測試的 17/20 不等於每回合重開 server 的成功率。第 6 頁改用新的 seed 與獨立程序。兩批 seed 不同，不能直接以分數差量化 reset 的因果效果；這三個挑選的失敗案例也不是新的整體成功率估計。')

title(10,'挑戰、學習與未來工作')
p('挑戰與學習重點（Challenges and Learning Points）','h2')
table(['遇到的問題','從實驗得到的學習'],[
 ['圈數計分 bug','高速跨終點可能少算一圈；切換助教新版後重新評估，版本與雜湊必須記錄，不能混用舊分數。'],
 ['停車也能降低碰撞','零碰撞不等於好策略；需一起報告淨進度、完圈與停滯。'],
 ['短期淘汰太早','A 組短期失敗後長訓練恢復，證明需要足夠預算，但不能保證最後模型最好。'],
 ['長時間更新造成退步','保存檢查點，分離 best 與 final；小 learning rate 仍可能退步。'],
 ['固定 seed 仍無法單局重現','初始化與回合順序也是實驗條件；reset 與新程序不能視為相同。'],
 ['訓練與 Demo 分布不同','碰撞即終止與混合起點只屬訓練設計；評估必須回到官方規則。']], [140,365])
p('方法上的限制','h2')
p('主要結果僅包含每版一個已訓練政策與 20 個環境 seed。多輪接續不是多個獨立訓練 seed；長訓練中反覆使用小型驗證集也可能造成選模偏差。正常起點與全賽道隨機起點測到的能力不同，且正式 Demo 的噪音、起點及排名未知。')
p('未來工作（Future Work）','h2')
p('第一，固定每回合新環境的評估協定，擴大未使用 seed，並分別報告正常起點、起點擾動、額外噪音，避免只追蹤一個平均值。若測試 seed 用於診斷或選模，下次應另保留新測試集。')
p('第二，針對 Austria 約 50%-55% 的路段，設計訓練起點位置／朝向擾動，比較是否提升偏離路線後的恢復能力；不直接寫依座標轉向的規則。亦可測試縮短 action repeat，但一次只改一項並使用相同預算。')
p('第三，以至少三個獨立訓練 seed 比較固定／衰減學習率、碰撞成本與起點比例。另可研究在原恢復規則下訓練、使用 recurrent policy 或連續控制演算法；這些目前均屬未實作方向，不宣稱優於現有方法。')

title(11,'重現、資源與實作範圍')
p('模型與程式','h2')
p('主要新候選：heldout_20261127/models/circle_new.zip、austria_new.zip。原比較模型：同目錄的 circle_old.zip、austria_old.zip。完整來源與 SHA-256 見 fresh_heldout_20261129/manifest.json；模型保持固定，之後的長訓練另存 runs/。','small')
p('Demo 使用 racing_v2.py client，經 racing.py 的 connect() 以 HTTP GET 取得影像、POST 回傳動作；run_demo_current.ps1 指向已測試新候選。正式 server 加噪音，client 不重複添加。每回合重啟 client 清除歷史；本機 server 測試也重啟環境。具體版本與執行步驟見專案 README 與啟動腳本。','small')
p('實作與協助揭露','h2')
p('PPO、NatureCNN 與 optimizer 由 Stable-Baselines3 / PyTorch 提供；本專案的工作是環境串接、影像歷史、動作表、reward、起點訓練、checkpoint 選模、評估與失敗診斷。程式實作、實驗執行與文件整理使用 Codex 協助；不宣稱從零手寫 PPO。助教規格第 12 頁允許使用 Stable-Baselines3 等套件。[1]','small')
p('參考資料','h2')
refs=[
 '[1] RL TAs. 2026 Final Project Specification，頁 1-7、10-12；2026 Final Project Announcement，頁 4。助教提供的課程文件與圈數修正版環境。',
 '[2] Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347',
 '[3] Stable-Baselines3 v2.3.2. PPO documentation. https://stable-baselines3.readthedocs.io/en/v2.3.2/modules/ppo.html',
 '[4] Stable-Baselines3 v2.3.2. Reinforcement Learning Tips and Tricks. https://stable-baselines3.readthedocs.io/en/v2.3.2/guide/rl_tips.html',
 '[5] stanleyshen2003. Selected-Topics-for-Reinforcement-Learning, Final_project. https://github.com/stanleyshen2003/Selected-Topics-for-Reinforcement-Learning 。曾作為課程實作與影片呈現參考；本報告不把不同環境或影片速度直接當成公平效能比較。']
for t in refs:p(html.escape(t),'small')
p('實驗證據索引（專案內相對路徑）','h2')
for t in [
 '[D1] fresh_heldout_20261129/summary.json、四個 CSV、manifest.json：主要獨立程序測試。',
 '[D2] audit_20261120/historical_comparison.json：V1/V2 歷史比較；heldout_20261127/：後續連續 reset 測試。',
 '[D3] runs/austria_controlled_20261123_121039/A_mixed10 與 B_collision6 的 decision.json。',
 '[D4] runs/observe24_20261123_172313/*/checkpoint_*.json：圖 2 的全部驗證點。',
 '[D5] runs/low_lr24_20261129_223718/：基準、best_metrics、status 與 TensorBoard。',
 '[D6] failure_analysis_ordered_20261127/、failure_analysis_fresh_6005/6013/6016：軌跡與全新環境對照。']:
    p(html.escape(t),'small')
p('上述表圖由保存資料整理，未新增或杜撰測試。正式繳交前需再次核對助教後續公告，並將確認後的 report.pdf 放入 RL_Project_110321002_何雨叡.zip。','small')

def footer(c,doc):
    c.saveState();w,h=A4
    c.setStrokeColor(colors.HexColor('#D5DEE6'));c.line(45,42,w-45,42)
    c.setFont('CJK',8);c.setFillColor(colors.HexColor('#607180'))
    c.drawString(45,28,'110321002 何雨叡 | Visual PPO Racing | 2026-12-02')
    c.drawRightString(w-45,28,str(doc.page));c.restoreState()
doc=SimpleDocTemplate(str(OUT/'report.pdf'),pagesize=A4,rightMargin=45,leftMargin=45,topMargin=42,bottomMargin=55,
    title='以視覺 PPO 學習雙賽道賽車控制',author='何雨叡',pageCompression=1)
doc.build(story,onFirstPage=footer,onLaterPages=footer)
(OUT/'report_content.json').write_text(json.dumps(source,ensure_ascii=False,indent=2),encoding='utf-8')
print(OUT/'report.pdf')

