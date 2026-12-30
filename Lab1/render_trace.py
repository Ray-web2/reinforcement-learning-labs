"""Render actual recorded 2048 board states; no policy or gameplay changes."""
import argparse
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    parser.add_argument('video',type=Path)
    parser.add_argument('--method',default='TD-afterstate')
    parser.add_argument('--fps',type=int,default=12)
    parser.add_argument('--font',type=Path)
    args=parser.parse_args()
    rows=[json.loads(line) for line in args.trace.read_text().splitlines()]
    font_path=args.font or next((p for p in [Path('C:/Windows/Fonts/segoeuib.ttf'),
        Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')] if p.exists()),None)
    def font(size):
        return ImageFont.truetype(str(font_path),size) if font_path else ImageFont.load_default(size=size)
    fonts={n:font(n) for n in [16,20,26,30,38,46]}
    colors={0:'#cdc1b4',2:'#eee4da',4:'#ede0c8',8:'#f2b179',16:'#f59563',32:'#f67c5f',
        64:'#f65e3b',128:'#edcf72',256:'#edcc61',512:'#edc850',1024:'#edc53f',2048:'#edc22e',4096:'#665b97',8192:'#483575'}
    args.video.parent.mkdir(parents=True,exist_ok=True)
    with imageio.get_writer(str(args.video),fps=args.fps,codec='libx264',quality=7,
            macro_block_size=2,ffmpeg_params=['-movflags','+faststart']) as writer:
        for index,row in enumerate(rows):
            image=Image.new('RGB',(560,740),'#faf8ef');draw=ImageDraw.Draw(image)
            draw.text((28,14),'2048',font=fonts[46],fill='#776e65')
            draw.text((260,25),f"SCORE  {row['score']:,}",font=fonts[26],fill='#776e65')
            draw.text((28,78),args.method+' | fixed weights',font=fonts[20],fill='#776e65')
            draw.text((28,111),f"Move {row['step']:,}   |   Max tile {max(row['board']):,}",font=fonts[20],fill='#776e65')
            draw.rounded_rectangle((24,154,536,666),radius=10,fill='#bbada0')
            for i,value in enumerate(row['board']):
                x=36+(i%4)*124;y=166+(i//4)*124
                draw.rounded_rectangle((x,y,x+112,y+112),radius=6,fill=colors.get(value,'#3c3a32'))
                if value:
                    size=38 if value<1000 else 30
                    draw.text((x+56,y+54),str(value),anchor='mm',font=fonts[size],fill='#776e65' if value<=4 else '#f9f6f2')
            caption='Game over' if index==len(rows)-1 else f'Recorded model trajectory | {args.fps} moves/s'
            draw.text((28,690),caption,font=fonts[20],fill='#776e65')
            frame=np.asarray(image)
            for _ in range(args.fps*3 if index==len(rows)-1 else 1):writer.append_data(frame)
    print(json.dumps(dict(score=rows[-1]['score'],moves=rows[-1]['step'],frames=len(rows)+args.fps*3-1,video=str(args.video))))

if __name__=='__main__':main()
