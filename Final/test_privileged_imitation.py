import tempfile
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from privileged_imitation import TeacherEnv,prepare_scenarios,factory,TRAIN_TRACKS,ImageDataset
from vision_student import StudentNet,StudentAgent

def main():
    torch.set_num_threads(2);prepare_scenarios()
    for track in TRAIN_TRACKS:
        env=TeacherEnv((track,),training=True)
        try:
            obs,info=env.reset(seed=495)
            assert obs.shape==(40,) and env.observation_space.contains(obs) and np.isfinite(obs).all()
            assert env.image.shape==(4,84,84)
            for _ in range(3):obs,r,t,tr,info=env.step([.2,0.])
            assert env.env.render_mode=='rgb_array_birds_eye'
            assert (obs[10:34]>=0).all() and (obs[10:34]<=1).all()
            print(track,'features OK',flush=True)
        finally:env.close()
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        vec=SubprocVecEnv([factory(t,495+i,out) for i,t in enumerate(TRAIN_TRACKS)],start_method='spawn')
        try:
            model=PPO('MlpPolicy',vec,n_steps=32,batch_size=80,n_epochs=2,device='cpu',verbose=0)
            model.learn(320);assert model._n_updates>0
            model.save(out/'teacher.zip');restored=PPO.load(out/'teacher.zip')
            obs=vec.reset();a,_=restored.predict(obs,deterministic=True)
            assert a.shape==(5,2) and np.isfinite(a).all()
        finally:vec.close()
        student=StudentNet().cuda();data=ImageDataset(64)
        for i in range(64):data.add(np.full((4,84,84),i,np.uint8),[.2,-.1],i%5)
        x,y=data.batch(32);opt=torch.optim.Adam(student.parameters(),lr=.001)
        first=float(torch.nn.functional.mse_loss(student(x),y).detach())
        for _ in range(30):
            loss=torch.nn.functional.mse_loss(student(x),y);opt.zero_grad();loss.backward();opt.step()
        assert float(loss)<first
        torch.save(student.state_dict(),out/'student.pt');agent=StudentAgent(out/'student.pt')
        for _ in range(8):action=agent.act(np.zeros((3,128,128),np.uint8))
        assert action.shape==(2,) and np.isfinite(action).all() and (np.abs(action)<=1).all()
    print('PASS: five tracks, separate physics processes, PPO gradients, student learning, image-only client',flush=True)

if __name__=='__main__':main()
