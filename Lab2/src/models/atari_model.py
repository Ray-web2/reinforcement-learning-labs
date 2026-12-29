import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class AtariNetDQN(nn.Module):
    def __init__(self, num_classes=4, init_weights=True):#建立cnn
        super(AtariNetDQN, self).__init__()
        #負責從遊戲畫面提取特徵
        self.cnn = nn.Sequential(nn.Conv2d(4, 32, kernel_size=8, stride=4),
                                        nn.ReLU(True),
                                        nn.Conv2d(32, 64, kernel_size=4, stride=2),
                                        nn.ReLU(True),
                                        nn.Conv2d(64, 64, kernel_size=3, stride=1),
                                        nn.ReLU(True)
                                        )
        self.classifier = nn.Sequential(nn.Linear(7*7*64, 512),
                                        nn.ReLU(True),
                                        nn.Linear(512, num_classes)
                                        )

        if init_weights:
            self._initialize_weights()

    def forward(self, x):#遊戲畫面進入cnn後做決策(使用cnn)
        x = x.float() / 255.#正規化成0~1之間的數
        x = self.cnn(x)#特徵提取
        x = torch.flatten(x, start_dim=1)#把 CNN 輸出的特徵攤平成一維   (64*7*7=3136)->(1,3136)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0.0)



# DUELING
class AtariNetDueling(AtariNetDQN):
    #相同 CNN, 分別計算state-value和action-advantage
    def __init__(self, num_classes=9):
        super().__init__(num_classes, init_weights=False)
        del self.classifier
        self.value = nn.Sequential(nn.Linear(7*7*64, 512), nn.ReLU(), nn.Linear(512, 1))
        self.advantage = nn.Sequential(nn.Linear(7*7*64, 512), nn.ReLU(), nn.Linear(512, num_classes))
        self._initialize_weights()

    def forward(self, x):
        x = x.float() / 255.
        x = self.cnn(x)
        x = torch.flatten(x, start_dim=1)
        #(classifier做修改)
        value = self.value(x)#(32,1)
        advantage = self.advantage(x)#(32,9)
        x = value + advantage - advantage.mean(dim=1, keepdim=True)#(32,1)  x->(32,9)
        return x

