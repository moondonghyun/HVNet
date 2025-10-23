import torch
import torch.nn as  nn
import torch.nn.functional as F
import torchvision.models as models
from . import pvtv2
class Squeeze_And_Excitation(nn.Module):
    def __init__(self,in_channels,r=16):
        super(Squeeze_And_Excitation,self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d((1,1))
        self.excitation = nn.Sequential(
            nn.Linear(in_channels,in_channels//r),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels//r,in_channels),
            nn.Sigmoid()
        )
    def forward(self,x):
        x = self.squeeze(x)
        x = x.view(x.size(0),-1)
        x = self.excitation(x)
        x = x.view(x.size(0),x.size(1),1,1)
        return x
    
class HorizontalVerticalStripConv(nn.Module):
    def __init__(self, 
        channels:int = 64,
        H:int = 32,
        W:int=32
        ):
        super(HorizontalVerticalStripConv, self).__init__()
        self.kernel_size = [5,9,13,17]
        self.padding = [2,4,6,8]

        self.horizontal_conv1 = nn.Conv2d(
            channels*4, channels*4,
            kernel_size=(1,self.kernel_size[0]),
            stride=(1,1),
            padding=(0,self.padding[0]),
            groups=channels*4
        )
        self.horizontal_conv2 = nn.Conv2d(
            channels*4, channels*4,
            kernel_size=(1,self.kernel_size[1]),
            stride=(1,1),
            padding=(0,self.padding[1]),
            groups=channels*4
        )
        self.horizontal_conv3 = nn.Conv2d(
            channels*4, channels*4,
            kernel_size=(1,self.kernel_size[2]),
            stride=(1,1),
            padding=(0,self.padding[2]),
            groups=channels*4
        )
        self.horizontal_conv4 = nn.Conv2d(
            channels*4, channels*4,
            kernel_size=(1,self.kernel_size[3]),
            stride=(1,1),
            padding=(0,self.padding[3]),
            groups=channels*4
        )
        
        self.vertical_conv1 = nn.Conv2d(
            channels*4, channels*4,
            kernel_size=(self.kernel_size[0],1),
            stride=(1,1),
            padding=(self.padding[0],0),
            groups=channels*4
        )
        self.vertical_conv2 = nn.Conv2d(
            channels*4, channels*4,
            kernel_size=(self.kernel_size[1],1),
            stride=(1,1),
            padding=(self.padding[1],0),
            groups=channels*4
        )
        self.vertical_conv3 = nn.Conv2d(
            channels*4, channels*4,
            kernel_size=(self.kernel_size[2],1),
            stride=(1,1),
            padding=(self.padding[2],0),
            groups=channels*4
        )
        self.vertical_conv4 = nn.Conv2d(
            channels*4, channels*4,
            kernel_size=(self.kernel_size[3],1),
            stride=(1,1),
            padding=(self.padding[3],0),
            groups=channels*4
        )
        self.relu = nn.ReLU()

        self.bn = nn.BatchNorm2d(channels*4)

        self.preconv = nn.Conv2d(channels*4,channels*4,kernel_size = 3, padding=1, groups=channels*4)

        self.expand_conv = nn.Conv2d(channels,channels*4,1)

        self.squeeze_conv = nn.Conv2d(channels*4,channels,1)

    def forward(self, x):
        # 먼저 horizontal convolution, 그 다음 vertical convolution을 적용합니다.

        x = self.expand_conv(x)
        x = self.bn(x)
        x = self.relu(x)
        
        x = self.preconv(x)
        feat1 = self.vertical_conv1(self.horizontal_conv1(x))
        feat2 = self.vertical_conv2(self.horizontal_conv2(x))
        feat3 = self.vertical_conv3(self.horizontal_conv3(x))
        feat4 = self.vertical_conv4(self.horizontal_conv4(x))

        x = feat1 + feat2 + feat3 + feat4 + x
        x = self.squeeze_conv(x)

        return x


class MultiScaleExtractor(nn.Module):
    def __init__(self):
        super(MultiScaleExtractor,self).__init__()
        self.backbone = pvtv2.pvt_v2()
        self.multi_conv1 = HorizontalVerticalStripConv(512,8,8)
        self.multi_conv2 = HorizontalVerticalStripConv(320,16,16)
        self.multi_conv3 = HorizontalVerticalStripConv(128,32,32)
        self.multi_conv4 = HorizontalVerticalStripConv(64,64,64)

    def forward(self,x):
        feat4,feat3,feat2,feat1 = self.backbone(x)
        msfeat1 = self.multi_conv1(feat1) # 512 8 8
        msfeat2 = self.multi_conv2(feat2) # 320 16 16
        msfeat3 = self.multi_conv3(feat3) # 128 32 32
        msfeat4 = self.multi_conv4(feat4) # 64 64 64


        return msfeat4,msfeat3,msfeat2,msfeat1


# if __name__ == '__main__':
#     model = MultiScaleExtractor()

#     model.eval()
#     dummy_input = torch.randn(1, 3, 256, 256)
#     outputs = model(dummy_input)
#     print(outputs.shape)

        