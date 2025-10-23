import torch
import torch.nn as  nn
import torch.nn.functional as F
from . import multi_scale
from . import feature_enhance
def upsampling(scale_factor, in_dim,out_dim):
    return nn.Sequential(
        nn.UpsamplingBilinear2d(scale_factor=scale_factor),
        nn.Conv2d(in_dim, in_dim, 3, 1, 1, bias=False, groups=in_dim),
        nn.BatchNorm2d(in_dim),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=False)
    )

def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )   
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

class Res_block(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None,
                 dilation=(1, 1), residual=True):
        super(Res_block, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=dilation[1], bias=False,
                               dilation=dilation[1])
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += residual
        out = self.relu(out)

        return out

class MixM(nn.Module):
    def __init__(self):
        super(MixM, self).__init__()
        self.weight_layer = nn.Sequential(
            nn.Linear(2, 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self,x):
        weights = self.weight_layer(x)  # (2,) -> [w_fft, w_dwt]

        return weights
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder,self).__init__()
        self.feature_extractor = multi_scale.MultiScaleExtractor()
        
        self.conv1_1 = Res_block(512,128)
        self.conv1_2 = Res_block(512,128)

        self.up1 = upsampling(2,512,320)
        self.up2 = upsampling(2,640,128)
        self.up3 = upsampling(2,256,64)
        self.up4 = upsampling(4,128,1)

        self.conv2_1 = Res_block(640,160)
        self.conv2_2 = Res_block(640,160)

        self.conv3_1 = Res_block(256,64)
        self.conv3_2 = Res_block(256,64)

        self.conv4_1 = Res_block(128,32)
        self.conv4_2 = Res_block(128,32)

        self.attention1 = feature_enhance.HVPoolingAttention(512)
        self.attention2 = feature_enhance.HVPoolingAttention(640)
        self.attention3 = feature_enhance.HVPoolingAttention(256)
        self.attention4 = feature_enhance.HVPoolingAttention(128)

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        self.self_att1 = nn.Conv2d(512,1,1)
        self.self_att2 = nn.Conv2d(640,1,1)
        self.self_att3 = nn.Conv2d(256,1,1)
        self.self_att4 = nn.Conv2d(128,1,1)
        

    def forward(self,x):
        #([1, 64, 64, 64]), ([1, 128, 32, 32]), ([1, 320, 16, 16]), ([1, 512, 8, 8])
        msfeat4, msfeat3, msfeat2, msfeat1 = self.feature_extractor(x)

        ch_att1, pos_att1 = self.attention1(msfeat1)
        self_att1 = self.self_att1(msfeat1)
        out = msfeat1 * ch_att1
        out = out * self.sigmoid(pos_att1 + self_att1)
        out = self.conv1_1(out)
        out = self.conv1_2(out)

        out = self.up1(out)
        out = torch.cat([out,msfeat2],dim=1) # 640
        ch_att2,pos_att2 = self.attention2(out)
        self_att2 = self.self_att2(out)
        out = out * ch_att2
        out = out * self.sigmoid(self_att2+ pos_att2)
        out = self.conv2_1(out)
        out = self.conv2_2(out)

        out = self.up2(out)
        out = torch.cat([out,msfeat3],dim=1) # 256
        ch_att3,pos_att3 = self.attention3(out)
        self_att3 = self.self_att3(out)
        out = out * ch_att3
        out = out * self.sigmoid(self_att3+pos_att3)
        out = self.conv3_1(out)
        out = self.conv3_2(out)

        out= self.up3(out)
        out = torch.cat([out,msfeat4],dim=1) # 128
        ch_att4,pos_att4 = self.attention4(out)
        self_att4 = self.self_att4(out)
        out = out* ch_att4
        out = out*self.sigmoid(self_att4+pos_att4)
        out = self.conv4_1(out)
        out = self.conv4_2(out)

        out = self.up4(out)

        return out


        

        
        



