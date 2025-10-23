import torch
import torch.nn as nn
import torch.nn.functional as F

class HVPoolingAttention(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super(HVPoolingAttention, self).__init__()
        self.in_channels = in_channels
        self.reduction = reduction

        self.fc_h = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
        )
        
        self.fc_v = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
        )

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.avg_channel_att = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
        )
        self.max_channel_att = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        
        # Horizontal pooling: Shape: (b, c, h, 1)
        h_pool = x.mean(dim=3, keepdim=True)
        h_att = self.fc_h(h_pool)
        
        # Vertical pooling: Shape: (b, c, 1, w)
        v_pool = x.mean(dim=2, keepdim=True)
        v_att = self.fc_v(v_pool)
        
        pos_att = h_att + v_att


        avg_att = self.avg_channel_att(self.avg_pool(x))
        max_att = self.max_channel_att(self.max_pool(x))
        ch_att = self.sigmoid(avg_att + max_att)

        return ch_att,pos_att

# if __name__ == "__main__":
#     input_tensor = torch.randn(2, 64, 32, 32)
#     attn_module = HVPoolingAttention(in_channels=64)
#     output_tensor = attn_module(input_tensor)
#     print(output_tensor.shape)  # Should be (2, 64, 32, 32)
