import torch.nn as nn
from functools import partial
from .modules import ConvBlock, ResBlock
import torch
import torch.nn.functional as F



# Spatial reference encoder with a learned channel-wise/spatial sigmoid gate.
class Spatial_Style_Encoder(nn.Module):
    def __init__(self, layers, out_shape, sigmoid=False):
        super(Spatial_Style_Encoder, self).__init__()

        self.layers = nn.Sequential(*layers)
        self.out_shape = out_shape
        self.sigmoid = sigmoid



        C_out = out_shape[0]
        self.low_feature_filter = nn.Sequential(
            nn.Conv2d(C_out, C_out, kernel_size=1),
            nn.Sigmoid()
        )


    def forward(self, x):
        ret_feats = {}

        for layer in self.layers:
            x = layer(x)

        # Predict a gate from the encoded spatial feature map and multiply elementwise.
        gate = self.low_feature_filter(x)
        x = x * gate

        ret_feats["last"] = x
        if self.sigmoid:
            ret_feats = {k: nn.Sigmoid()(v) for k, v in ret_feats.items()}
            
        return ret_feats
    

def Spatial_comp_enc_builder(C_in, C, C_out, norm='none', activ='relu', pad_type='reflect', skip_scale_var=False, sigmoid=True):
    ConvBlk = partial(ConvBlock, norm=norm, activ=activ, pad_type=pad_type)
    ResBlk = partial(ResBlock, norm=norm, activ=activ, scale_var=skip_scale_var)

    layers = [
        ConvBlk(C_in, C, 3, 1, 1, norm='in', activ='relu'),  # 128x128x32
        ConvBlk(C * 1, C * 2, 3, 1, 1, downsample=True),  # 64x64x64
        ConvBlk(C * 2, C * 4, 3, 1, 1, downsample=True),  # 32x32x128
        ResBlk(C * 4, C * 4, 3, 1),
        ResBlk(C * 4, C * 4, 3, 1),
        ResBlk(C * 4, C * 8, 3, 1, downsample=True),  # 16x16x256
        ResBlk(C * 8, C_out)
    ]

    final_shape = (C_out, 16, 16)

    return Spatial_Style_Encoder(layers, final_shape, sigmoid)




# Extract high-frequency glyph responses with a fixed 3x3 Laplacian before learned encoding.
class High_freq_Style_Encoder(nn.Module):
    def __init__(self, layers, out_shape, sigmoid=False):
        super(High_freq_Style_Encoder, self).__init__()

        self.layers = nn.Sequential(*layers)
        self.out_shape = out_shape
        self.sigmoid = sigmoid
        

        laplace_kernel = torch.tensor([[0, 1, 0],
                                       [1, -4, 1],
                                       [0, 1, 0]], dtype=torch.float32)
        # Register the fixed filter as a buffer so it follows device transfers and checkpoints.
        self.register_buffer("laplace", laplace_kernel.view(1, 1, 3, 3))


    def forward(self, x):

        # Apply the Laplacian to the input grayscale glyph; padding preserves spatial size.
        x = F.conv2d(x, self.laplace, padding=1)

        ret_feats = {}

        for layer in self.layers:
            x = layer(x)
        ret_feats["last"] = x
        if self.sigmoid:
            ret_feats = {k: nn.Sigmoid()(v) for k, v in ret_feats.items()}
        return ret_feats




# class HighFreqEncoder_Wavelet(nn.Module):
#     def __init__(self, layers, out_shape, sigmoid=False):
#         super(HighFreqEncoder_Wavelet, self).__init__()

#         self.layers = nn.Sequential(*layers)
#         self.out_shape = out_shape
#         self.sigmoid = sigmoid


#         haar_h = torch.tensor([[1, -1], [1, -1]], dtype=torch.float32) / 2
#         haar_v = torch.tensor([[1, 1], [-1, -1]], dtype=torch.float32) / 2
#         haar_d = torch.tensor([[1, -1], [-1, 1]], dtype=torch.float32) / 2


#         self.register_buffer("haar_h", haar_h.view(1, 1, 2, 2))
#         self.register_buffer("haar_v", haar_v.view(1, 1, 2, 2))
#         self.register_buffer("haar_d", haar_d.view(1, 1, 2, 2))

#     def forward(self, x):

#         h = F.conv2d(x, self.haar_h, stride=1, padding=1)
#         v = F.conv2d(x, self.haar_v, stride=1, padding=1)
#         d = F.conv2d(x, self.haar_d, stride=1, padding=1)


#         ret_feats = {}
#         for layer in self.layers:
#             x = layer(x)
#         ret_feats["last"] = x
#         if self.sigmoid:
#             ret_feats = {k: nn.Sigmoid()(v) for k, v in ret_feats.items()}
#         return ret_feats


# class HighFreqEncoder_Fourier(nn.Module):
#     def __init__(self, layers, out_shape, sigmoid=False):
#         super(HighFreqEncoder_Fourier, self).__init__()
#         self.layers = nn.Sequential(*layers)
#         self.out_shape = out_shape
#         self.sigmoid = sigmoid

#     def forward(self, x):
#         B, C, H, W = x.shape


#         x_fft = torch.rfft(x, signal_ndim=2, normalized=True, onesided=False)  # shape: [B, C, H, W, 2]


#         Y, X = torch.meshgrid(torch.arange(H), torch.arange(W))
#         center_y, center_x = H // 2, W // 2
#         radius = min(H, W) // 4
#         mask = (((Y - center_y)**2 + (X - center_x)**2) >= radius**2).float().to(x.device)
#         mask = mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1)  # [1,1,H,W,1]




#         x_ifft = torch.irfft(x_fft_filtered, signal_ndim=2, normalized=True, onesided=False)  # shape: [B, C, H, W]

#         ret_feats = {}
#         for layer in self.layers:
#             x_ifft = layer(x_ifft)
#         ret_feats["last"] = x_ifft
#         if self.sigmoid:
#             ret_feats = {k: nn.Sigmoid()(v) for k, v in ret_feats.items()}
#         return ret_feats



# class HighFreqEncoder_Sobel(nn.Module):
#     def __init__(self, layers, out_shape, sigmoid=False):
#         super(HighFreqEncoder_Sobel, self).__init__()

#         self.layers = nn.Sequential(*layers)
#         self.out_shape = out_shape
#         self.sigmoid = sigmoid

#         sobel_x = torch.tensor([[-1, 0, 1],
#                                 [-2, 0, 2],
#                                 [-1, 0, 1]], dtype=torch.float32)

#         sobel_y = torch.tensor([[-1, -2, -1],
#                                 [ 0,  0,  0],
#                                 [ 1,  2,  1]], dtype=torch.float32)

#         self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
#         self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

#     def forward(self, x):
#         gx = F.conv2d(x, self.sobel_x, padding=1)
#         gy = F.conv2d(x, self.sobel_y, padding=1)


#         ret_feats = {}
#         for layer in self.layers:
#             x = layer(x)
#         ret_feats["last"] = x
#         if self.sigmoid:
#             ret_feats = {k: nn.Sigmoid()(v) for k, v in ret_feats.items()}
#         return ret_feats




def High_freq_enc_builder(C_in, C, C_out, norm='none', activ='relu', pad_type='reflect', skip_scale_var=False, sigmoid=True):
    ConvBlk = partial(ConvBlock, norm=norm, activ=activ, pad_type=pad_type)
    ResBlk = partial(ResBlock, norm=norm, activ=activ, scale_var=skip_scale_var)

    layers = [
        ConvBlk(C_in, C, 3, 1, 1, norm='in', activ='relu'),  # 128x128x32
        ConvBlk(C * 1, C * 2, 3, 1, 1, downsample=True),  # 64x64x64
        ConvBlk(C * 2, C * 4, 3, 1, 1, downsample=True),  # 32x32x128
        ResBlk(C * 4, C * 4, 3, 1),
        ResBlk(C * 4, C * 4, 3, 1),
        ResBlk(C * 4, C * 8, 3, 1, downsample=True),  # 16x16x256
        ResBlk(C * 8, C_out)
    ]

    final_shape = (C_out, 16, 16)

    return High_freq_Style_Encoder(layers, final_shape, sigmoid)
