import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class StyleContentFusion_Es(nn.Module):
    def __init__(self, num_heads=8, num_channels=256):
        super(StyleContentFusion_Es, self).__init__()
        self.num_heads = num_heads
        self.num_channels = num_channels

        self.linears_key = nn.Linear(num_channels, num_channels, bias=False)
        self.linears_value = nn.Linear(num_channels, num_channels, bias=False)
        self.linears_query = nn.Linear(num_channels, num_channels, bias=False)

        self.multihead_concat_fc = nn.Linear(num_channels, num_channels, bias=False)
        self.layer_norm = nn.LayerNorm(num_channels, eps=1e-6)


    def get_kqv_matrix(self, fm, linears):
        ret = linears(fm)
        return ret


    def get_reference_key_vaule(self, spatial_map_list):
        B, K, C, H, W = spatial_map_list.shape
        m = self.num_heads
        d_channel = self.num_channels // self.num_heads
        reference_sequence = rearrange(spatial_map_list, 'b k c h w -> b (k h w) c')

        key_reference_matrix = self.get_kqv_matrix(reference_sequence, self.linears_key)
        key_reference_matrix = torch.reshape(key_reference_matrix, (B, K * H * W, m, d_channel))
        key_reference_matrix = rearrange(key_reference_matrix, 'b khw m d -> b m khw d')

        value_reference_matrix = self.get_kqv_matrix(reference_sequence, self.linears_value)
        value_reference_matrix = torch.reshape(value_reference_matrix, (B, K * H * W, m, d_channel))
        value_reference_matrix = rearrange(value_reference_matrix, 'b khw m d -> b m khw d')

        return key_reference_matrix, value_reference_matrix


    def get_component_query(self, component_sequence):
        B, N, C = component_sequence.shape
        d_channel = self.num_channels // self.num_heads
        m = self.num_heads
        query_component_matrix = self.get_kqv_matrix(component_sequence, self.linears_query)
        query_component_matrix = torch.reshape(query_component_matrix, (B, N, m, d_channel))
        query_component_matrix = rearrange(query_component_matrix, 'b n m d -> b m d n')

        return query_component_matrix
    
    def cross_attention(self, query, key, value, mask=None, dropout=None):
        residual = query
        query = self.get_component_query(query)  
        scores = torch.matmul(key, query) 
        scores = rearrange(scores, 'b m khw n -> b m n khw')
        p_attn = F.softmax(scores, dim=-1)

        out = torch.matmul(p_attn, value)
        out = rearrange(out, 'b m n d -> b n (m d)')
        out = self.multihead_concat_fc(out)

        out = self.layer_norm(out + residual)

        return out

    def forward(self, content_component, spatial_feature_maps):
        key_reference_matrix, value_reference_matrix = self.get_reference_key_vaule(spatial_feature_maps)  # (b m) khw d_channel

        style_components = self.cross_attention(content_component, key_reference_matrix,
                                                value_reference_matrix)

        return style_components


class StyleContentFusion_Eh(nn.Module):
    def __init__(self, num_heads=8, num_channels=256):
        super(StyleContentFusion_Eh, self).__init__()

        self.linears_key = nn.Linear(num_channels, num_channels, bias=False)
        self.linears_value = nn.Linear(num_channels, num_channels, bias=False)
        self.linears_query = nn.Linear(num_channels, num_channels, bias=False)
        self.multihead_concat_fc = nn.Linear(num_channels, num_channels, bias=False)
        
        self.num_heads = num_heads
        self.layer_norm = nn.LayerNorm(num_channels, eps=1e-6)
        self.d_channel = num_channels // num_heads

    def get_kqv_matrix(self, fm, linears):
        return linears(fm)

    def get_query(self, style_components):
        B, N, C = style_components.shape  # [8, 100, 256]
        m = self.num_heads
        d_channel = self.d_channel
        
        query = self.get_kqv_matrix(style_components, self.linears_query)  # [8, 100, 256]
        query = query.view(B, N, m, d_channel)  # [8, 100, 8, 32]
        query = rearrange(query, 'b n m d -> (b m) n d')  # [64, 100, 32]
        return query

    def get_key_value(self, high_freq_map_list, keys=False):
        B, K, C, H, W = high_freq_map_list.shape  # [8, 4, 256, 16, 16]
        m = self.num_heads
        d_channel = self.d_channel
        
        flat_feat = rearrange(high_freq_map_list, 'b k c h w -> b (k h w) c')  # [8, 1024, 256]
    
        linear = self.linears_key if keys else self.linears_value
        k_or_v = self.get_kqv_matrix(flat_feat, linear)  # [8, 1024, 256]
        

        k_or_v = k_or_v.view(B, -1, m, d_channel)  # [8, 1024, 8, 32]
        k_or_v = rearrange(k_or_v, 'b n m d -> (b m) n d')  # [64, 1024, 32]
        return k_or_v

    def cross_attention(self, style_components, high_freq_feature_maps):
        B, K, C, H, W = high_freq_feature_maps.shape
        
        Q = self.get_query(style_components) 
        K = self.get_key_value(high_freq_feature_maps, keys=True)  
        V = self.get_key_value(high_freq_feature_maps) 
        
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)  # [64, 100, 1024]
        attn = F.softmax(scores, dim=-1)
        
        out = torch.matmul(attn, V)  # [64, 100, 32]
        out = rearrange(out, '(b m) n d -> b n (m d)', m=self.num_heads)  # [8, 100, 256]
        
        residual = rearrange(style_components, 'b n c -> b n c')  # [8, 100, 256]
        out = self.layer_norm(out + residual)
        out = self.multihead_concat_fc(out)  # [8, 100, 256]
        
        out = out.transpose(1, 2)  # [8, 256, 100]
        out = F.interpolate(out, size=256, mode='linear', align_corners=False)  # [8, 256, 256]
        out = out.view(B, C, 16, 16)  # [8, 256, 16, 16]
        return out

    def forward(self, style_components, high_feature_maps):
        return self.cross_attention(style_components, high_feature_maps)


