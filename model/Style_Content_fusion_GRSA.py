import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# Spatial cross-attention: component queries attend to K reference maps, followed by residual addition and layer normalization.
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
        # Flatten reference and spatial axes: [B,K,C,H,W] -> [B,K*H*W,C].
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

        # Preserve the input component tokens through a residual connection.
        out = self.layer_norm(out + residual)

        return out

    def forward(self, content_component, spatial_feature_maps):
        key_reference_matrix, value_reference_matrix = self.get_reference_key_vaule(spatial_feature_maps)  # (b m) khw d_channel

        style_components = self.cross_attention(content_component, key_reference_matrix,
                                                value_reference_matrix)

        return style_components


# High-frequency fusion via cosine cross-attention and exponential-space relative position bias (ES-RPB).
class StyleContentFusion_Eh(nn.Module):
    def __init__(self, dim = 256, window_size=(8, 8), num_heads=8, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.qkv_bias = qkv_bias
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)
        
        # mlp to generate continuous relative position bias
        self.ESRPB_MLP = nn.Sequential(nn.Linear(2, 128, bias=True),
                                     nn.ReLU(inplace=True),
                                     nn.Linear(128, num_heads, bias=False))
        

        relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
        relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
        relative_position_bias_table = torch.stack(
            torch.meshgrid([relative_coords_h,
                            relative_coords_w])).permute(1, 2, 0).contiguous().unsqueeze(0)
        relative_position_bias_table[:, :, :, 0] /= (self.window_size[0] - 1)
        relative_position_bias_table[:, :, :, 1] /= (self.window_size[1] - 1)
        relative_position_bias_table *= 3.2
        # Map normalized offsets through the signed exponential transform before the bias MLP.
        relative_position_bias_table = torch.sign(relative_position_bias_table) * (1 - torch.exp(
            -torch.abs(relative_position_bias_table)))
        self.register_buffer("relative_position_bias_table", relative_position_bias_table)


        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer('relative_position_index', relative_position_index)
        

        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, style_components, high_feature_maps, mask=None):
        """Fuse [B, N, C] style tokens with [B, K, C, H, W] reference maps.
        Returns [B, C, H, W].
        """
        B, N_q, C = style_components.shape  # [8, 100, 256]
        B_kv, N_kv, C_kv, H, W = high_feature_maps.shape  # [8, 4, 256, 16, 16]
        

        # Flatten the K high-frequency maps into a single key/value token sequence.
        kv_input = high_feature_maps.permute(0, 1, 3, 4, 2).contiguous()  # [8, 4, 16, 16, 256]
        kv_input = kv_input.view(B_kv, N_kv * H * W, C_kv)  # [8, 4*16*16, 256]
        

        q = self.q_proj(style_components)  # [8, 100, 256]
        q = q.view(B, N_q, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)  # [8, num_heads, 100, head_dim]
        

        k = self.k_proj(kv_input)  # [8, 4*16*16, 256]
        k = k.view(B, N_kv*H*W, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)  # [8, num_heads, 4*16*16, head_dim]
        

        v = self.v_proj(kv_input)  # [8, 4*16*16, 256]
        v = v.view(B, N_kv*H*W, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)  # [8, num_heads, 4*16*16, head_dim]
        

        # Cosine attention with a learned, capped per-head logit scale.
        attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1))
        logit_scale = torch.clamp(self.logit_scale, max=torch.log(torch.tensor(1. / 0.01))).exp()
        attn = attn * logit_scale
        

        relative_position_bias_table = self.ESRPB_MLP(self.relative_position_bias_table).view(-1, self.num_heads)
        relative_position_bias = relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
        


        # Original implementation applies the window bias only to the leading query/key submatrix; retained for reproducibility.
        attn[:, :, :self.window_size[0]*self.window_size[1], :self.window_size[0]*self.window_size[1]] += relative_position_bias.unsqueeze(0)
        
        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(B // nw, nw, self.num_heads, N_q, N_kv*H*W) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N_q, N_kv*H*W)
            
        attn = self.softmax(attn)
        

        x = (attn @ v).transpose(1, 2).reshape(B, N_q, C)  # [8, 100, 256]
        

        x = self.proj(x)  # [8, 100, 256]
        x = self.proj_drop(x)
        



        # Pool component tokens and broadcast the resulting vector over the reference spatial grid.
        x = x.mean(dim=1)  # [8, 256]
        x = x.view(B, C, 1, 1).expand(B, C, H, W)  # [8, 256, 16, 16]
        
        return x



