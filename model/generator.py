import traceback
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.decoder import dec_builder, Integrator
from model.content_encoder import content_enc_builder
from model.references_encoder import Spatial_comp_enc_builder, High_freq_enc_builder
from model.Style_Content_fusion_GRSA import StyleContentFusion_Es, StyleContentFusion_Eh
from model.memory_spatial import Memory_spatial
from model.memory_high_freq import Memory_spatial_high_freq



# Dual-branch generator: spatial and Laplacian reference encoders, feature memories, content-conditioned fusion and glyph decoding.
class Generator(nn.Module):
    """
    Generator
    """


    def __init__(self, C_in, C, C_out, cfg, comp_enc, dec, content_enc, integrator_args):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.kshot = cfg.kshot

        self.spatial_component_encoder = Spatial_comp_enc_builder(C_in, C, **comp_enc)
        self.spatial_mem_shape = self.spatial_component_encoder.out_shape  # [256, 16, 16]
        assert self.spatial_mem_shape[-1] == self.spatial_mem_shape[-2]  # H == W

        self.high_freq_style_encoder = High_freq_enc_builder(C_in, C, **comp_enc)
        self.high_mem_shape = self.high_freq_style_encoder.out_shape
        assert self.high_mem_shape[-1] == self.high_mem_shape[-2]


        self.StyleContentFusion_Es = StyleContentFusion_Es()
        self.StyleContentFusion_Es_1 = StyleContentFusion_Es()
        self.StyleContentFusion_Es_2 = StyleContentFusion_Es()  
        
        self.StyleContentFusion_Eh = StyleContentFusion_Eh()  

        self.memory_spatial = Memory_spatial()
        self.memory_high_freq = Memory_spatial_high_freq()

        self.shot = cfg.kshot
        
        C_content = content_enc['C_out']
        C_reference = comp_enc['C_out']
        self.content_encoder = content_enc_builder(C_in, C, **content_enc)

        self.decoder = dec_builder(
            C, C_out, **dec
        )

        self.Integrator = Integrator(C * 8, **integrator_args, C_content=C_content, C_reference=C_reference)

        self.Integrator_local = Integrator(C * 8, **integrator_args, C_content=C_content, C_reference=0)


    def reset_memory_spatial(self):
        self.memory_spatial.reset_memory()

    def reset_memory_high_freq(self):
        self.memory_high_freq.reset_memory()



    #     """
    #     reset memory
    #     """
    #     self.memory_spatial.reset_memory()
    #     self.memory_high_freq.reset_memory()



    # Read K reference features per target, fuse with codebook components, then integrate content and global style. Returns generated glyphs, spatial style components and high-frequency reference features.
    def read_decode(self, target_style_ids, trg_sample_index, content_imgs, learned_components, trg_unis, ref_unis,
                    chars_sim_dict, reset_memory=True, reduction='mean'):
        """Decode target glyphs from cached spatial and high-frequency references."""
        # print(target_style_ids)
        # print(trg_sample_index)

        spatial_reference_feats = self.memory_spatial.read_chars(target_style_ids, trg_sample_index, reduction=reduction)

        spatial_reference_feats = torch.stack([x for x in spatial_reference_feats])  # [B,3,C,H,W]

        high_freq_reference_feats = self.memory_high_freq.read_chars(target_style_ids, trg_sample_index, reduction=reduction)

        high_freq_reference_feats = torch.stack([x for x in high_freq_reference_feats])  # [B,3,C,H,W]


        content_feats = self.content_encoder(content_imgs)  # [B,C,H,W]

        try:
            # Apply three successive spatial cross-attention blocks to the content/component queries.
            style_components = self.StyleContentFusion_Es(learned_components, spatial_reference_feats)  # [B,N,C]
            style_components = self.StyleContentFusion_Es_1(style_components, spatial_reference_feats)
            style_components = self.StyleContentFusion_Es_2(style_components, spatial_reference_feats)
        except Exception as e:
            traceback.print_exc()

        # Use spatially conditioned component tokens as queries for high-frequency reference features.
        sr_features = self.StyleContentFusion_Eh(style_components, high_freq_reference_feats)



        # Aggregate global spatial style using character similarity before decoding.
        global_style_features = self.Get_style_global(trg_unis, ref_unis, spatial_reference_feats, chars_sim_dict)
        all_features = self.Integrator(sr_features, content_feats, global_style_features)
        out = self.decoder(all_features)

        if reset_memory:
            self.reset_memory_high_freq()
            self.reset_memory_spatial()

        return out, style_components, high_freq_reference_feats



    # Encode reference glyphs and cache the final spatial feature map by style and sample index.
    def encode_write_comb_spatial(self, style_ids, style_sample_index, style_imgs, reset_memory=True):
        if reset_memory:
            self.reset_memory_spatial()

        feats = self.spatial_component_encoder(style_imgs)
        feat_scs = feats["last"]   
        self.memory_spatial.write_comb(style_ids, style_sample_index, feat_scs)

        return feat_scs

    # Encode and cache Laplacian-based reference features independently of the spatial memory.
    def encode_write_comb_high_freq(self, style_ids, style_sample_index, style_imgs, reset_memory=True):
        if reset_memory:
            self.reset_memory_high_freq()

        feats = self.high_freq_style_encoder(style_imgs)
        feat_scs = feats["last"]  
        self.memory_high_freq.write_comb(style_ids, style_sample_index, feat_scs)

        return feat_scs



    def CosineSimilarity(self, tensor_1, tensor_2):
        normalized_tensor_1 = tensor_1 / tensor_1.norm(dim=-1, keepdim=True)
        normalized_tensor_2 = tensor_2 / tensor_2.norm(dim=-1, keepdim=True)
        return (normalized_tensor_1 * normalized_tensor_2).sum(dim=-1)



    # Use the precomputed character-similarity dictionary to aggregate spatial reference features.
    def Get_style_global(self, trg_unis, ref_unis, reference_feats, chars_sim_dict):
        """
        计算reference_set经过content_encodr和conten_feature的相似性权重
        reference_content_features [KB C H W]
        content_feature [B C H W]
        reference_feats [B K C H W]
        """

        # vetor_reference = reference_content_features.view(reference_content_features.shape[0], -1)
        # vetor_content = content_feature.view(content_feature.shape[0], -1)
        # global_feature = torch.zeros_like(content_feature)

        list_trg_chars = list(trg_unis)
        list_ref_unis = list(ref_unis)
        # print(list_trg_chars)
        # print(chars_sim_dict.keys())
        # print("ref_unis",ref_unis)
        B, K, C, H, W = reference_feats.shape
        global_feature = torch.zeros([B, C, H, W]).cuda()


        for i in range(0, B):
            distance_0 = chars_sim_dict[list_trg_chars[i]][list_ref_unis[i][0]]   

            distance_1 = chars_sim_dict[list_trg_chars[i]][list_ref_unis[i][1]]

            distance_2 = chars_sim_dict[list_trg_chars[i]][list_ref_unis[i][2]]

            distance_3 = chars_sim_dict[list_trg_chars[i]][list_ref_unis[i][3]]


            # distance_4 = chars_sim_dict[list_trg_chars[i]][list_ref_unis[i][4]]

            # distance_5 = chars_sim_dict[list_trg_chars[i]][list_ref_unis[i][5]]

            # distance_6 = chars_sim_dict[list_trg_chars[i]][list_ref_unis[i][6]]

            # distance_7 = chars_sim_dict[list_trg_chars[i]][list_ref_unis[i][7]]

            weight = torch.tensor([distance_0, distance_1, distance_2, distance_3])
            # weight = torch.tensor([distance_0, distance_1, distance_2, distance_3, distance_4, distance_5, distance_6, distance_7])
            t = 1
            weight = F.softmax(weight / t, dim=0)

            global_feature[i] = reference_feats[i][0] * weight[0] + reference_feats[i][1] * weight[1] \
                                + reference_feats[i][2] * weight[2] + reference_feats[i][3] * weight[3]

            # global_feature[i] = reference_feats[i][0] * weight[0] + reference_feats[i][1] * weight[1] + reference_feats[i][2] * weight[2] \
            #                      + reference_feats[i][3] * weight[3] + reference_feats[i][4] * weight[4] + reference_feats[i][5] * weight[5] \
            #                      + reference_feats[i][6] * weight[6] + reference_feats[i][7] * weight[7]

        return global_feature



    # Inference entry point: populate reference memories and synthesize target glyphs.
    def infer(self, in_style_ids, in_imgs, style_sample_index, trg_style_ids,
              content_imgs, learned_components, trg_unis=None, ref_unis=None, chars_sim_dict=None,
              reduction="mean", k_shot_tag=False):
        """
        generate images
        :return:生成图片以及其特征
        """
        in_style_ids = in_style_ids.cuda()
        in_imgs = in_imgs.cuda()

        infer_size = content_imgs.size()[0]
        learned_components = learned_components[:infer_size]

        content_imgs = content_imgs.cuda()

        spatial_reference_feats = self.encode_write_comb_spatial(in_style_ids, style_sample_index, in_imgs)  # [B,C,H,W]
        high_freq_reference_feats  = self.encode_write_comb_high_freq(in_style_ids, style_sample_index, in_imgs)

        if not k_shot_tag:
            spatial_reference_feats = spatial_reference_feats.unsqueeze(1)  # [B,K,C,H,W]
            high_freq_reference_feats = high_freq_reference_feats.unsqueeze(1)
        else:
            KB, C, H, W = spatial_reference_feats.size()
            spatial_reference_feats = torch.reshape(spatial_reference_feats, (KB // self.shot, self.shot, C, H, W))
            KB, C, H, W = high_freq_reference_feats.size()
            high_freq_reference_feats = torch.reshape(high_freq_reference_feats, (KB // self.shot, self.shot, C, H, W))            


        content_feats = self.content_encoder(content_imgs)
        content_feats = content_feats.cuda()

        style_components = self.StyleContentFusion_Es(learned_components, spatial_reference_feats)  # [B,N,C]
        style_components = self.StyleContentFusion_Es_1(style_components, spatial_reference_feats)
        style_components = self.StyleContentFusion_Es_2(style_components, spatial_reference_feats)

        # Use spatially conditioned component tokens as queries for high-frequency reference features.
        sr_features = self.StyleContentFusion_Eh(style_components, high_freq_reference_feats)
        # print(sr_features.shape)

        if k_shot_tag:
            global_style_features = self.Get_style_global(trg_unis, ref_unis, spatial_reference_feats, chars_sim_dict)
            all_features = self.Integrator(sr_features, content_feats, global_style_features)
        else:
            all_features = self.Integrator(sr_features, content_feats, spatial_reference_feats.squeeze())

        out = self.decoder(all_features)

        return out, style_components, sr_features

