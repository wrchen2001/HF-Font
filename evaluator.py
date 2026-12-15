from pathlib import Path

import torch
import numpy as np
import utils
import os
import tqdm
import cv2
from datasets import cyclize
from utils import Logger
from datasets import load_lmdb, read_data_from_lmdb


"""
这是一个装饰器函数torch_eval，它接受一个函数val_fn作为参数。
在被装饰的函数中，通过@torch.no_grad()装饰器确保函数执行期间不计算梯度。
在装饰的函数内部，首先将生成器模型设置为评估模式(gen.eval())，然后调用val_fn函数进行验证，并返回验证结果。
最后，将生成器模型设置为训练模式(gen.train())
"""
def torch_eval(val_fn):
    @torch.no_grad()
    def decorated(self, gen, *args, **kwargs):
        gen.eval()
        ret = val_fn(self, gen, *args, **kwargs)
        gen.train()
        return ret

    return decorated


"""
这是Evaluator类的初始化方法，用于初始化评估器。
它接受环境、环境获取器、配置、日志记录器、批量大小、
转换器、内容字体和是否使用半精度等参数，并将它们存储在类的实例变量中
"""
class Evaluator:
    def __init__(self, env, env_get, cfg, logger, batch_size, transform,
                 content_font, use_half=False):
        # torch.backends.cudnn.benchmark = True

        self.env = env
        self.env_get = env_get
        self.logger = logger
        # self.writer = writer
        self.batch_size = batch_size
        self.transform = transform
        self.k_shot = cfg.kshot
        self.content_font = content_font
        self.use_half = use_half
        self.size = cfg.input_size

    
    """
    这是一个方法cp_validation，用于进行模型验证并保存验证结果。
    它接受生成器模型gen、验证数据加载器cv_loaders、当前训练步数step、学习组件、字符相似度字典等参数。
    然后，遍历每个验证数据加载器，调用comparable_val_saveimg方法进行验证和保存结果
    """
    def cp_validation(self, gen, cv_loaders, step, learned_components, chars_sim_dict, phase="fact", reduction='mean',
                      ext_tag=""):
        """
        cp_validation
        """

        for tag, loader in cv_loaders.items():
            self.comparable_val_saveimg(gen, loader, step, learned_components, chars_sim_dict,
                                        tag=f"comparable_{tag}_{ext_tag}",
                                        phase=phase, reduction=reduction)


    """
    这是一个方法comparable_val_saveimg，用于对验证结果进行处理并生成一个可以直观比较的图像网格。
    它使用@torch_eval装饰器确保在推理过程中不计算梯度。
    首先，获取每个数据加载器中未见过的字符数量，然后调用infer_loader方法进行推理，得到验证结果。
    最后，调用utils.make_comparable_grid方法生成一个图像网格，并将其返回。
    """
    @torch_eval
    def comparable_val_saveimg(self, gen, loader, step, learned_components, chars_sim_dict, phase="fact",
                               tag='comparable', reduction='mean'):
        n_row = loader.dataset.n_uni_per_font
        compare_batches = self.infer_loader(gen, loader, learned_components, chars_sim_dict, phase=phase,
                                            reduction=reduction)
        comparable_grid = utils.make_comparable_grid(*compare_batches[::-1], nrow=n_row)
        # self.writer.add_image(tag, comparable_grid, global_step=step)
        return comparable_grid


    """
    这是一个方法infer_loader，用于对数据加载器中的数据进行推理并获取生成器模型的输出结果。
    它使用@torch_eval装饰器确保在推理过程中不计算梯度。
    首先，遍历数据加载器中的每个批次数据，然后调用生成器模型的infer方法进行推理。
    推理完成后，将生成的图像结果整理成所需的格式并存储在outs、trgs和styles列表中，并最终返回这些列表。
    """
    @torch_eval
    def infer_loader(self, gen, loader, learned_components, chars_sim_dict, phase, reduction="mean"):


        outs = []
        trgs = []
        styles = []

        for i, (style_ids, style_imgs, trg_ids, trg_unis, style_sample_index,
                trg_sample_index, content_imgs, trg_uni, style_unis, *trg_imgs) in enumerate(loader):


            out, _, _ = gen.infer(style_ids, style_imgs, style_sample_index, trg_ids, content_imgs,
                                  learned_components, trg_uni, style_unis, chars_sim_dict, k_shot_tag=True,
                                  reduction=reduction)

            batch_size = out.shape[0]
            out_images = out.detach().cpu().numpy()
            out_duplicate = np.ones((batch_size * self.k_shot, 1, self.size, self.size))

            for idx in range(batch_size):
                for j in range(self.k_shot):
                    out_duplicate[idx * self.k_shot + j, ...] = out_images[idx, ...]

            outs.append(torch.Tensor(out_duplicate))

            for style_img in style_imgs:
                style_duplicate = np.ones((1, 1, self.size, self.size))
                style_duplicate[:, :, :, :] = style_img.unsqueeze(1).detach().cpu()
                styles.append(torch.Tensor(style_duplicate))

            if trg_imgs:
                trg_images = trg_imgs[0].detach().cpu().numpy()
                trg_duplicate = np.zeros((batch_size * self.k_shot, 1, self.size, self.size))
                for idx in range(batch_size):
                    for j in range(self.k_shot):
                        trg_duplicate[idx * self.k_shot + j, ...] = trg_images[idx, ...]
                trgs.append(torch.Tensor(trg_duplicate))

        ret = (torch.cat(outs).float(),)
        if trgs:
            ret += (torch.cat(trgs).float(),)

        ret += (torch.cat(styles).float(),)
        return ret

    def normalize(self, tensor, eps=1e-5):
        """ Normalize tensor to [0, 1] """
        # eps=1e-5 is same as make_grid in torchvision.
        minv, maxv = tensor.min(), tensor.max()
        tensor = (tensor - minv) / (maxv - minv + eps)
        return tensor



    @torch_eval
    def save_each_imgs(self, gen, loader, ori_img_root, learned_components, chars_sim_dict, save_dir, reduction='mean'):
        '''
        save_each_imgs
        '''
        font_name = os.path.basename(save_dir)
        output_folder = os.path.join(save_dir, 'images')
        os.makedirs(output_folder, exist_ok=True)
        ch_list_check = []

        i = 0
        while i < len(loader):
            for i, (style_ids, style_imgs, trg_ids, trg_unis, style_uni, style_sample_index, trg_sample_index,
                    content_imgs, trg_uni, style_unis) in enumerate(loader):  # 

                print(i)

                out, _, _ = gen.infer(style_ids, style_imgs, style_sample_index, trg_ids, content_imgs,
                                      learned_components, trg_uni, style_unis, chars_sim_dict, k_shot_tag=True,
                                      reduction=reduction)
                dec_unis = trg_unis.detach().cpu().numpy()
                style_dec_unis = style_uni.detach().cpu().numpy()
                font_ids = trg_ids.detach().cpu().numpy()
                images = out.detach().cpu()  # [B, 1, 128, 128]
                for idx, (dec_uni, font_id, image) in enumerate(zip(dec_unis, font_ids, images)):
                    font_name = loader.dataset.fonts[font_id]  # name.ttf
                    uni = hex(dec_uni)[2:].upper().zfill(4)
                    ch = '\\u{:s}'.format(uni).encode().decode('unicode_escape')
                    image = self.normalize(image)
                    # final_img = torch.permute(torch.clip(image * 255, min=0, max=255), (1, 2, 0)).cpu().numpy()
                    final_img = torch.clip(image * 255, min=0, max=255).permute(1, 2, 0).cpu().numpy()
                    if final_img.shape[-1] == 1:
                        final_img = final_img.squeeze(-1)  # [128, 128]

                    dst_path = os.path.join(output_folder, ch + '.png')
                    ch_list_check.append(ch)
                    cv2.imwrite(dst_path, final_img)
            i += 1

        print('num_saved_img: ', len(ch_list_check))
        return output_folder
