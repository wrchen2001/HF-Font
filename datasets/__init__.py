from .ttf_utils import get_filtered_chars, read_font, render

from .lmdbutils import (load_lmdb, load_json, read_data_from_lmdb)
from .dataset_transformer import CombTrainDataset, CombTestDataset, CombTrain_VQ_VAE_dataset, FixedRefDataset
from torch.utils.data import DataLoader
from .datautils import uniform_sample, cyclize


"""
get_comb_trn_loader: 获取用于训练的数据加载器。它接受 LMDB 环境对象 env、环境获取函数 env_get、
配置参数 cfg、训练数据字典 train_dict、数据转换函数 transform 和其他关键字参数。
它首先创建 CombTrainDataset 数据集对象 dset，然后使用 DataLoader 将数据集包装成数据加载器 loader，
设置批量大小为 cfg.batch_size，使用数据集的 collate_fn 进行数据的批处理。
"""
def get_comb_trn_loader(env, env_get, cfg, train_dict, transform, **kwargs):
    """
    get_comb_trn_loader
    """
    dset = CombTrainDataset(
        env,
        env_get,
        train_dict,
        all_content_json=cfg.all_content_json,
        content_font=cfg.content_font,
        **cfg.get('dset_args', {}),
        transform=transform
    )

    loader = DataLoader(dset, batch_size=cfg.batch_size, batch_sampler=None,
                        collate_fn=dset.collate_fn, **kwargs)

    # loader = DataLoader(dset, batch_size=cfg.batch_size, batch_sampler=None, **kwargs)

    return dset, loader

"""
获取用于测试的数据加载器。它接受 LMDB 环境对象 env、环境获取函数 env_get、目标字典 target_dict、
配置参数 cfg、可用字符集 avails、数据转换函数 transform 和其他关键字参数。
与训练加载器类似，它创建了一个 CombTestDataset 数据集对象，然后将其包装成数据加载器。
"""
def get_comb_test_loader(env, env_get, target_dict, cfg, avails, transform, ret_targets=True, **kwargs):
    """
    get_comb_test_loader
    """
    dset = CombTestDataset(
        env,
        env_get,
        target_dict,
        avails,
        all_content_json=cfg.all_content_json,
        content_font=cfg.content_font,
        language=cfg.language,
        transform=transform,
        ret_targets=ret_targets
    )

    # loader = DataLoader(dset, batch_size=cfg.batch_size, **kwargs)

    loader = DataLoader(dset, batch_size=cfg.batch_size,
                        collate_fn=dset.collate_fn, **kwargs)

    return dset, loader


"""
获取用于交叉验证的数据加载器。它接受 LMDB 环境对象 env、环境获取函数 env_get、配置参数 cfg、
数据元信息 data_meta、数据转换函数 transform 和其他关键字参数。
该函数创建不同类型的测试数据集和对应的数据加载器，以进行交叉验证。
"""
def get_cv_comb_loaders(env, env_get, cfg, data_meta, transform, **kwargs):
    n_unis = cfg.cv_n_unis
    n_fonts = cfg.cv_n_fonts

    ufs = uniform_sample(data_meta["valid"]["unseen_fonts"], n_fonts)
    sfs = uniform_sample(data_meta["valid"]["seen_fonts"], n_fonts)
    sus = uniform_sample(data_meta["valid"]["seen_unis"], n_unis)  
    uus = uniform_sample(data_meta["valid"]["unseen_unis"], n_unis)  


    sfsu_dict = {fname: sus for fname in sfs}
    sfuu_dict = {fname: uus for fname in sfs}
    ufsu_dict = {fname: sus for fname in ufs}
    ufuu_dict = {fname: uus for fname in ufs}

    cv_loaders = {
        'sfsu': get_comb_test_loader(env, env_get, sfsu_dict, cfg, data_meta['avail'], transform, **kwargs)[1],
        'sfuu': get_comb_test_loader(env, env_get, sfuu_dict, cfg, data_meta['avail'], transform, **kwargs)[1],
        'ufsu': get_comb_test_loader(env, env_get, ufsu_dict, cfg, data_meta['avail'], transform, **kwargs)[1],
        'ufuu': get_comb_test_loader(env, env_get, ufuu_dict, cfg, data_meta['avail'], transform, **kwargs)[1]
        }

    return cv_loaders


"""
获取用于固定参考的数据加载器。它接受 LMDB 环境对象 env、环境获取函数 env_get、目标字典 target_dict、
参考字符列表 ref_unis、配置参数 cfg、数据转换函数 transform 和其他关键字参数。
它创建一个 FixedRefDataset 数据集对象，然后将其包装成数据加载器。
"""

def get_fixedref_loader(env, env_get, target_dict, ref_unis, cfg, transform, **kwargs):
    """
    inference
    """
    dset = FixedRefDataset(env,
                           env_get,
                           target_dict,
                           ref_unis,
                           k_shot=cfg.kshot,
                           all_content_json=cfg.all_content_json,
                           content_font=cfg.content_font,
                           language=cfg.language,
                           transform=transform,
                           ret_targets=False
                           )

    loader = DataLoader(dset, batch_size=cfg.batch_size,
                        collate_fn=dset.collate_fn, **kwargs)

    return loader
