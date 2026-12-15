import torch
import torch.nn as nn

"""
这个函数用于判断一个模型中是否使用了批量归一化（Batch Normalization，简称BN）层。
它通过遍历模型的所有模块，检查每个模块是否是 nn.BatchNorm1d、nn.BatchNorm2d 或者 nn.BatchNorm3d 类型的实例。
如果找到任何一个 BN 层，则返回 True，表示模型中使用了 BN；如果遍历完整个模型都没有找到 BN 层，则返回 False，表示模型中没有使用 BN。
"""
def has_bn(model):
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            return True

    return False

"""
这个函数用于将形状为 [B*3, ...] 的张量重新转换为形状为 [B, 3, ...] 的张量。
通常，这种操作是用于将来自组件批次（component batch）的张量重新组合为正常的批次。
参数 t 是来自组件批次的张量，其形状为 [B, 3, ...]。函数通过查看张量的形状，以确定如何重新组织张量的维度，并返回形状为 [B, 3, ...] 的张量。
"""
def unflatten_B(t):
    """ Unflatten [B*3, ...] tensor to [B, 3, ...] tensor
    t is flattened tensor from component batch, which is [B, 3, ...] tensor
    """
    shape = t.shape
    return t.view(shape[0]//3, 3, *shape[1:])


"""
这个函数用于将预训练模型的参数加载到当前模型中。它接受两个参数，model 是当前模型，pre_weight 是从预训练模型中加载的参数。
函数首先获取当前模型的参数字典 model_dict，然后筛选出 pre_weight 中在 model_dict 中存在的参数。
接着，它将这些筛选出的参数更新到 model_dict 中，并使用 model_dict 更新当前模型的参数。
"""
def overwrite_weight(model, pre_weight):
    model_dict = model.state_dict()
    pre_weight = {k: v for k, v in pre_weight.items() if k in model_dict}

    model_dict.update(pre_weight)
    model.load_state_dict(model_dict)


"""
这个函数用于加载检查点文件，并将其中保存的模型参数、优化器状态和训练信息加载到对应的对象中。
它接受检查点文件的路径 path，以及生成器模型 gen、判别器模型 disc、生成器优化器 g_optim、判别器优化器 d_optim、生成器学习率调度器 g_scheduler 
和判别器学习率调度器 d_scheduler。
函数首先使用 torch.load 加载检查点文件，然后分别将生成器模型、生成器优化器和生成器学习率调度器的状态加载到对应的对象中。
如果判别器模型不为 None，则也加载判别器模型、判别器优化器和判别器学习率调度器的状态。
最后，函数返回加载后的起始 epoch 数和损失值。
"""
def load_checkpoint(path, gen, disc, g_optim, d_optim, g_scheduler, d_scheduler):
    """
    load_ckeckpoint
    """
    ckpt = torch.load(path)

    gen.load_state_dict(ckpt['generator'])
    g_optim.load_state_dict(ckpt['optimizer'])
    g_scheduler.load_state_dict(ckpt['g_scheduler'])

    if disc is not None:
        disc.load_state_dict(ckpt['discriminator'])
        d_optim.load_state_dict(ckpt['d_optimizer'])
        d_scheduler.load_state_dict(ckpt['d_scheduler'])

    st_epoch = ckpt['epoch'] + 1
    loss = ckpt['loss']

    return st_epoch, loss
