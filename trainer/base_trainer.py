import copy
import random
import torch.nn.functional as F
import utils
from pathlib import Path
from .trainer_utils import *
try:
    from apex import amp
except ImportError:
    print('failed to import apex')



class BaseTrainer:
    def __init__(self, gen, disc, g_optim, d_optim, g_scheduler, d_scheduler,
                 logger, evaluator, cv_loaders, cfg):



        self.gen = gen
        self.gen_ema = copy.deepcopy(self.gen)

        self.g_optim = g_optim
        self.g_scheduler = g_scheduler

        self.disc = disc
        self.d_optim = d_optim
        self.d_scheduler = d_scheduler
        self.cfg = cfg

        self.cross_entropy_loss = nn.CrossEntropyLoss()

        self.batch_size = cfg.batch_size
        self.num_component_object = cfg.num_embeddings
        self.num_channels = cfg.num_channels
        self.num_postive_samples = cfg.num_positive_samples

        [self.gen, self.gen_ema, self.disc], [self.g_optim, self.d_optim] = self.set_model(
            [self.gen, self.gen_ema, self.disc],
            [self.g_optim, self.d_optim],
        )


        self.logger = logger
        self.evaluator = evaluator
        self.cv_loaders = cv_loaders

        self.step = 1

        self.g_losses = {}
        self.d_losses = {}

        self.projection_style = nn.Sequential(
            nn.Linear(in_features=256, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=128)
        ).cuda()



    def set_model(self, models, opts):
        # if torch.cuda.device_count()>1:
        #     models = nn.DataParallel(models)

        return models, opts



    def clear_losses(self):
        """ Integrate & clear loss json_dict """
        # g losses
        loss_dic = {k: v.item() for k, v in self.g_losses.items()}
        loss_dic['g_total'] = sum(loss_dic.values())
        # d losses
        loss_dic.update({k: v.item() for k, v in self.d_losses.items()})

        self.g_losses = {}
        self.d_losses = {}

        return loss_dic


    # Update the exponential moving average of the generator.
    def accum_g(self, decay=0.999):
        par1 = dict(self.gen_ema.named_parameters())
        par2 = dict(self.gen.named_parameters())

        for k in par1.keys():
            par1[k].data.mul_(decay).add_(par2[k].data, alpha=(1 - decay))

    def train(self):
        return
    

    """
    这个方法用于获取分离的码本。它创建了一个全零的张量 component_objects，其形状为 [B, N, C]，
    其中 B 是批量大小，N 是组件数量，C 是通道数。
    然后，它将 component_embeddings 加到 component_objects 上，并使用 detach() 方法将其从计算图中分离出来，最后返回分离的码本
    """
    def get_codebook_detach(self, component_embeddings):
        component_objects = torch.zeros(self.num_component_object, self.num_channels).cuda()
        component_objects = component_objects + component_embeddings  # [N,C]
        component_objects = component_objects.unsqueeze(0)
        component_objects = component_objects.repeat(self.batch_size, 1, 1)  # [B N C]

        return component_objects.detach()




    def add_pixel_loss(self, out, target, self_infer):
        """
        add_pixel_loss
        """
        # target_variance = torch.var(target)
        # loss1 = F.mse_loss(out, target, reduction="mean") / target_variance * self.cfg['pixel_w']
        # loss2 = F.mse_loss(self_infer, target, reduction="mean") / target_variance * self.cfg['pixel_w']

        loss1 = F.l1_loss(out, target, reduction="mean") * self.cfg['pixel_w']
        loss2 = F.l1_loss(self_infer, target, reduction="mean") * self.cfg['pixel_w']
        self.g_losses['pixel'] = loss1 + loss2
        return loss1 + loss2


    def compute_contrastive_loss(self, feat_q, feat_k, tau, index):
        """
        compute_contrastive_loss
        """
        out = torch.mm(feat_q, feat_k.transpose(1, 0)) / tau
        # loss = self.cross_entropy_loss(out, torch.zeros(out.size(0), dtype=torch.long, device=feat_q.device))
        loss = self.cross_entropy_loss(out, torch.tensor([index], dtype=torch.long, device=feat_q.device))

        return loss



    def take_contrastive_feature(self, input):
        # out = self.enc_style(input)
        out = self.projection_style(input)
        out = out / torch.norm(out, p=2, dim=1, keepdim=True)
        return out


    # Compute the original component-level style contrastive objective.
    def style_contrastive_loss(self, style_components_1, style_components_2, batch_size):
        _, N, _ = style_components_1.shape
        style_contrastive_loss = 0
        if self.cfg['contrastive_w'] == 0:
            return style_contrastive_loss

        style_up = self.take_contrastive_feature(style_components_1)
        style_down = self.take_contrastive_feature(style_components_2)

        # print(style_components_1.shape, style_components_2.shape)

        for s in range(batch_size):



            if s == 0:
                negative_style_up = style_up[1:].transpose(0, 1)
                negative_style_down = style_down[1:].transpose(0, 1)

            if s == batch_size - 1:
                negative_style_up = style_up[:batch_size - 1].transpose(0, 1)
                negative_style_down = style_down[:batch_size - 1].transpose(0, 1)

            else:
                negative_style_up = torch.cat([style_up[0:s], style_up[s + 1:]], 0).transpose(0, 1)
                negative_style_down = torch.cat([style_down[0:s], style_down[s + 1:]], 0).transpose(0, 1)


            index_up = torch.LongTensor(random.sample(range(batch_size - 1), 5))
            index_down = torch.LongTensor(random.sample(range(batch_size - 1), 5))


            negative_style_up = torch.index_select(negative_style_up, 1, index_up.cuda())
            negative_style_down = torch.index_select(negative_style_down, 1, index_down.cuda())


            for i in range(N):

                style_comparisons_up = torch.cat([style_down[s][i:i + 1], negative_style_up[i]], 0)


                style_contrastive_loss += self.compute_contrastive_loss(style_up[s][i:i + 1],
                                                                        style_comparisons_up, 0.2, 0)

                style_comparisons_down = torch.cat([style_up[s][i:i + 1], negative_style_down[i]], 0)

                style_contrastive_loss += self.compute_contrastive_loss(style_down[s][i:i + 1],
                                                                        style_comparisons_down, 0.2, 0)

        style_contrastive_loss /= N

        style_contrastive_loss *= self.cfg['contrastive_w']
        self.g_losses['contrastive'] = style_contrastive_loss  

        return style_contrastive_loss
    



    # Compute the original two-view high-frequency contrastive term; detached features prevent this term from backpropagating to their encoders.
    def style_supcon_loss(self, high_freq_reference_feats_1, high_freq_reference_feats_2):
        style_supcon_loss = 0
        if self.cfg["contrastive_h"] == 0:
            return style_supcon_loss
        
        device = (torch.device('cuda') if high_freq_reference_feats_1.is_cuda else torch.device('cpu'))
        # print(high_freq_reference_feats_1.shape)  [8, 4, 256, 16, 16]

        B, N, C, H, W = high_freq_reference_feats_1.shape

        # Preserve the original detach and CUDA transfer. See RELEASE_REVIEW.md for gradient implications.
        feat1 = high_freq_reference_feats_1.view(B, -1).detach().cuda()
        feat2 = high_freq_reference_feats_2.view(B, -1).detach().cuda()

        feat1 = nn.functional.normalize(feat1, dim=1)
        feat2 = nn.functional.normalize(feat2, dim=1)        

        features = torch.stack([feat1, feat2], dim=1)

        temperature = 0.07
        base_temperature = 0.07
        constrast_mode = 'all'

        if len(features.shape) <3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) >3:
            features = features.view(features.shape[0], features.shape[1], -1)
        
        batch_size = features.shape[0]
        labels = torch.arange(batch_size).contiguous().view(-1, 1).to(device)
        mask = torch.eq(labels, labels.T).float().to(device)

        constrast_count = features.shape[1]
        constrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)

        anchor_feature = constrast_feature
        anchor_count = constrast_count
        
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, constrast_feature.T),
            temperature
        )

        logits_max, _ = torch.max(anchor_dot_contrast, dim = 1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Repeat the positive-pair mask across views and remove self-comparisons.
        mask = mask.repeat(anchor_count, constrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size*anchor_count).view(-1,1).to(device),
            0
        )
        mask = mask*logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        mean_log_prob_pos = (mask*log_prob).sum(1) / mask.sum(1)
        loss = - (temperature / base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        style_supcon_loss = loss*self.cfg['contrastive_h']
        self.g_losses['contrastive_h'] = style_supcon_loss  

        return style_supcon_loss




    def add_gan_g_loss(self, real_font, real_uni, fake_font, fake_uni):
        """
        add_gan_g_loss
        """
        if self.cfg['gan_w'] == 0.:
            return 0.

        g_loss = -(fake_font.mean() + fake_uni.mean())
        g_loss *= self.cfg['gan_w']
        self.g_losses['gen'] = g_loss

        return g_loss
    


    def add_gan_d_loss(self, real_font, real_uni, fake_font, fake_uni):
        """
        add_gan_d_loss
        """
        if self.cfg['gan_w'] == 0.:
            return 0.

        d_loss = (F.relu(1. - real_font).mean() + F.relu(1. + fake_font).mean()) + \
                 F.relu(1. - real_uni).mean() + F.relu(1. + fake_uni).mean()

        d_loss *= self.cfg['gan_w']
        self.d_losses['disc'] = d_loss

        return d_loss


    def d_backward(self):
        """
        d_backward
        """
        with utils.temporary_freeze(self.gen):
            d_loss = sum(self.d_losses.values())
            d_loss.backward()
    

    def g_backward(self):
        """
        g_backward
        """
        with utils.temporary_freeze(self.disc):
            g_loss = sum(self.g_losses.values())
            g_loss.backward()

    


    def save(self, cur_loss, method, save_freq=None):
        """
        Args:
            method: all / last
                all: save checkpoint by step
                last: save checkpoint to 'last.pth'
                all-last: save checkpoint by step per save_freq and
                          save checkpoint to 'last.pth' always
        """
        if method not in ['all', 'last', 'all-last']:
            return

        step_save = False
        last_save = False
        if method == 'all' or (method == 'all-last' and self.step % save_freq == 0):
            step_save = True
        if method == 'last' or method == 'all-last':
            last_save = True
        assert step_save or last_save

        save_dic = {
            'generator': self.gen.state_dict(),
            'generator_ema': self.gen_ema.state_dict(),
            'g_scheduler': self.g_scheduler.state_dict(),
            'optimizer': self.g_optim.state_dict(),
            'epoch': self.step,
            'loss': cur_loss
        }

        if self.disc is not None:
            save_dic['discriminator'] = self.disc.state_dict()
            save_dic['d_optimizer'] = self.d_optim.state_dict()
            save_dic['d_scheduler'] = self.d_scheduler.state_dict()

        ckpt_dir = self.cfg['work_dir'] / "checkpoints" / self.cfg['unique_name']
        step_ckpt_name = "{:06d}-{}.pth".format(self.step, self.cfg['name'])
        last_ckpt_name = "last.pth"
        step_ckpt_path = Path.cwd() / ckpt_dir / step_ckpt_name
        last_ckpt_path = ckpt_dir / last_ckpt_name

        log = ""
        if step_save:
            torch.save(save_dic, str(step_ckpt_path))
            log = "Checkpoint is saved to {}".format(step_ckpt_path)

            if last_save:
                utils.rm(last_ckpt_path)
                last_ckpt_path.symlink_to(step_ckpt_path)
                log += " and symlink to {}".format(last_ckpt_path)

        if not step_save and last_save:
            utils.rm(last_ckpt_path)  # last 가 symlink 일 경우 지우고 써줘야 함.
            torch.save(save_dic, str(last_ckpt_path))
            log = "Checkpoint is saved to {}".format(last_ckpt_path)

        self.logger.info("{}\n".format(log))


    def baseplot(self, losses, discs, stats):
        tag_scalar_dic = {
            'train/g_total_loss': losses.g_total.val,
            'train/pixel_loss': losses.pixel.val
        }

        if self.disc is not None:
            tag_scalar_dic.update({
                'train/d_loss': losses.disc.val,
                'train/g_loss': losses.gen.val,
                'train/d_real_font': discs.real_font.val,
                'train/d_real_uni': discs.real_uni.val,
                'train/d_fake_font': discs.fake_font.val,
                'train/d_fake_uni': discs.fake_uni.val,
            })



    def log(self, losses, discs, stats):
        self.logger.info(
            "  Step {step:7d}: L1 {L.pixel.avg:7.4f}  D {L.disc.avg:7.3f}  G {L.gen.avg:7.3f}"
            "  R_font {D.real_font_acc.avg:7.3f}  F_font {D.fake_font_acc.avg:7.3f}"
            "  R_uni {D.real_uni_acc.avg:7.3f}  F_uni {D.fake_uni_acc.avg:7.3f}"
            "  B_stl {S.B_style.avg:5.1f}  B_trg {S.B_target.avg:5.1f}"
            .format(step=self.step, L=losses, D=discs, S=stats))
