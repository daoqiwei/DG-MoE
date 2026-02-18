import os.path as osp
from collections import OrderedDict
import math
import copy
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
# from dassl.optim import build_optimizer, build_lr_scheduler
from dassl.optim import build_lr_scheduler

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from torch.utils.checkpoint import checkpoint

_tokenizer = _Tokenizer()



def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    design_details = {"trainer": 'MaPLe',
                      "vision_depth": 0,
                      "language_depth": 0, "vision_ctx": 0,
                      "language_ctx": 0,
                      "maple_length": cfg.TRAINER.MAPLE.N_CTX}
    model = clip.build_model(state_dict or model.state_dict(), design_details)

    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, compound_prompts_deeper_text):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        # Pass as the list, as nn.sequential cannot process multiple arguments in the forward pass
        combined = [x, compound_prompts_deeper_text, 0]  # third argument is the counter which denotes depth of prompt
        outputs = self.transformer(combined)
        x = outputs[0]  # extract the x back from here
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x


class MultiModalPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.MAPLE.N_CTX
        ctx_init = cfg.TRAINER.MAPLE.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        self.K = 4  ####    --daoqiwei
        self.gate = nn.Sequential(      ###--daoqiwei
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, self.K)
        )
        self.image_encoder = clip_model.visual     ###--daoqiwei
        self.register_buffer("tau", torch.tensor(2.0))  ###--daoqiwei
        # Default is 1, which is compound shallow prompting
        assert cfg.TRAINER.MAPLE.PROMPT_DEPTH >= 1, "For MaPLe, PROMPT_DEPTH should be >= 1"
        self.compound_prompts_depth = cfg.TRAINER.MAPLE.PROMPT_DEPTH  # max=12, but will create 11 such shared prompts
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init and (n_ctx) <= 4:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = n_ctx
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            # random initialization
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)
        print('MaPLe design: Multi-modal Prompt Learning')
        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of MaPLe context words (tokens): {n_ctx}")
        # These below, related to the shallow prompts
        # Linear layer so that the tokens will project to 512 and will be initialized from 768
        self.proj = nn.Linear(ctx_dim, 768)
        self.proj.half()
        
        ctx_vectors_k = ctx_vectors.unsqueeze(0).repeat(self.K, 1, 1)   ####--daoqiwei
        self.ctx = nn.Parameter(ctx_vectors_k + torch.randn_like(ctx_vectors_k) * 1e-4)         ###--daoqiwei
        # These below parameters related to the shared prompts
        # Define the compound prompts for the deeper layers

        # Minimum can be 1, which defaults to shallow MaPLe
        # compound prompts
        self.compound_prompts_text_all = nn.ParameterList([
            nn.Parameter(torch.empty(self.K, n_ctx, 512)) 
            for _ in range(self.compound_prompts_depth - 1)
        ])
        for single_para in self.compound_prompts_text_all:
            nn.init.normal_(single_para, std=0.02)


        # Also make corresponding projection layers, for each prompt
        single_layer = nn.Linear(ctx_dim, 768)
        self.compound_prompt_projections = _get_clones(single_layer, self.compound_prompts_depth - 1)

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  # (n_cls, n_tkn)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.dtype = clip_model.dtype

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        # dim0 is either batch_size (during training) or n_cls (during testing)
        # ctx: context tokens, with shape of (dim0, n_ctx, ctx_dim)
        # prefix: the sos token, with shape of (n_cls, 1, ctx_dim)
        # suffix: remaining tokens, with shape of (n_cls, *, ctx_dim)

        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        concat_dim = 2 if ctx.dim() == 4 else 1
        prompts = torch.cat(
            [
                prefix,  # (dim0, 1, dim)
                ctx,  # (dim0, n_ctx, dim)
                suffix,  # (dim0, *, dim)
            ],
            dim=concat_dim,
        )

        return prompts

    def forward(self,image):        ###--daoqiwei 增加了两个参数（image和tau）
        
        with torch.no_grad():       ####--daoqiwei
            img_feat = self.image_encoder(image.type(self.dtype)) 
            img_feat = F.normalize(img_feat, dim=-1)
        
        gate_logits = self.gate(img_feat.float())
        
        w_soft = F.softmax(gate_logits / self.tau, dim=-1)   # [B,K]

        # Top-1 hard routing
        idx = torch.argmax(w_soft, dim=-1)                  # [B]
        w_hard = F.one_hot(idx, num_classes=self.K).type_as(w_soft)  # [B,K]

        # Straight-through: forward 用 hard，backward 用 soft
        w = w_hard.detach() - w_soft.detach() + w_soft      # [B,K]

        # 用“硬选择”生成视觉 prompt（但梯度仍回到 gate）
        ctx_visual = torch.einsum('bk,knd->bnd', w.to(self.ctx.dtype), self.ctx)  # [B,n_ctx,512]
        shared_ctx_visual = self.proj(ctx_visual.to(self.proj.weight.dtype))



        ctx_text_all = self.ctx.unsqueeze(1).expand(-1, self.n_cls, -1, -1)
        
        prefix = self.token_prefix
        suffix = self.token_suffix

        prompts_list = []
        for k in range(self.K):
            # 取出第 k 个专家的 ctx [n_cls, n_ctx, dim]
            # construct_prompts 内部会自动拼接 prefix/suffix
            # 注意：prefix/suffix 在这里不需要 expand batch，只需要匹配 n_cls
            p = self.construct_prompts(ctx_text_all[k], prefix, suffix)
            prompts_list.append(p)
            
        prompts_all_experts = torch.stack(prompts_list, dim=0)

        
        visual_deep_prompts = []
        for index, layer in enumerate(self.compound_prompt_projections):
            # 取出第 index 层的所有 K 个专家参数: [K, n_ctx, 512]
            expert_deep_params = self.compound_prompts_text_all[index]
            
            # 使用 w [B, K] 动态提取/混合出当前 Batch 专属的深层 Prompt: [B, n_ctx, 512]
            # 这一步是让深层 Transformer 也实现 MoE 的核心！
            target_deep_ctx = torch.einsum('bk,knd->bnd', w.to(expert_deep_params.dtype), expert_deep_params)
            
            visual_deep_prompts.append(layer(target_deep_ctx))
            
        
        return prompts_all_experts, shared_ctx_visual, self.compound_prompts_text_all, visual_deep_prompts, w

class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = MultiModalPromptLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def forward(self, image, label=None):
        
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        prompts_all, shared_ctx_v, deep_prompts_text, deep_prompts_vision, w = self.prompt_learner(image)
        K, N, L, D = prompts_all.shape
        prompts_flat = prompts_all.view(K * N, L, D)
        tokenized_prompts_expanded = self.tokenized_prompts.unsqueeze(0).expand(K, -1, -1).reshape(K * N, -1)


        # 定义 wrapper (checkpoint 需要函数)
        def run_text_encoder_chunk(p, t, d):
            return self.text_encoder(p, t, d)

        # 每次只算 500 个，防止 32G 显存炸裂
        # 如果依然 OOM，把这里改成 250
        micro_batch_size = 1000 
        text_feats_list = []
        

        for i in range(0, prompts_flat.shape[0], micro_batch_size):
            p_chunk = prompts_flat[i : i + micro_batch_size]
            t_chunk = tokenized_prompts_expanded[i : i + micro_batch_size]
            # 注意：deep_prompts_text 通常是共享的，不需要切片
            feat_chunk = checkpoint(run_text_encoder_chunk, p_chunk, t_chunk, deep_prompts_text)
            text_feats_list.append(feat_chunk)
            
        # 拼回去 -> [4000, 512]
        text_features = torch.cat(text_feats_list, dim=0) # [K*N, 512]
        text_features = text_features.view(K, N, -1) # [K, n_cls, 512]
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)


        image_features = self.image_encoder(image.type(self.dtype), shared_ctx_v, deep_prompts_vision)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True) # [B, 512]

        logits_per_expert = torch.einsum('bd,knd->kbn', image_features, text_features)

        w_expanded = w.permute(1, 0).unsqueeze(-1)
        logits = (logits_per_expert * w_expanded).sum(dim=0)
        
        logits = logits * logit_scale


        if self.prompt_learner.training:
            # Cross Entropy
            loss_ce = F.cross_entropy(logits, label)
            
            # Load Balancing Loss (必须加，防止坍塌)
           # 用 hard onehot 的负载均衡（counts）
            with torch.no_grad():
                idx = torch.argmax(w, dim=-1)  # w forward 是 onehot，等价 hard
                assign = F.one_hot(idx, num_classes=K).float()  # [B,K]

            load = assign.mean(dim=0) + 1e-6

            # 推荐：CV^2（比钉死均值更合理）
            loss_lb = load.var() / (load.mean() ** 2)

            
            # Diversity Loss
            ctx = self.prompt_learner.ctx
            ctx_flat = ctx.reshape(K, -1)
            ctx_flat = F.normalize(ctx_flat, dim=-1)
            sim = torch.matmul(ctx_flat, ctx_flat.t())
            loss_div = (sim - torch.eye(K, device=sim.device)).pow(2).sum()

            # 建议稍微调高 loss_lb 的权重，因为 Logits 混合比特征混合更难对齐
            total_loss = loss_ce + 0.01 * loss_lb + 1e-3 * loss_div
            return total_loss

        return logits, w


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


@TRAINER_REGISTRY.register()
class MaPLe(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.MAPLE.PREC in ["fp16", "fp32", "amp"]

    def build_optimizer(self):      ###--daoqiwei   替代Dassl库中函数 
        cfg = self.cfg
        
        # 1. 筛选出需要更新的参数
        # gate_params 使用更高学习率，prompt_params 使用基础学习率
        gate_params = []
        prompt_params = []
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if "gate" in name:
                    gate_params.append(param)
                else:
                    prompt_params.append(param)

        # 2. 构造参数组
        # 这样你就绕开了 Dassl 的通用构建，实现了自定义 LR
        optim_groups = [
            {"params": prompt_params, "lr": cfg.OPTIM.LR},
            {"params": gate_params, "lr": cfg.OPTIM.LR * 5}
        ]

        # 3. 根据配置选择优化器类型 (Dassl 通常支持 AdamW/SGD)
        if cfg.OPTIM.NAME == "adamw":
            optimizer = torch.optim.AdamW(
                optim_groups,
                weight_decay=cfg.OPTIM.WEIGHT_DECAY
            )
        else:
            optimizer = torch.optim.SGD(
                optim_groups,
                momentum=cfg.OPTIM.MOMENTUM,
                weight_decay=cfg.OPTIM.WEIGHT_DECAY
            )
            
        print(f"Custom Optimizer built: Gate LR = {cfg.OPTIM.LR * 5}")
        return optimizer


    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)

        if cfg.TRAINER.MAPLE.PREC == "fp32" or cfg.TRAINER.MAPLE.PREC == "amp":
            # CLIP's default precision is fp16
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        print("Turning off gradients in both the image and the text encoder")
        name_to_update = "prompt_learner"

        for name, param in self.model.named_parameters():
            if name_to_update not in name:
                # Make sure that VPT prompts are updated
                if "VPT" in name:
                    param.requires_grad_(True)
                else:
                    param.requires_grad_(False)

        # Double check
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        print(f"Parameters to be updated: {enabled}")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        # NOTE: only give prompt_learner to the optimizer
        self.optim = self.build_optimizer()     ####--daoqiwei
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("MultiModalPromptLearner", self.model, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.MAPLE.PREC == "amp" else None

        # Note that multi-gpu training could be slow because CLIP's size is
        # big, which slows down the copy operation in DataParallel
        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        model = self.model
        optim = self.optim
        scaler = self.scaler

        t_start, t_end = 2.0, 0.7 
        total_steps = self.max_epoch * self.num_batches
        current_step = self.epoch * self.num_batches + self.batch_idx
        
        # 线性退火公式
        current_tau = t_start + (t_end - t_start) * (current_step / total_steps)
        
        # 将 tau 注入模型 (考虑到 DataParallel，需要判断 .module)
        model_root = model.module if hasattr(model, "module") else model
        # 假设你在 PromptLearner 的 __init__ 里 register_buffer 了 'tau'
        model_root.prompt_learner.tau.fill_(current_tau)

        prec = self.cfg.TRAINER.MAPLE.PREC
        if prec == "amp":
            with autocast():
                loss = model(image, label)
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            loss = model(image, label)
            optim.zero_grad()
            loss.backward()
            optim.step()

        loss_summary = {"loss": loss.item()}

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary
    
    
    ###--daoqiwei   增加指标打印
    @torch.no_grad()
    def test(self, split=None):
        """
        重写测试函数：
        1. 手动解包 (logits, w)，修复 AttributeError
        2. 统计 MoE 专家使用情况
        3. 计算准确率
        """
        self.set_model_mode("eval")
        self.evaluator.reset()

        # 修复 split 获取逻辑 (绕过不存在的 get_test_split)
        if split is None:
            split = self.cfg.TEST.SPLIT

        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
        else:
            split = "test"  # 默认回退到 test
            data_loader = self.test_loader

        print(f"Evaluate on the *{split}* set (Manual Loop)...")

        all_w = []
        
        # --- 手动循环开始 ---
        # 既然用了 Dassl，我们手动复刻它的评估循环，但在中间加入了解包逻辑
        for batch_idx, batch in enumerate(data_loader):
            input, label = self.parse_batch_test(batch)
            
            # 【核心修复】手动解包！
            # 模型返回 (logits, w)，我们只把 logits 喂给评估器
            output, w = self.model(input)
            
            # 收集 Gate 权重用于统计
            all_w.append(w.cpu())

            # 让 Dassl 的评估器处理 logits 和 label
            self.evaluator.process(output, label)
        # -------------------

        # --- 统计 MoE 指标 ---
        if len(all_w) > 0:
            all_w = torch.cat(all_w, dim=0)  # [Total_Samples, K]
            
            # 1. 平均权重分布
            mean_w = all_w.mean(dim=0)
            
            # 2. 熵 (Entropy): 衡量路由的混乱程度
            # H = -sum(p * log(p))
            sample_entropy = - (all_w * torch.log(all_w + 1e-6)).sum(dim=1)
            avg_entropy = sample_entropy.mean()
            
            # 3. 有效专家数 (Effective K): exp(Entropy)
            effective_K = torch.exp(avg_entropy)
            
            # 4. 坍塌分数: 看看是不是变成 One-hot 了 (越接近 1 越硬)
            collapse_score = all_w.max(dim=1)[0].mean()

            print(f"\n>>>> MoE Gating Stats [{split}] <<<<")
            print(f"Mean Weights: {[f'{x:.4f}' for x in mean_w.tolist()]}")
            print(f"Avg Entropy : {avg_entropy.item():.4f}")
            print(f"Effective K : {effective_K.item():.4f} / {all_w.shape[1]}")
            print(f"Collapse Sc : {collapse_score.item():.4f}")
            print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n")

        # --- 最终计算准确率 ---
        results = self.evaluator.evaluate()

        return results

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            # Ignore fixed token vectors
            if "prompt_learner.token_prefix" in state_dict:
                del state_dict["prompt_learner.token_prefix"]

            if "prompt_learner.token_suffix" in state_dict:
                del state_dict["prompt_learner.token_suffix"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)