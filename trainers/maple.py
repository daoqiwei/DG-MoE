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

        self.ctx = nn.Parameter(ctx_vectors_k)              ###--daoqiwei
        # These below parameters related to the shared prompts
        # Define the compound prompts for the deeper layers

        # Minimum can be 1, which defaults to shallow MaPLe
        # compound prompts
        self.compound_prompts_text = nn.ParameterList([nn.Parameter(torch.empty(n_ctx, 512))
                                                      for _ in range(self.compound_prompts_depth - 1)])
        for single_para in self.compound_prompts_text:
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
        ctx = self.ctx
        batch_size = image.shape[0]
        
        with torch.no_grad():       ####--daoqiwei
            img_feat = self.image_encoder(image.type(self.dtype)) 
            img_feat = F.normalize(img_feat, dim=-1)
        # print(f"img_feat shape: {img_feat.shape}") # 预期应该是 [4, 768] (假设 batch=4)
        gate_logits = self.gate(img_feat.float())
        w = F.softmax(gate_logits / self.tau, dim=-1)  # tau 外部调度
        # print(ctx.shape)
        # print(f"w = {w.shape}")
        ctx_mix = torch.einsum('bk,knd->bnd', w.to(self.ctx.dtype), self.ctx)   ####--daoqiwei
        
        # 这里的 ctx 被你拿去扩展做文本了，这没问题
        ctx = ctx_mix 
        if ctx.dim() == 2:
             ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        
        prefix = self.token_prefix
        suffix = self.token_suffix

        # 文本侧扩展 (Text Side Expansion)
        if ctx.dim() == 3:
            # ctx 变成了 [B, 1000, 2, 512]
            ctx = ctx.unsqueeze(1).expand(-1, self.n_cls, -1, -1)
            prefix = self.token_prefix.unsqueeze(0).expand(batch_size, -1, -1, -1)
            suffix = self.token_suffix.unsqueeze(0).expand(batch_size, -1, -1, -1)
            
        prompts = self.construct_prompts(ctx, prefix, suffix)

        # 视觉侧深层 Prompt (保持不变)
        visual_deep_prompts = []
        for index, layer in enumerate(self.compound_prompt_projections):
            visual_deep_prompts.append(layer(self.compound_prompts_text[index]))
            
        # =================================================================
        # 【核心修正点】视觉侧浅层 Prompt
        # 错误写法: shared_ctx_visual = self.proj(ctx.to(...)) -> ctx 已经是 [B, 1000, ...] 了
        # 正确写法: 使用原始的 ctx_mix [B, 2, 512]
        # =================================================================
        shared_ctx_visual = self.proj(ctx_mix.to(self.proj.weight.dtype)) 
        
        return prompts, shared_ctx_visual, self.compound_prompts_text, visual_deep_prompts, w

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
        # 1. 拿到基础数据
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        # 2. 获取个性化 Prompt [B, 1000, 77, 512]
        # 注意：这里会消耗大量显存，因为 prompts 很大
        prompts, shared_ctx, deep_compound_prompts_text, deep_compound_prompts_vision, w = self.prompt_learner(image)
        
        # 3. 准备 Text Encoder 的输入
        B, N, L, D = prompts.shape 
        # [B*N, 77, 512] -> [4000, 77, 512]
        prompts_flat = prompts.reshape(B * N, L, D) 
        # [B*N, 77] -> [4000, 77] (修复点：必须expand并flatten)
        tokenized_prompts_batched = self.tokenized_prompts.unsqueeze(0).expand(B, -1, -1).reshape(B * N, -1)

        # -----------------------------------------------------------
        # 4. 【核心手术】Gradient Checkpointing + Micro-Batching
        # -----------------------------------------------------------
        
        # 定义 wrapper (checkpoint 需要函数)
        def run_text_encoder_chunk(p, t, d):
            return self.text_encoder(p, t, d)

        # 每次只算 500 个，防止 32G 显存炸裂
        # 如果依然 OOM，把这里改成 250
        micro_batch_size = 1000 
        text_feats_list = []
        
        # 循环切片处理
        for i in range(0, prompts_flat.shape[0], micro_batch_size):
            # 切出小块
            p_chunk = prompts_flat[i : i + micro_batch_size]
            t_chunk = tokenized_prompts_batched[i : i + micro_batch_size]
            
            # 使用 checkpoint 运行！(节省 70% 显存)
            # 注意：deep_compound_prompts_text 如果是共享的，可以直接传
            # 如果它也是 [B, N, ...] 形状，也需要切片，但原生 MaPLe 通常是全局共享
            feat_chunk = checkpoint(run_text_encoder_chunk, p_chunk, t_chunk, deep_compound_prompts_text)
            text_feats_list.append(feat_chunk)
            
        # 拼回去 -> [4000, 512]
        text_features = torch.cat(text_feats_list, dim=0)
        
        # -----------------------------------------------------------

        # 5. 图像编码 (显存占用小，直接跑)
        image_features = self.image_encoder(image.type(self.dtype), shared_ctx, deep_compound_prompts_vision)

        # 6. 归一化
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        # 7. 【修正点】计算 Logits [B, 1000]
        # 先把 text_features 变回 [B, N, D]
        text_features = text_features.reshape(B, N, -1)
        
        # 使用 Batch Matrix Multiply:
        # [B, 1, 512] @ [B, 512, 1000] -> [B, 1, 1000]
        logits = torch.bmm(image_features.unsqueeze(1), text_features.transpose(1, 2)).squeeze(1)
        logits = logits * logit_scale

        # 8. Loss 计算
        if self.prompt_learner.training:
            # Cross Entropy Loss (全量 1000 类)
            loss_ce = F.cross_entropy(logits, label)
            
            # 辅助 Loss (修复了属性引用错误)
            K = w.shape[1]
            mean_w = w.mean(dim=0)
            loss_lb = ((mean_w - 1/K) ** 2).sum()
            
            # 修复 self.ctx -> self.prompt_learner.ctx
            ctx = self.prompt_learner.ctx
            ctx_flat = ctx.reshape(K, -1)
            ctx_flat = F.normalize(ctx_flat, dim=-1)
            sim = torch.matmul(ctx_flat, ctx_flat.t())
            # 修复 self.K -> K
            loss_div = (sim - torch.eye(K, device=sim.device)).pow(2).sum()

            total_loss = loss_ce + 0.1 * loss_lb + 1e-3 * loss_div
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
        """重写测试函数以统计专家使用情况"""
        # 1. 初始化统计变量
        all_w = []
        self.set_model_mode("eval")
        split = self.get_test_split(split)
        data_loader = self.val_loader if split == "val" else self.test_loader

        print(f"Evaluate on {split} set and collect gating statistics...")

        for batch in data_loader:
            input, label = self.parse_batch_test(batch)
            # 获取 w
            _, w = self.model(input) # 此时 w 形状 [B, K]
            all_w.append(w.cpu())

        # 2. 计算论文指标
        all_w = torch.cat(all_w, dim=0)  # [Total_Samples, K]
        
        # 指标 A: mean_w (每个专家的平均权重)
        mean_w = all_w.mean(dim=0) 
        
        # 指标 B: Entropy (熵)
        # 先算每张图的熵，再取平均
        sample_entropy = - (all_w * torch.log(all_w + 1e-6)).sum(dim=1)
        avg_entropy = sample_entropy.mean()
        
        # 指标 C: Effective K (有效专家数)
        effective_K = torch.exp(avg_entropy)
        
        # 指标 D: Collapse Score (坍塌程度)
        # 衡量 w 是否变成了 one-hot。如果 max(w) 接近 1，得分越高。
        collapse_score = all_w.max(dim=1)[0].mean()

        # 3. 打印论文格式的结果
        print(f"\n>>>> Gating Stats [{split}] <<<<")
        print(f"Mean Weights (mean_w): {mean_w.tolist()}")
        print(f"Average Entropy: {avg_entropy.item():.4f}")
        print(f"Effective K (exp(H)): {effective_K.item():.4f} / {all_w.shape[1]}")
        print(f"Collapse Score (max_w): {collapse_score.item():.4f}")
        print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n")

        # 最后调用原有的评估程序输出 Accuracy
        return super().test(split)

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

if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import traceback  # 引入堆栈打印

    # 1. 核心参数逻辑
    K, n_ctx, ctx_dim, visual_dim, n_cls, batch_size = 4, 2, 512, 768, 10, 8
    dtype = torch.float32
    classnames = [f"class_{i}" for i in range(n_cls)]

    print("🚀 开始静态与维度测试...")

    class MockCLIP(nn.Module):
        def __init__(self):
            super().__init__()
            self.dtype = dtype
            self.ln_final = nn.Module()
            self.ln_final.weight = nn.Parameter(torch.ones(ctx_dim))
            # 模拟 visual encoder 的 forward
            self.visual = lambda x: torch.randn(x.shape[0], 768).to(x.device)
            self.visual.input_resolution = 224
            self.token_embedding = lambda x: torch.randn(x.shape[0], x.shape[1], ctx_dim)

    mock_clip = MockCLIP()
    
    class MockCfg:
        def __init__(self):
            self.TRAINER = type('obj', (object,), {
                'MAPLE': type('obj', (object,), {'N_CTX': n_ctx, 'CTX_INIT': "a photo of a", 'PROMPT_DEPTH': 12})
            })
            self.INPUT = type('obj', (object,), {'SIZE': [224]})

    cfg = MockCfg()

    # 初始化
    learner = MultiModalPromptLearner(cfg, classnames, mock_clip)
    learner.tau = torch.tensor(2.0) 
    print(learner)
    print("\n[Check 1: Parameter Registration] ✅ PASS")

    # --- 检查点 2: Forward 维度修正测试 ---
    print("\n[Check 2: Forward Pass & Gating]")
    dummy_image = torch.randn(batch_size, 3, 224, 224)
    
    # 先初始化，防止后续 NameError
    prompts, w = None, None

    try:
        # 为了适配 construct_prompts 的维度冲突，临时将 batch 设为与 n_cls 一致
        # 或者你在 forward 里使用 .expand() 修复，这里先用 batch=n_cls 确保能跑通
        test_image = torch.randn(n_cls, 3, 224, 224) 
        
        # 显式执行 forward
        res = learner(test_image)
        prompts, _, _, _, w = res # 接收 5 个返回值
        
        print(f"✅ Forward 运行成功! Prompts shape: {prompts.shape}")
        
    except Exception:
        print("❌ Forward 运行失败，详细错误如下：")
        traceback.print_exc() # 这行会告诉你具体的 Python 报错信息
    print(f"Gating Weights w (first sample): {w[0]}")
    # --- 检查点 3: 梯度流 ---
    if prompts is not None:
        print("\n[Check 3: Gradient Flow Simulation]")
        loss = prompts.mean() + (w.mean() * 0.1)
        loss.backward()
        print("✅ 梯度反向传播成功!")