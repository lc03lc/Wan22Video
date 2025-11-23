# train_cond_lora.py (支持加载第一种LoRA作为冻结适配器 + 使用 first_frames 作为额外控制)
import os
import copy
import warnings
import argparse
import torch
import torch.nn as nn
import pytorch_lightning as L
import numpy as np
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.utilities import rank_zero_only

from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler
from diffusers.utils import export_to_video
from transformers import AutoTokenizer, UMT5EncoderModel

from models.wan2.transformer_wan import WanTransformer3DModel
from models.wan2.custom_pipeline import CustomWanPipeline as WanPipeline
from tools.util import CustomProgressBar, CustomModelCheckpoint, masks_like
from tools.my_schedule import FlowMatchScheduler
from datasets.custom_dataset import CustomDataset  # 需能返回: pixel_values/pixel_values2/first_frames/prompts

# ★ 新增：用于挂载第一种 LoRA（文本/Transformer）
from peft import LoraConfig, get_peft_model


@rank_zero_only
def silence_warnings():
    warnings.filterwarnings("ignore", category=UserWarning)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class LoRAConv3d(nn.Module):
    """
    LoRA-style 适配器：y = x + (alpha / r) * B(A(x))
    A: Conv3d(in->r, k=1), B: Conv3d(r->in, k=1), B 初始化为 0，A 用 kaiming_uniform
    仅作用在条件 latent（encoder_contion_states）上
    """
    def __init__(self, in_channels: int, r: int = 64, alpha: int = 64):
        super().__init__()
        self.r = r
        self.alpha = alpha
        self.scale = alpha / float(r)
        self.A = nn.Conv3d(in_channels, r, kernel_size=1, bias=False)
        self.B = nn.Conv3d(r, in_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=np.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return x + self.scale * self.B(self.A(x))


def _safe_load_state(path):
    """兼容 lightning ckpt：可能一层/两层 state_dict 包裹"""
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    return state


def _infer_r_from_lora_state(lora_state: dict, fallback: int = 64):
    """从任意 lora_A.weight 形状推断 r；否则返回 fallback"""
    for k, v in lora_state.items():
        if isinstance(v, torch.Tensor) and ("lora_A.weight" in k or k.endswith("lora_A")):
            if v.ndim >= 2:
                return int(v.shape[0])
    return fallback


class CondOnlyLoRASystem(L.LightningModule):
    """
    第二种 LoRA：
    - 训练：仅训练条件路径上的 LoRA 适配器（cond_adapter）
    - 同时挂载第一种 LoRA（文本编码器 + 3D Transformer + 可选 patch_embedding_extra），并冻结
    - 新增：first_frames 作为额外控制条件（训练/验证/预测均生效）
    """
    def __init__(self, opt):
        super().__init__()
        self.save_hyperparameters(opt)
        self.is_configured = False

    # ------- 基础构建 -------
    def configure_model(self):
        if self.is_configured:
            return
        self.is_configured = True

        model_id = self.hparams.model_id

        # tokenizer / text encoder（冻结）
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self.text_encoder = UMT5EncoderModel.from_pretrained(
            model_id, subfolder="text_encoder", torch_dtype=torch.float32
        )
        self.text_encoder.requires_grad_(False)

        # VAE（冻结）
        self.vae = AutoencoderKLWan.from_pretrained(
            model_id, subfolder="vae", torch_dtype=torch.float32
        )
        self.vae.requires_grad_(False)

        # 调度器（训练：FlowMatching；采样：UniPC）
        self.train_scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler.set_timesteps(1000, training=True)
        ttt = FlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")
        self.sample_scheduler = UniPCMultistepScheduler.from_config(ttt.config, flow_shift=5)

        # 3D Transformer（冻结）
        self.transformer = WanTransformer3DModel.from_pretrained(
            model_id, subfolder="transformer", torch_dtype=torch.float32
        )
        self.transformer.requires_grad_(False)
        if self.hparams.training.get("gradient_checkpointing", False):
            self.transformer.gradient_checkpointing = True
            self.transformer.enable_gradient_checkpointing()

        # 保证存在 patch_embedding_extra（保持冻结）
        if not hasattr(self.transformer, "patch_embedding_extra"):
            self.transformer.patch_embedding_extra = copy.deepcopy(self.transformer.patch_embedding)
            self.transformer.patch_embedding_extra.requires_grad_(False)
        else:
            self.transformer.patch_embedding_extra.requires_grad_(False)

        # 条件注意力处理器，确保 encoder_contion_states / encoder_first_states 生效
        from models.wan2.attn_process import ConditionAttnProcessor2_0
        for blk in self.transformer.blocks:
            blk.attn1.set_processor(ConditionAttnProcessor2_0())

        # 注册 VAE 统计量（标准化）
        self.register_buffer(
            'latents_mean',
            torch.tensor(self.vae.config.latents_mean).float().view(1, self.vae.config.z_dim, 1, 1, 1)
        )
        self.register_buffer(
            'latents_std',
            torch.tensor(self.vae.config.latents_std).float().view(1, self.vae.config.z_dim, 1, 1, 1)
        )

        # 仅训练：条件路径上的 LoRA 适配器
        z_dim = self.vae.config.z_dim
        r = int(self.hparams.lora.get("r", 64))
        alpha = int(self.hparams.lora.get("alpha", 64))
        self.cond_adapter = LoRAConv3d(in_channels=z_dim, r=r, alpha=alpha)

        # ★ 尝试挂载第一种 LoRA（若提供了 p1_model）
        self._maybe_mount_p1_lora()

    # ------- 挂载第一种LoRA（文本 + Transformer + patch_embedding_extra） -------
    def _maybe_mount_p1_lora(self):
        p1_path = self.hparams.get("p1_model", None)
        if not p1_path:
            rank_zero_only(lambda: print("[INFO] 未提供 p1_model，不挂载第一种LoRA。"))()
            return
        if not os.path.isfile(p1_path):
            rank_zero_only(lambda: print(f"[WARN] p1_model 文件不存在：{p1_path}，跳过挂载。"))()
            return

        state = _safe_load_state(p1_path)

        # 可能存放在 "text_encoder_lora" / "transformer_lora" / "patch_embedding_extra"
        text_lora_state = state.get("text_encoder_lora", {})
        transf_lora_state = state.get("transformer_lora", {})
        extra_state = state.get("patch_embedding_extra", {})

        # ---- 文本编码器 LoRA：构建与第一种一致的结构后再 load ----
        if len(text_lora_state) > 0:
            r_text = int(self.hparams.get("p1_r_text", _infer_r_from_lora_state(text_lora_state, fallback=96)))
            alpha_text = int(self.hparams.get("p1_alpha_text", r_text))
            text_lora_cfg = LoraConfig(
                r=r_text,
                lora_alpha=alpha_text,
                init_lora_weights=True,
                target_modules=["q", "k", "v", "o"]
            )
            self.text_encoder = get_peft_model(self.text_encoder, text_lora_cfg)
            self.text_encoder.requires_grad_(False)
            missing, unexpected = self.text_encoder.load_state_dict(text_lora_state, strict=False)
            rank_zero_only(lambda: print(
                f"[P1-Text] Loaded LoRA (r={r_text}, alpha={alpha_text}). "
                f"missing={len(missing)}, unexpected={len(unexpected)}"
            ))()
        else:
            rank_zero_only(lambda: print("[P1-Text] 未在 p1_model 中找到 text_encoder_lora，跳过。"))()

        # ---- Transformer LoRA：先 add_adapter 再 load ----
        if len(transf_lora_state) > 0:
            r_transf = int(self.hparams.get("p1_r_transf", _infer_r_from_lora_state(transf_lora_state, fallback=96)))
            alpha_transf = int(self.hparams.get("p1_alpha_transf", r_transf))
            transf_lora_cfg = LoraConfig(
                r=r_transf,
                lora_alpha=alpha_transf,
                init_lora_weights=True,
                target_modules=["to_k", "to_q", "to_v", "to_out.0"],
            )
            self.transformer.add_adapter(transf_lora_cfg)
            self.transformer.requires_grad_(False)
            missing, unexpected = self.transformer.load_state_dict(transf_lora_state, strict=False)
            rank_zero_only(lambda: print(
                f"[P1-Transformer] Loaded LoRA (r={r_transf}, alpha={alpha_transf}). "
                f"missing={len(missing)}, unexpected={len(unexpected)}"
            ))()
        else:
            rank_zero_only(lambda: print("[P1-Transformer] 未在 p1_model 中找到 transformer_lora，跳过。"))()

        # ---- 可选：patch_embedding_extra 权重（保持冻结） ----
        if len(extra_state) > 0:
            self.transformer.load_state_dict(extra_state, strict=False)
            self.transformer.patch_embedding_extra.requires_grad_(False)
            rank_zero_only(lambda: print("[P1-Extra] 已加载 patch_embedding_extra。"))()
        else:
            rank_zero_only(lambda: print("[P1-Extra] 未在 p1_model 中找到 patch_embedding_extra，跳过。"))()

    # ------- Prompt 编码（文本冻结，可 no_grad） -------
    def encode_prompt(self, prompt_list):
        max_sequence_length = 512
        tok = self.tokenizer(
            prompt_list,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids, mask = tok.input_ids.to(self.device), tok.attention_mask.to(self.device)
        with torch.no_grad():
            text_embeds = self.text_encoder(ids, mask).last_hidden_state  # [B, 512, H]
        # 将 padding 段置零（与原工程一致）
        seq_lens = mask.gt(0).sum(dim=1).long()
        text_embeds = [u[:v] for u, v in zip(text_embeds, seq_lens)]
        text_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]) for u in text_embeds], dim=0
        )
        return text_embeds  # [B, 512, H]

    # ------- Data 解包 -------
    def process_data(self, batch):
        """
        条件视频： video_root     -> pixel_values
        监督目标： video_root2    -> pixel_values2
        首帧条件： first_root     -> first_frames (单帧)
        """
        cond_video = batch["pixel_values"]     # [B, C, F, H, W]
        target_video = batch["pixel_values2"]  # [B, C, F, H, W]
        # 扩成 [B, C, 1, H, W]
        first_frames = batch["first_frames"].unsqueeze(2)  # [B, C, 1, H, W]
        prompts = batch.get("prompts", [""] * cond_video.size(0))

        # 可选 Text Dropout
        if getattr(self.hparams, "use_drop_text", False):
            p = float(getattr(self.hparams, "drop_prob", 0.1))
            prompts = [pr if np.random.rand() > p else "" for pr in prompts]

        return cond_video, target_video, first_frames, prompts

    # ------- 前向/损失（Flow-Matching + 首帧控制） -------
    def forward(self, cond_latent, first_latent, target_latent, prompt_embeds):
        """
        cond_latent:   [B, C, F, H, W] 条件视频 latent（已标准化）
        first_latent:  [B, C, 1, H, W] 首帧 latent（已标准化）
        target_latent: [B, C, F, H, W] 目标视频 latent（已标准化）
        """
        B = target_latent.size(0)
        device = target_latent.device

        # 只对目标 latent 加噪，网络预测其流匹配目标
        noise = torch.randn_like(target_latent)
        timestep_id = torch.randint(0, self.train_scheduler.num_train_timesteps, (B,), device=device)
        timestep = self.train_scheduler.timesteps[timestep_id].to(device=device, dtype=target_latent.dtype)
        latent_noisy = self.train_scheduler.add_noise(target_latent, noise, timestep)
        v_target = self.train_scheduler.training_target(target_latent, noise, timestep)

        # 条件 latent 上的 LoRA 适配（唯一可训练模块）
        cond_latent = self.cond_adapter(cond_latent)

        # timestep 编码：主序列 + 条件序列 + 首帧序列
        _, mask2 = masks_like(noise, zero=False)  # mask2[0]: [B, 1, F, H, W] (下采样网格)
        # target tokens：按 (F, H/2, W/2) 展平后乘以 t
        kkk = (timestep.view(B, 1, 1, 1) * mask2[0][:, 0, :, ::2, ::2]).flatten(1)  # [B, F*H/2*W/2]
        zeros_cond = torch.zeros_like(kkk)  # cond tokens 的时间编码设为 0
        zeros_first = torch.zeros_like(mask2[0][:, 0, 0, ::2, ::2].flatten(1))  # 仅空间（无F）的 first tokens
        t_embed = torch.cat([kkk, zeros_cond, zeros_first], dim=-1)

        # 通过 ConditionAttnProcessor2_0 在 attn1 中注入 cond/first
        attention_kwargs = {
            'encoder_contion_states': cond_latent,     # 名称与原工程保持一致（'contion'）
            'encoder_first_states': first_latent,
        }

        v_pred = self.transformer(
            hidden_states=latent_noisy,
            encoder_hidden_states=prompt_embeds,
            timestep=t_embed,
            return_dict=False,
            attention_kwargs=attention_kwargs,
        )[0]

        loss = torch.nn.functional.mse_loss(v_pred.float(), v_target.float(), reduction='none')
        weight = self.train_scheduler.training_weight(timestep).to(loss.device)
        loss = (loss * weight[:, None, None, None, None]).mean()
        return loss

    # ------- Lightning Hooks -------
    def training_step(self, batch, batch_idx):
        self.configure_model()
        cond_video, target_video, first_frames, prompts = self.process_data(batch)

        with torch.no_grad():
            # VAE 编码 + 标准化
            cond_latent = self.vae.encode(cond_video).latent_dist.sample()
            cond_latent = (cond_latent - self.latents_mean) / self.latents_std

            target_latent = self.vae.encode(target_video).latent_dist.sample()
            target_latent = (target_latent - self.latents_mean) / self.latents_std

            first_latent = self.vae.encode(first_frames).latent_dist.sample()
            first_latent = (first_latent - self.latents_mean) / self.latents_std

        prompt_embeds = self.encode_prompt(prompts)
        loss = self.forward(cond_latent, first_latent, target_latent, prompt_embeds)

        self.log("train/loss", loss, prog_bar=True, on_step=True,
                 logger=True, sync_dist=True if self.trainer.world_size > 1 else False)
        self.log("lr", self.trainer.optimizers[0].param_groups[0]["lr"], prog_bar=True,
                 on_step=True, logger=True, sync_dist=True if self.trainer.world_size > 1 else False)
        return loss

    def on_validation_epoch_start(self):
        self.pipeline = WanPipeline(
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            transformer=self.transformer,
            scheduler=self.sample_scheduler,
        ).to(self.device)
        self.val_path = os.path.join(self.hparams.output_root, self.hparams.experiment_name, 'val_samples_cond')
        os.makedirs(self.val_path, exist_ok=True)

    def validation_step(self, batch, batch_idx):
        cond_video, target_video, first_frames, prompts = self.process_data(batch)

        # GT（仅用于可视化）
        video_gt = target_video.squeeze(0).permute(1, 0, 2, 3)       # [F, C, H, W]
        video_gt = ((video_gt + 1) * 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()

        with torch.no_grad():
            cond_latent = self.vae.encode(cond_video).latent_dist.sample()
            cond_latent = (cond_latent - self.latents_mean) / self.latents_std

            first_latent = self.vae.encode(first_frames).latent_dist.sample()
            first_latent = (first_latent - self.latents_mean) / self.latents_std

        # 仅在验证/预测阶段也对 cond_latent 应用训练中的适配器，保证一致性
        cond_latent = self.cond_adapter(cond_latent)

        attention_kwargs = {
            'encoder_contion_states': cond_latent,
            'encoder_first_states': first_latent,
        }

        # 采样（文本 + 条件 + 首帧）
        out = self.pipeline(
            prompt=prompts,
            height=self.hparams.dataset.height,
            width=self.hparams.dataset.width,
            num_frames=self.hparams.dataset.sample_n_frames,
            guidance_scale=5.0,
            attention_kwargs=attention_kwargs,
        )
        video_generate = out.frames[0]  # [F, H, W, C] in [0,1]

        # 对齐帧数（截到最短）
        min_f = min(video_generate.shape[0], video_gt.shape[0])
        video_generate = video_generate[:min_f]
        video_gt = video_gt[:min_f]

        concatenated = np.concatenate([video_generate, video_gt], axis=1)
        val_video_path = os.path.join(self.val_path, f"val_{self.global_step}step-batch_{batch_idx}-rank{self.trainer.global_rank}.mp4")
        export_to_video(concatenated, output_video_path=val_video_path, fps=self.hparams.dataset.fps)

    def on_predict_epoch_start(self):
        self.pred_pipeline = WanPipeline(
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            transformer=self.transformer,
            scheduler=self.sample_scheduler,
        ).to(self.device)
        self.pred_path = os.path.join(self.hparams.output_root, self.hparams.experiment_name, 'pred_samples_cond')
        os.makedirs(self.pred_path, exist_ok=True)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        cond_video, _, first_frames, prompts = self.process_data(batch)
        with torch.no_grad():
            cond_latent = self.vae.encode(cond_video).latent_dist.sample()
            cond_latent = (cond_latent - self.latents_mean) / self.latents_std

            first_latent = self.vae.encode(first_frames).latent_dist.sample()
            first_latent = (first_latent - self.latents_mean) / self.latents_std

        cond_latent = self.cond_adapter(cond_latent)

        attention_kwargs = {
            'encoder_contion_states': cond_latent,
            'encoder_first_states': first_latent,
        }
        out = self.pred_pipeline(
            prompt=prompts,
            height=self.hparams.dataset.height,
            width=self.hparams.dataset.width,
            num_frames=self.hparams.dataset.sample_n_frames,
            guidance_scale=5.0,
            attention_kwargs=attention_kwargs,
        )
        video_generate = out.frames[0]
        pred_video_path = os.path.join(self.pred_path, f"batch_{batch_idx}-rank{self.trainer.global_rank}.mp4")
        export_to_video(video_generate, output_video_path=pred_video_path, fps=self.hparams.dataset.fps)

    # ------- 优化器 / 调度器（仅训练 cond_adapter） -------
    def configure_optimizers(self):
        self.configure_model()
        params = [p for p in self.cond_adapter.parameters() if p.requires_grad]
        lr = self.hparams.training.learning_rate * \
             (self.hparams.training.accumulate_grad_batches * self.hparams.num_gpus * self.hparams.num_nodes) ** 0.5
        optimizer = torch.optim.AdamW(
            [{"params": params, "lr": lr}],
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=self.hparams.training.weight_decay,
        )

        def lr_fn(step, warmup_steps):
            return 1 if warmup_steps <= 0 else min(step / warmup_steps, 1)

        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: lr_fn(step, warmup_steps=self.hparams.training.warmup_steps)
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": lr_scheduler, "interval": "step"}}

    # ------- 只存 LoRA（条件适配器） -------
    def on_save_checkpoint(self, checkpoint):
        checkpoint.pop('hparams_name', None)
        checkpoint.pop('hparams_type', None)
        state = {"cond_lora": self.cond_adapter.state_dict()}
        checkpoint['state_dict'] = state

    def load_state_dict(self, state_dict, strict: bool = True):
        if "cond_lora" in state_dict:
            self.cond_adapter.load_state_dict(state_dict["cond_lora"], strict=False)


# ------------------- main -------------------
def main(opt):
    L.seed_everything(opt.seed)

    # 数据集：需要同时提供 video_root（条件）与 video_root2（GT），并由数据集返回 first_frames、prompts
    train_dataset = CustomDataset(
        video_root=opt.dataset.video_root,         # 条件视频
        video_root2=opt.dataset.video_root2,       # 监督目标
        first_root=opt.dataset.first_root,         # 首帧根目录
        height=opt.dataset.height,
        width=opt.dataset.width,
        sample_n_frames=opt.dataset.sample_n_frames,
        is_one2three=True,                         # 语义上 1->3（有条件视频+首帧控制）
        training_len=opt.num_nodes * opt.num_gpus * opt.training.accumulate_grad_batches * opt.training.max_steps * opt.training.batch_size
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=opt.training.batch_size,
        num_workers=opt.dataset.num_workers,
        drop_last=opt.dataset.drop_last,
        pin_memory=opt.dataset.pin_memory,
        shuffle=opt.dataset.shuffle,
    )

    val_dataset = CustomDataset(
        video_root=opt.dataset.video_root,
        video_root2=opt.dataset.video_root2,
        first_root=opt.dataset.first_root,
        height=opt.dataset.height,
        width=opt.dataset.width,
        is_one2three=True,
        sample_n_frames=opt.dataset.sample_n_frames,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1,
        num_workers=opt.dataset.num_workers,
        drop_last=False, pin_memory=opt.dataset.pin_memory, shuffle=False
    )

    system = CondOnlyLoRASystem(opt)

    logger = None
    if opt.get("use_wandb", False):
        logger = WandbLogger(
            project=opt.experiment_project,
            name=opt.experiment_name,
            save_dir=os.path.join(opt.output_root, opt.experiment_name),
            log_model=False, offline=False
        )

    trainer = L.Trainer(
        logger=logger,
        max_steps=opt.training.max_steps,
        precision=opt.training.precision,
        num_sanity_val_steps=0,
        limit_val_batches=0,  # 如需验证，可改为 >0
        val_check_interval=opt.training.save_val_interval_steps * opt.training.accumulate_grad_batches,
        accumulate_grad_batches=opt.training.accumulate_grad_batches,
        gradient_clip_val=opt.training.gradient_clip_val,
        gradient_clip_algorithm='value',
        log_every_n_steps=1,
        accelerator=opt.training.accelerator,
        strategy=opt.training.strategy,
        benchmark=opt.training.benchmark,
        callbacks=[
            CustomProgressBar(),
            CustomModelCheckpoint(
                dirpath=os.path.join(opt.output_root, opt.experiment_name, 'checkpoints_cond'),
                filename="{step}",
                every_n_train_steps=opt.training.save_val_interval_steps,
                save_top_k=-1,
                save_weights_only=False,
                verbose=False,
            )
        ],
        num_nodes=opt.num_nodes,
    )

    trainer.fit(system, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=opt.ckpt_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.yaml", help="path to the yaml config file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt_path", type=str, default=None)
    args, extras = parser.parse_known_args()
    args = vars(args)

    opt = OmegaConf.merge(
        OmegaConf.load(args['config']),
        OmegaConf.from_cli(extras),
        OmegaConf.create(args),
        OmegaConf.create({"num_nodes": int(os.environ.get("NUM_NODES", 1))}),
        OmegaConf.create({"num_gpus": int(torch.cuda.device_count())}),
        # LoRA 超参（只影响 cond_adapter）
        OmegaConf.create({
            # "use_wandb": False, # 也可在yaml里开关
            # "lora": {"r": 64, "alpha": 64},
            # ★ 第一种LoRA的ckpt路径 / 超参覆盖（可在yaml配置）
            # "p1_model": None,
            # "p1_r_text": 96, "p1_alpha_text": 96,
            # "p1_r_transf": 96, "p1_alpha_transf": 96,
        }),
    )
    opt.ckpt_path = None if args['ckpt_path'] in ("", "null", "None") else args['ckpt_path']

    main(opt)
