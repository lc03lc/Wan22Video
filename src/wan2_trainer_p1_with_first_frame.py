import os
import copy
import warnings
import argparse
import torch
import torch.nn as nn
import pytorch_lightning as L
import numpy as np
import torchvision

from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.utilities import rank_zero_only

from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler
from diffusers.utils import export_to_video
from transformers import AutoTokenizer, UMT5EncoderModel

from models.wan2.transformer_wan import WanTransformer3DModel
from models.wan2.custom_pipeline import CustomWanPipeline as WanPipeline
from models.wan2.attn_process import ConditionAttnProcessor2_0

from tools.util import CustomProgressBar, CustomModelCheckpoint, masks_like
from tools.my_schedule import FlowMatchScheduler
from datasets.custom_dataset import CustomDataset  # 需返回 pixel_values2 / first_frames / prompts

from peft import LoraConfig, get_peft_model


@rank_zero_only
def silence_warnings():
    warnings.filterwarnings("ignore", category=UserWarning)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class TextOnlyLoRASystem(L.LightningModule):
    """
    第一种 LoRA（P1）：
    - 训练 LoRA: 文本编码器(UMT5) + 3D Transformer (+ 可训练的 patch_embedding 小块)
    - 条件：文本 + first_frame（单帧）作为额外控制；目标：video_root2(GT)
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

        # tokenizer / text encoder
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self.text_encoder = UMT5EncoderModel.from_pretrained(
            model_id, subfolder="text_encoder", torch_dtype=torch.float32
        )

        # VAE（编码/解码冻结）
        self.vae = AutoencoderKLWan.from_pretrained(
            model_id, subfolder="vae", torch_dtype=torch.float32
        )
        self.vae.requires_grad_(False)

        # 调度器（训练：FlowMatching；采样：UniPC on FlowMatchEuler config）
        self.train_scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler.set_timesteps(1000, training=True)
        ttt = FlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")
        self.sample_scheduler = UniPCMultistepScheduler.from_config(ttt.config, flow_shift=5)

        # 3D Transformer 主干
        self.transformer = WanTransformer3DModel.from_pretrained(
            model_id, subfolder="transformer", torch_dtype=torch.float32
        )

        # 条件注意力处理器：启用 first_frame 控制
        for blk in self.transformer.blocks:
            blk.attn1.set_processor(ConditionAttnProcessor2_0())

        # 冻结主干基本参数；只训练 LoRA + patch_embedding
        self.text_encoder.requires_grad_(False)
        self.transformer.requires_grad_(False)

        # 可选：梯度检查点
        if self.hparams.training.get("gradient_checkpointing", False):
            self.transformer.gradient_checkpointing = True
            self.transformer.enable_gradient_checkpointing()

        # 注册 VAE 统计量（标准化）
        self.register_buffer(
            'latents_mean',
            torch.tensor(self.vae.config.latents_mean).float().view(1, self.vae.config.z_dim, 1, 1, 1)
        )
        self.register_buffer(
            'latents_std',
            torch.tensor(self.vae.config.latents_std).float().view(1, self.vae.config.z_dim, 1, 1, 1)
        )

        self.vae_config = self.vae.config
        self.model_config = self.transformer.module.config if hasattr(self.transformer, "module") else self.transformer.config

        # ====== LoRA 注入（训练的只有 LoRA 和 patch_embedding） ======
        if self.hparams.use_lora:
            # 1) 文本编码器 LoRA：T5 结构 target_modules：q,k,v,o
            text_lora_cfg = LoraConfig(
                r=self.hparams.lora.r,
                lora_alpha=self.hparams.lora.alpha,
                init_lora_weights=True,
                target_modules=["q", "k", "v", "o"],
            )
            self.text_encoder = get_peft_model(self.text_encoder, text_lora_cfg)
            # 让 LoRA 权重可训练
            for p in self.text_encoder.parameters():
                if p.requires_grad:
                    p.requires_grad_(True)

            # 2) 3D Transformer LoRA：沿用你原来的目标模块
            transf_lora_cfg = LoraConfig(
                r=self.hparams.lora.r,
                lora_alpha=self.hparams.lora.alpha,
                init_lora_weights=True,
                target_modules=["to_k", "to_q", "to_v", "to_out.0"],
            )
            self.transformer.add_adapter(transf_lora_cfg)
            # 确保 LoRA 权重可训练
            for n, p in self.transformer.named_parameters():
                if "lora" in n:
                    p.requires_grad_(True)

        # ✅ 方案A：真正替换 patch embedding，使其参与前向
        # 创建一个可训练的副本并替换掉原件，这样前向图就会使用它
        new_patch = copy.deepcopy(self.transformer.patch_embedding)
        new_patch.requires_grad_(True)
        self.transformer.patch_embedding = new_patch

    # ------- Prompt 编码（注意：P1需要训练 text-LoRA，因此不加 no_grad） -------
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
        text_embeds = self.text_encoder(ids, mask).last_hidden_state  # [B, 512, H]
        # 将 padding 段置零（与工程一致）
        seq_lens = mask.gt(0).sum(dim=1).long()
        text_embeds = [u[:v] for u, v in zip(text_embeds, seq_lens)]
        text_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]) for u in text_embeds], dim=0
        )
        return text_embeds  # [B, 512, H]

    # ------- Data 解包 -------
    def process_data(self, batch):
        # 监督目标（GT）
        model_target = batch["pixel_values2"]        # [B, C, F, H, W], 范围[-1,1]
        # 首帧（控制）（转为 [B,C,1,H,W]）
        first_frames = batch["first_frames"].unsqueeze(2)  # [B, C, 1, H, W]
        # 文本
        prompts = batch["prompts"]
        # 可选文本丢弃
        if self.hparams.get("use_drop_text", False):
            p = float(self.hparams.get("drop_prob", 0.1))
            prompts = [t if torch.rand(1).item() > p else "" for t in prompts]
        return model_target, first_frames, prompts

    # ------- 前向/损失（Flow-Matching + 首帧控制） -------
    def forward(self, target_latent, first_latent, prompt_embeds):
        """
        target_latent: [B, C, F, H, W]  GT 视频 latent（已标准化）
        first_latent:  [B, C, 1, H, W]  首帧 latent（已标准化）
        """
        B = target_latent.size(0)
        device = target_latent.device

        noise = torch.randn_like(target_latent)
        timestep_id = torch.randint(0, self.train_scheduler.num_train_timesteps, (B,), device=device)
        timestep = self.train_scheduler.timesteps[timestep_id].to(device=device, dtype=target_latent.dtype)

        latent_noisy = self.train_scheduler.add_noise(target_latent, noise, timestep)
        v_target = self.train_scheduler.training_target(target_latent, noise, timestep)

        # 仅对齐“主视频 tokens”的时间嵌入长度
        _, mask2 = masks_like(noise, zero=False)  # mask2[0]: [B, 1, F, H, W]
        kkk = (timestep.view(B, 1, 1, 1) * mask2[0][:, 0, :, ::2, ::2]).flatten(1)  # [B, F*H/2*W/2]
        t_embed = kkk  # ✅ 首帧不并入序列，走 cross-attn

        attention_kwargs = {
            'encoder_first_states': first_latent,   # 首帧作为 cross-attn 条件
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
        model_target, first_frames, prompts = self.process_data(batch)

        # VAE 编码 + 标准化（GT 与 首帧）
        with torch.no_grad():
            target_latent = self.vae.encode(model_target).latent_dist.sample()
            target_latent = (target_latent - self.latents_mean) / self.latents_std
            first_latent = self.vae.encode(first_frames).latent_dist.sample()
            first_latent = (first_latent - self.latents_mean) / self.latents_std

        prompt_embeds = self.encode_prompt(prompts)
        loss = self.forward(target_latent, first_latent, prompt_embeds)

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
        self.val_path = os.path.join(self.hparams.output_root, self.hparams.experiment_name, 'val_samples')
        os.makedirs(self.val_path, exist_ok=True)

    def validation_step(self, batch, batch_idx):
        # 取 GT 和 首帧 + 文本
        model_target, first_frames, prompts = self.process_data(batch)

        # 可视化 GT
        video_gt = model_target.squeeze(0).permute(1, 0, 2, 3)       # [F, C, H, W]
        video_gt = ((video_gt + 1) * 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()

        with torch.no_grad():
            first_latent = self.vae.encode(first_frames).latent_dist.sample()
            first_latent = (first_latent - self.latents_mean) / self.latents_std

        attention_kwargs = {
            'encoder_first_states': first_latent,
        }

        # 文本 + 首帧 控制采样
        out = self.pipeline(
            prompt=prompts,
            height=self.hparams.dataset.height,
            width=self.hparams.dataset.width,
            num_frames=self.hparams.dataset.sample_n_frames,
            guidance_scale=5.0,
            attention_kwargs=attention_kwargs,
        )
        video_generate = out.frames[0]  # [F, H, W, C] in [0,1]

        # 帧数对齐（截到最短）
        min_f = min(video_generate.shape[0], video_gt.shape[0])
        video_generate = video_generate[:min_f]
        video_gt = video_gt[:min_f]

        concatenated = np.concatenate([video_generate, video_gt], axis=1)
        val_video_path = os.path.join(self.val_path, f"val_{self.global_step}step-batch_{batch_idx}-rank{self.trainer.global_rank}.mp4")
        export_to_video(concatenated, output_video_path=val_video_path, fps=self.hparams.dataset.fps)

        # 额外：保存首帧图（可选）
        ori_first = ((first_frames.squeeze(0).squeeze(1) + 1) * 0.5).clamp(0, 1)
        first_img = torchvision.transforms.functional.to_pil_image(ori_first)
        first_img.save(os.path.join(self.val_path, f"first_{self.global_step}step-batch_{batch_idx}-rank{self.trainer.global_rank}.png"))

    def on_predict_epoch_start(self):
        self.pred_pipeline = WanPipeline(
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            transformer=self.transformer,
            scheduler=self.sample_scheduler,
        ).to(self.device)
        self.pred_path = os.path.join(self.hparams.output_root, self.hparams.experiment_name, 'pred_samples')
        os.makedirs(self.pred_path, exist_ok=True)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        _, first_frames, prompts = self.process_data(batch)
        with torch.no_grad():
            first_latent = self.vae.encode(first_frames).latent_dist.sample()
            first_latent = (first_latent - self.latents_mean) / self.latents_std

        attention_kwargs = {'encoder_first_states': first_latent}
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

    # ------- 优化器 / 调度器 -------
    def configure_optimizers(self):
        self.configure_model()
        params_and_lrs = []

        # 收集 LoRA + patch_embedding 可训练参数
        # text_encoder（peft 包装后仅 LoRA 为 requires_grad=True）
        text_params = [p for p in self.text_encoder.parameters() if p.requires_grad]
        if len(text_params) > 0:
            lr = self.hparams.training.learning_rate * \
                 (self.hparams.training.accumulate_grad_batches * self.hparams.num_gpus * self.hparams.num_nodes) ** 0.5
            params_and_lrs.append({"params": text_params, "lr": lr})

        transf_params = [p for n, p in self.transformer.named_parameters() if p.requires_grad]
        if len(transf_params) > 0:
            lr = self.hparams.training.learning_rate * \
                 (self.hparams.training.accumulate_grad_batches * self.hparams.num_gpus * self.hparams.num_nodes) ** 0.5
            params_and_lrs.append({"params": transf_params, "lr": lr})

        optimizer = torch.optim.AdamW(
            params_and_lrs,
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

    # ------- 只存 LoRA/patch_embedding -------
    def on_save_checkpoint(self, checkpoint):
        checkpoint.pop('hparams_name', None)
        checkpoint.pop('hparams_type', None)

        state = {}

        # transformer LoRA
        transf_dict = {}
        for k, v in self.transformer.state_dict().items():
            if "lora" in k:
                transf_dict[k] = v.cpu()
        state["transformer_lora"] = transf_dict

        # text encoder LoRA
        text_dict = {}
        for k, v in self.text_encoder.state_dict().items():
            if "lora_" in k or "lora_A" in k or "lora_B" in k:
                text_dict[k] = v.cpu()
        state["text_encoder_lora"] = text_dict

        # ✅ 存储正在使用的 patch_embedding（已替换的那份）
        pe_dict = {}
        for k, v in self.transformer.state_dict().items():
            if "patch_embedding" in k:
                pe_dict[k] = v.cpu()
        state["patch_embedding"] = pe_dict

        checkpoint['state_dict'] = state

    def load_state_dict(self, state_dict, strict: bool = True):
        if "transformer_lora" in state_dict:
            self.transformer.load_state_dict(state_dict["transformer_lora"], strict=False)
        if "text_encoder_lora" in state_dict:
            self.text_encoder.load_state_dict(state_dict["text_encoder_lora"], strict=False)

        # ✅ 优先新字段；否则兼容旧字段名
        if "patch_embedding" in state_dict:
            self.transformer.load_state_dict(state_dict["patch_embedding"], strict=False)
        elif "patch_embedding_extra" in state_dict:
            self.transformer.load_state_dict(state_dict["patch_embedding_extra"], strict=False)

    # 可选调试：首步打印未参与反传的可训练参数，便于定位剩余问题
    def on_after_backward(self):
        if self.global_step == 0:
            unused = [n for n, p in self.named_parameters() if p.requires_grad and p.grad is None]
            rank_zero_only(print)(f"[DEBUG] Unused trainable params (first step): {unused[:50]}")


# ------------------- main -------------------

def main(opt):
    L.seed_everything(opt.seed)

    # 数据集：需要 video_root2（GT）+ first_root（首帧）+ prompts
    train_dataset = CustomDataset(
        video_root=opt.dataset.get("video_root", ""),          # 可忽略
        video_root2=opt.dataset.video_root2,                   # 监督目标
        first_root=opt.dataset.first_root,                     # 首帧
        height=opt.dataset.height,
        width=opt.dataset.width,
        sample_n_frames=opt.dataset.sample_n_frames,
        is_one2three=True,  # 为确保 first_frames 始终可用，设为 True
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
        video_root=opt.dataset.get("video_root", ""),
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

    system = TextOnlyLoRASystem(opt)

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
        limit_val_batches=0,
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
                dirpath=os.path.join(opt.output_root, opt.experiment_name, 'checkpoints'),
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
        OmegaConf.create({
            "use_lora": True,
            "use_wandb": False,
            "lora": {"r": 64, "alpha": 64},
        }),
    )
    main(opt)
