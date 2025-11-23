# infer_cond_lora.py
# 推理脚本：加载基础模型 + 冻结的“第一种 LoRA”（可选） + 训练得到的 cond_adapter（第二种 LoRA），
# 支持 first_frame 作为额外控制条件，进行条件生成并保存 mp4（展示：条件视频 | 首帧 | 生成）。
import os
import copy
import argparse
import warnings
from typing import Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from transformers import AutoTokenizer, UMT5EncoderModel
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler
from diffusers.utils import export_to_video

# 你工程中的模块
from models.wan2.transformer_wan import WanTransformer3DModel
from models.wan2.custom_pipeline import CustomWanPipeline as WanPipeline
from models.wan2.attn_process import ConditionAttnProcessor2_0

# 第一种 LoRA（文本/Transformer）支持
from peft import LoraConfig, get_peft_model

# -------------------- 环境与杂项 --------------------
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def rank_zero_print(*args, **kwargs):
    print(*args, **kwargs)

def silence_warnings():
    warnings.filterwarnings("ignore", category=UserWarning)


# -------------------- 与训练一致的 LoRAConv3d --------------------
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


# -------------------- 权重加载辅助 --------------------
def _safe_load_state(path):
    """
    兼容 lightning ckpt：可能一层/两层 state_dict 包裹
    返回最里层字典
    """
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        inner = state["state_dict"]
        # 训练时 on_save_checkpoint: checkpoint['state_dict'] = {"cond_lora": ...}
        # 或 p1_model: {"text_encoder_lora":..., "transformer_lora":..., "patch_embedding_extra":...}
        return inner
    return state


def _infer_r_from_lora_state(lora_state: dict, fallback: int = 64):
    """从任意 lora_A.weight 形状推断 r；否则返回 fallback"""
    for k, v in lora_state.items():
        if isinstance(v, torch.Tensor) and ("lora_A.weight" in k or k.endswith("lora_A")):
            if v.ndim >= 2:
                return int(v.shape[0])
    return fallback


# -------------------- I/O 与预处理 --------------------
@torch.no_grad()
def load_video_as_tensor(
    path: str,
    num_frames: Optional[int],
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    """
    读取视频为 [1, C, F, H, W]，像素归一到 [-1, 1]
    优先 torchvision.io，其次 imageio
    """
    frames = None
    try:
        from torchvision.io import read_video
        from torchvision.transforms.functional import resize
        video, _, _ = read_video(path, pts_unit="sec")  # [T, H, W, C] uint8
        frames = video.float() / 255.0  # [0,1]
        if num_frames is not None and frames.shape[0] > num_frames:
            idx = torch.linspace(0, frames.shape[0] - 1, num_frames).round().long()
            frames = frames[idx]
        frames = frames.permute(0, 3, 1, 2)  # [T,C,H,W]
        frames = resize(frames, [height, width], antialias=True)  # [T,C,H,W]
        frames = frames.permute(1, 0, 2, 3).unsqueeze(0)  # [1,C,T,H,W]
    except Exception:
        import imageio
        raw = []
        vr = imageio.get_reader(path)
        for f in vr:
            raw.append(torch.from_numpy(np.asarray(f)))
        if len(raw) == 0:
            raise RuntimeError(f"无法从 {path} 读取到任何帧")
        video = torch.stack(raw, dim=0).float() / 255.0  # [T,H,W,C]
        if num_frames is not None and video.shape[0] > num_frames:
            idx = torch.linspace(0, video.shape[0] - 1, num_frames).round().long()
            video = video[idx]
        video = video.permute(0, 3, 1, 2)  # [T,C,H,W]
        video = F.interpolate(video, size=(height, width), mode="bilinear", align_corners=False)
        frames = video.permute(1, 0, 2, 3).unsqueeze(0)  # [1,C,T,H,W]

    frames = frames.to(device)
    frames = frames * 2.0 - 1.0  # [0,1] -> [-1,1]
    return frames


@torch.no_grad()
def load_first_as_tensor(
    path: str,
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    """
    读取首帧（图片或视频的第1帧）为 [1, C, 1, H, W]，像素归一到 [-1, 1]
    """
    tensor = None
    _, ext = os.path.splitext(path.lower())
    try_video = ext in [".mp4", ".mov", ".avi", ".mkv", ".webm"]

    if try_video:
        # 直接读成视频再取第一帧
        vid = load_video_as_tensor(path, num_frames=1, height=height, width=width, device=device)  # [1,C,1,H,W]
        return vid

    # 尝试按图片读取
    try:
        from PIL import Image
        from torchvision.transforms.functional import to_tensor, resize
        img = Image.open(path).convert("RGB")
        img_t = to_tensor(img)  # [C,H,W], [0,1]
        img_t = resize(img_t, [height, width], antialias=True)  # [C,H,W]
        img_t = img_t.unsqueeze(0).unsqueeze(2)  # [1,C,1,H,W]
        tensor = img_t.to(device)
    except Exception:
        # 回退 imageio
        import imageio
        img = imageio.imread(path)  # [H,W,C]
        if img.ndim == 2:  # 灰度
            img = np.repeat(img[..., None], 3, axis=-1)
        img = torch.from_numpy(img).float() / 255.0  # [H,W,C]
        img = img.permute(2, 0, 1).unsqueeze(0)  # [1,C,H,W]
        tensor = F.interpolate(img, size=(height, width), mode="bilinear", align_corners=False).unsqueeze(2)  # [1,C,1,H,W]

    tensor = tensor * 2.0 - 1.0  # [-1,1]
    return tensor


# -------------------- 文本编码（与训练一致） --------------------
@torch.no_grad()
def encode_prompt(tokenizer, text_encoder, prompts: List[str], device: torch.device):
    max_sequence_length = 512
    tok = tokenizer(
        prompts,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    ids, mask = tok.input_ids.to(device), tok.attention_mask.to(device)
    text_embeds = text_encoder(ids, mask).last_hidden_state  # [B, 512, H]
    # 将 padding 段置零（与训练一致）
    seq_lens = mask.gt(0).sum(dim=1).long()
    text_embeds = [u[:v] for u, v in zip(text_embeds, seq_lens)]
    text_embeds = torch.stack(
        [torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]) for u in text_embeds],
        dim=0,
    )
    return text_embeds  # [B, 512, H]


# -------------------- 第一种 LoRA（可选，冻结） --------------------
def maybe_mount_p1_lora(
    text_encoder,
    transformer,
    state_path: Optional[str],
    p1_r_text: Optional[int] = None,
    p1_alpha_text: Optional[int] = None,
    p1_r_transf: Optional[int] = None,
    p1_alpha_transf: Optional[int] = None,
):
    if not state_path:
        rank_zero_print("[INFO] 未提供 --p1_model，不挂载第一种LoRA。")
        return text_encoder, transformer

    if not os.path.isfile(state_path):
        rank_zero_print(f"[WARN] p1_model 文件不存在：{state_path}，跳过挂载。")
        return text_encoder, transformer

    state = _safe_load_state(state_path)

    text_lora_state = state.get("text_encoder_lora", {})
    transf_lora_state = state.get("transformer_lora", {})
    extra_state = state.get("patch_embedding_extra", {})

    # 文本编码器 LoRA（PEFT）
    if len(text_lora_state) > 0:
        r_text = int(p1_r_text or _infer_r_from_lora_state(text_lora_state, fallback=64))
        alpha_text = int(p1_alpha_text or r_text)
        text_lora_cfg = LoraConfig(
            r=r_text, lora_alpha=alpha_text, init_lora_weights=True,
            target_modules=["q", "k", "v", "o"]
        )
        text_encoder = get_peft_model(text_encoder, text_lora_cfg)
        text_encoder.requires_grad_(False)
        missing, unexpected = text_encoder.load_state_dict(text_lora_state, strict=False)
        rank_zero_print(f"[P1-Text] Loaded LoRA (r={r_text}, alpha={alpha_text}). "
                        f"missing={len(missing)}, unexpected={len(unexpected)}")
    else:
        rank_zero_print("[P1-Text] 未在 p1_model 中找到 text_encoder_lora，跳过。")

    # Transformer LoRA（diffusers 风格 add_adapter）
    if len(transf_lora_state) > 0:
        r_transf = int(p1_r_transf or _infer_r_from_lora_state(transf_lora_state, fallback=64))
        alpha_transf = int(p1_alpha_transf or r_transf)
        transf_lora_cfg = LoraConfig(
            r=r_transf, lora_alpha=alpha_transf, init_lora_weights=True,
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
        transformer.add_adapter(transf_lora_cfg)  # 默认适配器名 "default"
        transformer.requires_grad_(False)
        missing, unexpected = transformer.load_state_dict(transf_lora_state, strict=False)
        rank_zero_print(f"[P1-Transformer] Loaded LoRA (r={r_transf}, alpha={alpha_transf}). "
                        f"missing={len(missing)}, unexpected={len(unexpected)}")
    else:
        rank_zero_print("[P1-Transformer] 未在 p1_model 中找到 transformer_lora，跳过。")

    # 可选：patch_embedding_extra
    if len(extra_state) > 0:
        transformer.load_state_dict(extra_state, strict=False)
        if not hasattr(transformer, "patch_embedding_extra"):
            transformer.patch_embedding_extra = copy.deepcopy(transformer.patch_embedding)
        transformer.patch_embedding_extra.requires_grad_(False)
        rank_zero_print("[P1-Extra] 已加载 patch_embedding_extra。")
    else:
        rank_zero_print("[P1-Extra] 未在 p1_model 中找到 patch_embedding_extra，跳过。")

    return text_encoder, transformer


# -------------------- 主推理逻辑 --------------------
@torch.no_grad()
def run_infer(
    model_id: str,
    cond_video_path: str,
    first_frame_path: str,
    prompt: str,
    out_path: str,
    height: int,
    width: int,
    num_frames: int,
    fps: int,
    guidance_scale: float,
    cond_lora_ckpt: Optional[str] = None,
    p1_model: Optional[str] = None,
    p1_r_text: Optional[int] = None,
    p1_alpha_text: Optional[int] = None,
    p1_r_transf: Optional[int] = None,
    p1_alpha_transf: Optional[int] = None,
    device: str = "cuda",
    dtype: str = "float16",
    seed: Optional[int] = 42,
):
    silence_warnings()
    device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    torch.set_grad_enabled(False)
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    # dtype
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map.get(dtype, torch.float16)

    # 1) tokenizer / text encoder（冻结）
    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = UMT5EncoderModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=torch_dtype).to(device)
    text_encoder.eval()
    text_encoder.requires_grad_(False)

    # 2) VAE（冻结）
    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch_dtype).to(device)
    vae.eval()
    vae.requires_grad_(False)

    # 3) 调度器（采样）
    ttt = FlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")
    sample_scheduler = UniPCMultistepScheduler.from_config(ttt.config, flow_shift=5)

    # 4) 3D Transformer（冻结）
    transformer = WanTransformer3DModel.from_pretrained(model_id, subfolder="transformer", torch_dtype=torch_dtype).to(device)
    transformer.eval()
    transformer.requires_grad_(False)

    # 确保存在 patch_embedding_extra（与训练保持一致）
    if not hasattr(transformer, "patch_embedding_extra"):
        transformer.patch_embedding_extra = copy.deepcopy(transformer.patch_embedding)
        transformer.patch_embedding_extra.requires_grad_(False)
    else:
        transformer.patch_embedding_extra.requires_grad_(False)

    # 条件注意力处理器：使 encoder_contion_states / encoder_first_states 生效
    for blk in transformer.blocks:
        blk.attn1.set_processor(ConditionAttnProcessor2_0())

    # 注册 VAE 统计量（标准化）
    latents_mean = torch.tensor(vae.config.latents_mean).float().view(1, vae.config.z_dim, 1, 1, 1).to(device)
    latents_std = torch.tensor(vae.config.latents_std).float().view(1, vae.config.z_dim, 1, 1, 1).to(device)

    # 5) 可选：挂载第一种 LoRA（冻结）
    text_encoder, transformer = maybe_mount_p1_lora(
        text_encoder, transformer, p1_model,
        p1_r_text=p1_r_text, p1_alpha_text=p1_alpha_text,
        p1_r_transf=p1_r_transf, p1_alpha_transf=p1_alpha_transf,
    )

    # 6) 创建并加载条件路径 LoRA（第二种，cond_adapter）
    cond_adapter = LoRAConv3d(in_channels=vae.config.z_dim, r=64, alpha=64).to(device).eval()
    if cond_lora_ckpt is not None and os.path.isfile(cond_lora_ckpt):
        state = _safe_load_state(cond_lora_ckpt)
        # 可能是 {"cond_lora": {...}}，也可能直接是 {...}
        if "cond_lora" in state and isinstance(state["cond_lora"], dict):
            cond_state = state["cond_lora"]
        else:
            cond_state = state
        missing, unexpected = cond_adapter.load_state_dict(cond_state, strict=False)
        rank_zero_print(f"[Cond-LoRA] Loaded cond_adapter. missing={len(missing)}, unexpected={len(unexpected)}")
    else:
        rank_zero_print("[WARN] 未加载 cond_adapter 权重（--cond_lora_ckpt 未提供或文件不存在），将仅以恒等适配推理。")

    # 7) Pipeline
    pipe = WanPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
        scheduler=sample_scheduler,
    ).to(device)

    # 8) 载入条件视频、首帧并编码为 latent
    cond_video = load_video_as_tensor(cond_video_path, num_frames, height, width, device)  # [1,C,F,H,W], [-1,1]
    first_frame = load_first_as_tensor(first_frame_path, height, width, device)           # [1,C,1,H,W], [-1,1]

    cond_video = cond_video.to(device=device, dtype=vae.dtype)
    first_frame = first_frame.to(device=device, dtype=vae.dtype)

    with torch.no_grad():
        cond_latent = vae.encode(cond_video).latent_dist.sample()   # [1,z,F',H',W']
        cond_latent = (cond_latent - latents_mean) / latents_std

        first_latent = vae.encode(first_frame).latent_dist.sample() # [1,z,1,H',W']
        first_latent = (first_latent - latents_mean) / latents_std

    # 应用 LoRA 适配器（仅作用在 cond_latent 上，保持与训练一致）
    cond_latent = cond_adapter(cond_latent)

    # 9) 文本编码
    prompt_embeds = encode_prompt(tokenizer, text_encoder, [prompt], device)

    # 10) 采样（通过 attention_kwargs 注入 cond + first）
    attention_kwargs = {
        "encoder_contion_states": cond_latent,
        "encoder_first_states": first_latent,
    }
    out = pipe(
        prompt=[prompt],
        height=height,
        width=width,
        num_frames=num_frames,
        guidance_scale=guidance_scale,
        attention_kwargs=attention_kwargs,
    )
    video = out.frames[0]  # [F, H, W, C] in [0,1], numpy

    # 11) 可视化拼接与保存：条件视频 | 首帧 | 生成
    cond_vis = cond_video.squeeze(0).permute(1, 2, 3, 0).float()  # [F,H,W,C]
    cond_vis = ((cond_vis + 1.0) * 0.5).clamp(0, 1).cpu().numpy()

    # first 可视化（改这里）
    ff = first_frame
    if ff.dim() == 4:
        ff = ff.unsqueeze(2)              # [1,C,1,H,W]
    ff = ff[:, :, :1]                     # 保留首帧
    first_vis = ff.squeeze(0).permute(1, 2, 3, 0).float()  # [1,H,W,C]
    first_vis = ((first_vis + 1.0) * 0.5).clamp(0, 1).cpu().numpy()
    first_vis = np.repeat(first_vis, cond_vis.shape[0], axis=0)   # [F,H,W,C]

    # 对齐帧数（取最短）
    min_f = min(video.shape[0], cond_vis.shape[0], first_vis.shape[0])
    video = video[:min_f]
    cond_vis = cond_vis[:min_f]
    first_vis = first_vis[:min_f]

    # 尺寸应已一致，如需保险可在此处 resize（可选）
    # 例如：
    # import cv2
    # h, w = video.shape[1:3]
    # cond_vis = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) for f in cond_vis], axis=0)
    # first_vis = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) for f in first_vis], axis=0)

    concat = np.concatenate([cond_vis, first_vis, video], axis=2)  # [F, H, W*3, C]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    export_to_video(concat, output_video_path=out_path, fps=fps)
    rank_zero_print(f"[DONE] Saved side-by-side video to {out_path}")


# -------------------- CLI --------------------
def build_argparser():
    p = argparse.ArgumentParser(description="Conditional + First-Frame LoRA Inference for Wan Pipeline")
    p.add_argument("--model_id", type=str, required=True, help="基础模型路径/ID（包含 tokenizer/text_encoder/vae/transformer/scheduler 子目录）")
    p.add_argument("--cond_video", type=str, required=True, help="条件视频路径（如 .mp4）")
    p.add_argument("--first_frame", type=str, required=True, help="首帧路径（图片或视频皆可；视频将取第1帧）")
    p.add_argument("--prompt", type=str, required=True, help="文本提示词")
    p.add_argument("--out", type=str, default="outputs/sample.mp4", help="输出视频路径")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num_frames", type=int, default=49)  # 与训练/数据集保持一致
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--guidance_scale", type=float, default=5.0)

    # 第二种 LoRA（cond_adapter）ckpt
    p.add_argument("--cond_lora_ckpt", type=str, default=None, help="训练得到的 cond_adapter 权重（.ckpt 或 .pt）")

    # 第一种 LoRA（可选，冻结）
    p.add_argument("--p1_model", type=str, default=None, help="第一种 LoRA 的 ckpt（含 text_encoder_lora / transformer_lora / patch_embedding_extra）")
    p.add_argument("--p1_r_text", type=int, default=None)
    p.add_argument("--p1_alpha_text", type=int, default=None)
    p.add_argument("--p1_r_transf", type=int, default=None)
    p.add_argument("--p1_alpha_transf", type=int, default=None)

    # 设备与精度
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    run_infer(
        model_id=args.model_id,
        cond_video_path=args.cond_video,
        first_frame_path=args.first_frame,
        prompt=args.prompt,
        out_path=args.out,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        fps=args.fps,
        guidance_scale=args.guidance_scale,
        cond_lora_ckpt=args.cond_lora_ckpt,
        p1_model=args.p1_model,
        p1_r_text=args.p1_r_text,
        p1_alpha_text=args.p1_alpha_text,
        p1_r_transf=args.p1_r_transf,
        p1_alpha_transf=args.p1_alpha_transf,
        device=args.device,
        dtype=args.dtype,
        seed=args.seed,
    )
