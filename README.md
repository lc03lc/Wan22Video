### python版本
python 3.9

### diffusers版本
(robot_lc) root@yotta-02-hgx-0016:/raid# pip show diffusers
Name: diffusers
Version: 0.35.0.dev0
Summary: State-of-the-art diffusion in PyTorch and JAX.
Home-page: https://github.com/huggingface/diffusers
Author: The Hugging Face team (past and future) with the help of all our contributors (https://github.com/huggingface/diffusers/graphs/contributors)
Author-email: diffusers@huggingface.co
License: Apache 2.0 License
Location: /raid/conda/envs/robot_lc/lib/python3.9/site-packages
Requires: filelock, huggingface-hub, importlib_metadata, numpy, Pillow, regex, requests, safetensors
Required-by: 

### torch版本
(robot_lc) root@yotta-02-hgx-0016:/raid# pip show torch
Name: torch
Version: 2.5.1
Summary: Tensors and Dynamic neural networks in Python with strong GPU acceleration
Home-page: https://pytorch.org/
Author: PyTorch Team
Author-email: packages@pytorch.org
License: BSD-3-Clause
Location: /raid/conda/envs/robot_lc/lib/python3.9/site-packages
Requires: filelock, fsspec, jinja2, networkx, sympy, typing-extensions
Required-by: accelerate, deepspeed, peft, pytorch-lightning, torchaudio, torchmetrics, torchvision

### 训练
`/mnt/nfs/workspace/lc/Video_Train/Wan22Video/_configs/5B_20000s_ff.yaml` 是训练示例，其中
```
video_root:  '/mnt/nfs/workspace/lc/Video_Train/Datasets/style1000_wan22/video_destyle_512x512_24fps_81f'
video_root2: '/mnt/nfs/workspace/lc/Video_Train/Datasets/style1000_wan22/video_style_512x512_24fps_81f'
first_root:  '/mnt/nfs/workspace/lc/Video_Train/Datasets/style1000_wan22/img_style'
```
video_root是输入，video_root2是ground truth，第三个是控制图像(可以是首帧，没有就传空文件夹)

### 推理
`/mnt/nfs/workspace/lc/Video_Train/Wan22Video/_configs/5B_20000s_ff_i.yaml` 是推理示例
