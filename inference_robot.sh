export PYTHONPATH=$(pwd)

CUDA_VISIBLE_DEVICES=2 python src/wan2_inference_plus.py --config=/mnt/nfs/workspace/lc/Video_Train/InteractionVideo/_configs/5B_20000s_ff_i.yaml --seed=1734 --ckpt_path /mnt/nfs/workspace/lc/Video_Train/InteractionVideo/_output_models/14B_20000step-2/checkpoints/step=4000.ckpt
