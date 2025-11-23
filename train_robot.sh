export PYTHONPATH=$(pwd)

CUDA_VISIBLE_DEVICES=5 python src/wan2_trainer_plus.py --config=/mnt/nfs/workspace/lc/Video_Train/InteractionVideo/_configs/5B_20000s_ff.yaml --seed=1342 ----ckpt_path /mnt/nfs/workspace/lc/Video_Train/InteractionVideo/_output_models/14B_20000step/checkpoints/step=5000.ckpt
