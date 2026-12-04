# InteractGesture

Inference code for [InteractGesture](https://arxiv.org/abs/2608.25734): Synchronous Chunk Guidance, Progressive Chunk Guidance, and circle generation.

## Setup

Follow [GestureLSM](https://github.com/andypinxinliu/GestureLSM) for the environment, BEAT2 data, SMPL-X assets, normalization statistics, and pretrained diffusion/RVQ-VAE checkpoints. `--assets` points to that setup directory, containing `datasets/`, `ckpt/`, and `mean_std/`. Circle generation uses a paired audio/SMPL-X recording. A sibling `.TextGrid` is reused when present; otherwise it uses GestureLSM's Whisper/MFA preprocessing.

## Evaluation — Table 1

```bash
python evaluate.py --assets /path/to/GestureLSM --schedule synchronous
python evaluate.py --assets /path/to/GestureLSM --schedule progressive
```

Both use the 15 speaker-2 test recordings, absolute wrist/elbow targets, densities 1/2/5, 20 DDIM steps, and a 10 cm failure threshold. Metrics are saved under `outputs/<schedule>/metrics.json`.

## Circle generation

```bash
python generate.py --assets /path/to/GestureLSM --audio /path/to/recording.wav --gt /path/to/recording.npz
```

The default is the existing right-index circle at frames 300–400, in pelvis-local coordinates, with Progressive Chunk Guidance. Motion and target NPZ files plus the audio are saved under `outputs/circle/`.
