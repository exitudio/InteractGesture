# InteractGesture: Progressive Chunk Guidance for Continuous Streaming Co-Speech Gesture Control

### [[Project Page]](https://www.ekkasit.com/interactgesture-page/) [[Paper]](https://arxiv.org/abs/2608.25734)

![InteractGesture overview](https://www.ekkasit.com/interactgesture-page/assets/landing.png)

If you find our code or paper helpful, please consider starring our repository and citing:

```bibtex
@misc{pinyoanuntapong2026interactgestureprogressivechunkguidance,
  title={InteractGesture: Progressive Chunk Guidance for Continuous Streaming Co-Speech Gesture Control},
  author={Ekkasit Pinyoanuntapong and Ajinkya Deogade and Paul Streli and Wenjing Zhang and Joanna Materzynska and Pu Wang and Vittorio Ferrari and Jie Shen},
  year={2026},
  eprint={2608.25734},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2608.25734}
}
```

Inference code for Synchronous Chunk Guidance, Progressive Chunk Guidance, and circle generation.

## Setup

Follow [GestureLSM](https://github.com/andypinxinliu/GestureLSM) for the environment, BEAT2 data, SMPL-X assets, normalization statistics, and pretrained diffusion/RVQ-VAE checkpoints. `--assets` points to that setup directory, containing `datasets/`, `ckpt/`, and `mean_std/`. Circle generation uses a paired audio/SMPL-X recording. A sibling `.TextGrid` is reused when present; otherwise it uses GestureLSM's Whisper/MFA preprocessing.

## Evaluation — Table 1

```bash
python evaluate.py --assets /path/to/GestureLSM --schedule synchronous
python evaluate.py --assets /path/to/GestureLSM --schedule progressive
```

Both use the 15 speaker-2 test recordings, absolute wrist/elbow targets, densities 1/2/5, 20 DDIM steps, and a 10 cm failure threshold. Metrics are saved under `outputs/<schedule>/metrics.json`.

## Generation

```bash
python generate.py --assets /path/to/GestureLSM --audio /path/to/recording.wav --gt /path/to/recording.npz
```

The default is the existing right-index circle at frames 300–400, in pelvis-local coordinates, with Progressive Chunk Guidance. Motion and target NPZ files plus the audio are saved under `outputs/circle/`.

## 🙏 Acknowledgments

Our code builds on [GestureLSM](https://github.com/andypinxinliu/GestureLSM). We also thank [SynTalker](https://github.com/RobinWitch/SynTalker), [EMAGE](https://github.com/PantoMatrix/PantoMatrix/tree/main/scripts/EMAGE_2024), [DiffuseStyleGesture](https://github.com/YoungSeng/DiffuseStyleGesture), [GMD](https://github.com/korrawe/guided-motion-diffusion), and [MaskControl](https://github.com/exitudio/MaskControl/) for sharing their code and research.

## License

This code is released under the [MIT License](LICENSE).

Note that the third-party projects acknowledged above each have their own respective licenses, which must also be followed when using their code.
