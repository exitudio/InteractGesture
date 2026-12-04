from collections import OrderedDict
import torch
from loguru import logger


def load_checkpoints(model, save_path, load_name='model'):
    checkpoint = torch.load(save_path, map_location='cpu', weights_only=False)
    state = checkpoint.get('model_state_dict', checkpoint.get('model_state', checkpoint))
    target = model.module if isinstance(model, torch.nn.DataParallel) else model
    state = {k.removeprefix('module.'): v for k, v in state.items()
             if 'modality_encoder.audio_encoder.' not in k}
    result = target.load_state_dict(state, strict=False)
    allowed = {'denoiser.time_embedding.cond_proj.weight'}
    bad = [k for k in result.missing_keys if k not in allowed]
    for key in result.missing_keys:
        if key in allowed and torch.count_nonzero(target.state_dict()[key]):
            bad.append(key)
    if bad or result.unexpected_keys:
        raise RuntimeError(f'{load_name}: checkpoint mismatch: {bad}, {result.unexpected_keys}')
    logger.info(f'Loaded {load_name}: {save_path}')
    return model
