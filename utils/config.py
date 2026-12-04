"""Load the circle-generation configuration."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from omegaconf import OmegaConf


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('--test_ckpt', required=True)
    options = parser.parse_args()
    values = OmegaConf.to_container(OmegaConf.load(options.config), resolve=True)
    values['test_ckpt'] = options.test_ckpt
    values['name'] = 'circle'
    args = SimpleNamespace(**values)
    model_path = Path(__file__).resolve().parents[1] / args.cfg
    return args, OmegaConf.load(model_path)
