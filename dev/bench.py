"""Latency of one world-model rollout step for a batch of candidates (the "rollout step" row of the settings table).

    uv run python dev/bench.py --model wm_stage2 --batch 256

A rollout step = one control step of B candidate futures of one box. Timed: a rollout of ``--horizon`` steps from one
given pose, best of 3 after a warm-up, divided by the horizon. The inputs are synthetic: the time does not depend on them.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stack.world_model import load_model                        # noqa: E402


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default = 'wm_stage2')
    parser.add_argument('--batch', type = int, default = 256)
    parser.add_argument('--horizon', type = int, default = 32)
    cli = parser.parse_args()

    torch.set_float32_matmul_precision('high')
    model, args = load_model(cli.model, 'cuda')
    B, T, K, M = cli.batch, cli.horizon + 1, args['num_points'], args['num_others']
    identity = torch.tensor([1., 0., 0., 0., 1., 0.], device = 'cuda')
    xyz, rot6d = torch.zeros(B, 1, 3, device = 'cuda') + .1, identity.expand(B, 1, 6).contiguous()
    points, lengths = torch.randn(B, T, K, 3, device = 'cuda') * .05 + .1, torch.full((B, 3), .055, device = 'cuda')
    others = (torch.randn(B, M, 1, 3, device = 'cuda').expand(B, M, T, 3).contiguous() * .2, identity.expand(B, M, T, 6).contiguous(), torch.full((B, M, 3), .055, device = 'cuda')) if M else None

    def rollout():
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.rollout(xyz, rot6d, points, lengths, others)
        torch.cuda.synchronize()
        return time.perf_counter() - start

    rollout()
    seconds = min(rollout() for _ in range(3))
    print(f'{cli.model}, {B} candidates: {seconds / cli.horizon * 1e3:.2f} ms per rollout step ({torch.cuda.get_device_name(0)})')


if __name__ == '__main__':
    main()
