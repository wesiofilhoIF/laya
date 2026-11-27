"""Count optimizer and GradScaler calls while using the official Laya trainer."""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import torch
from laya.train_cli import main as laya_main


def instrument():
    counts = {'optimizer_steps': 0, 'grad_scaler_step_attempts': 0}
    optimizer_step = torch.optim.AdamW.step
    scaler_step = torch.amp.GradScaler.step

    @functools.wraps(optimizer_step)
    def optimizer_wrapper(self, *args, **kwargs):
        result = optimizer_step(self, *args, **kwargs)
        counts['optimizer_steps'] += 1
        return result

    @functools.wraps(scaler_step)
    def scaler_wrapper(self, *args, **kwargs):
        counts['grad_scaler_step_attempts'] += 1
        return scaler_step(self, *args, **kwargs)

    torch.optim.AdamW.step = optimizer_wrapper
    torch.amp.GradScaler.step = scaler_wrapper
    return counts


def main():
    if len(sys.argv) < 4 or sys.argv[1] != '--counts' or sys.argv[3] != '--':
        raise SystemExit('usage: instrumented_train --counts PATH -- <laya-train arguments>')
    path = Path(sys.argv[2])
    counts = instrument()
    try:
        return laya_main(sys.argv[4:])
    finally:
        path.parent.mkdir(parents=True, exist_ok=True)
        counts['skipped_optimizer_steps'] = counts['grad_scaler_step_attempts'] - counts['optimizer_steps']
        path.write_text(json.dumps(counts, indent=2) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
