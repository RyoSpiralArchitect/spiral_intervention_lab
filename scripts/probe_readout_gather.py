"""Single-process MPS allocation check for a synthetic transposed Llama readout.

Use a fresh process for each layout. No worker, provider, or task data required.
"""
import argparse
import json

import torch

from SpiralInterventionLab.runtime.compiler import _readout_vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=("columns", "compiler"))
    args = parser.parse_args()
    torch.set_default_device("cpu")
    if not torch.backends.mps.is_available():
        parser.error("an MPS device is required")
    mps = torch.mps
    mps.set_per_process_memory_fraction(0.7)
    vocab, hidden = 128256, 3072
    token = 11
    idx = torch.tensor([token], dtype=torch.long, device="mps")
    weight = torch.zeros((vocab, hidden), dtype=torch.float16, device="mps").T
    weight[:, token] = 1
    mps.synchronize()
    mps.empty_cache()
    driver = mps.driver_allocated_memory()
    live = mps.current_allocated_memory()
    if args.layout == "columns":
        out = weight.index_select(1, idx).T.contiguous()
    else:
        out = _readout_vectors(weight, (token,))
    queued_bytes = mps.driver_allocated_memory() - driver
    mps.synchronize()
    print(json.dumps({
        "layout": args.layout, "torch": str(torch.__version__),
        "weight_bytes": weight.numel() * weight.element_size(),
        "driver_before_bytes": driver, "driver_delta_at_return_bytes": queued_bytes,
        "driver_delta_after_sync_bytes": mps.driver_allocated_memory() - driver,
        "live_delta_after_sync_bytes": mps.current_allocated_memory() - live,
        "exact": torch.equal(out.cpu(), torch.ones(1, hidden, dtype=torch.float16)),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
