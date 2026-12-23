"""Use the upstream evaluator. Compare official and independent selectors."""
import runpy
import sys


def main():
    method = sys.argv.pop(1)
    if method in ("numpy", "time"):
        import torch
        import gift.selector
        from selector import select

        def temporal_select(frames, text, k):
            ids = select(frames.float().cpu().numpy(), text.float().cpu().numpy(),
                         k, temporal=0.5 if method == "time" else 0.0)
            return torch.as_tensor(ids, device=frames.device)

        gift.selector.select_keyframes = temporal_select
    runpy.run_module("lmms_eval", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
