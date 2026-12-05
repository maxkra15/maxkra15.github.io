"""Export warmed collection and optimizer timings from one native RSL-RL TensorBoard run."""
import argparse
import json
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", choices=("MPM", "HeightField"), required=True)
    parser.add_argument("--envs", type=int, required=True)
    parser.add_argument("--from-iteration", type=int, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--peak-mib", type=int)
    parser.add_argument("--controls-per-window", type=int, default=8)
    args = parser.parse_args()
    tb = EventAccumulator(str(args.run), size_guidance={"scalars": 0}).Reload()
    def values(tag):
        return {item.step: item.value for item in tb.Scalars(tag)}
    collect = values("Performance/collection_time")
    learn = values("Performance/learning_time")
    windows = [{"window": k, "collection_s": collect[k], "optimizer_s": learn[k]}
               for k in sorted(collect.keys() & learn.keys()) if k >= args.from_iteration]
    if not windows:
        raise ValueError("No matched warmed timing windows.")
    n = len(windows) * args.envs * args.controls_per_window
    collect_s = sum(w["collection_s"] for w in windows)
    learn_s = sum(w["optimizer_s"] for w in windows)
    captures = {tag.split("/")[1]: max(values(tag).values())
                for tag in tb.Tags()["scalars"] if tag.startswith("Capture/")}
    result = dict(model=args.model, gpu=args.gpu, envs=args.envs, controls_per_window=args.controls_per_window,
                  first_window=windows[0]["window"], last_window=windows[-1]["window"], transitions=n,
                  transitions_per_s=n/(collect_s+learn_s), collection_only_per_s=n/collect_s,
                  capture_counts=captures, peak_process_mib=args.peak_mib, windows=windows)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{args.model} {args.envs}: {result['transitions_per_s']:.1f} transitions/s")


if __name__ == "__main__":
    main()
