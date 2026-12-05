"""Set the variance head and initial SAC temperature of a released soil-shaping actor."""

import argparse
import math
from pathlib import Path

import torch
from rsl_rl.modules.distribution import SquashedGaussianDistribution
from torch import nn

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--std", type=float, default=0.01)
parser.add_argument("--alpha", type=float, default=0.0001)
args = parser.parse_args()
if args.source.resolve() == args.output.resolve():
    parser.error("Provide a separate destination for the new checkpoint.")
if not math.exp(-5) < args.std < math.exp(2) or not math.isfinite(args.alpha) or args.alpha <= 0:
    parser.error("The scale must lie within the actor's variance bounds and alpha must be positive and finite.")
state = torch.load(args.source, map_location="cpu", weights_only=True)
actor = state["actor_state_dict"]
weights, bias = actor["mlp.4.weight"], actor["mlp.4.bias"]
actions = 7
if weights.shape[0] != 2 * actions or bias.shape != (2 * actions,):
    parser.error("Expected the native seven-joint mean and log-deviation head.")

# RSL-RL initializes just the variance rows. Preserve the seven learned outputs exactly.
head = nn.Module()
head.output_layer = nn.Linear(weights.shape[1], weights.shape[0])
head.output_layer.load_state_dict({"weight": weights, "bias": bias})
SquashedGaussianDistribution(actions, init_std=args.std).init_mlp_weights(head)
torch.testing.assert_close(head.output_layer.weight[:actions], weights[:actions], rtol=0, atol=0)
torch.testing.assert_close(head.output_layer.bias[:actions], bias[:actions], rtol=0, atol=0)
actor["mlp.4.weight"] = head.output_layer.weight.detach()
actor["mlp.4.bias"] = head.output_layer.bias.detach()
state["log_alpha"] = torch.full_like(state["log_alpha"], math.log(args.alpha))
torch.save(state, args.output)
