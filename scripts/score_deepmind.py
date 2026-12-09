"""Score DeepMind's searchless_chess checkpoints with our puzzle scorer.

Runs inside searchless_chess's own environment (JAX + Haiku), with this repo
on the path so the scoring code is exactly ours:

  cd ~/Projects/refs/searchless_chess
  PYTHONPATH=~/Projects/refs:<this repo> .venv/bin/python \
      <this repo>/scripts/score_deepmind.py --model 9M

Model configs follow searchless_chess/src/engines/constants.py.
"""

import argparse
import os
import time

import numpy as np
import orbax.checkpoint as ocp
from jax import random as jrandom
from searchless_chess.src import tokenizer, transformer, utils
from searchless_chess.src.engines import neural_engines

from kilochess.puzzles import load_puzzles, solve_all, summarize

# Only the action-value checkpoints load with the repo's Haiku code. The
# 9M_behavioral_cloning and 9M_state_value checkpoints were saved from a Flax
# model that isn't released, so they're left out rather than guessed at.
MODELS = {
    # name: (policy, checkpoint step)
    "9M": ("action_value", 6_400_000),
}
NUM_BUCKETS = 128


def build_engine(name: str, checkpoints: str, batch_size: int):
    policy, step = MODELS[name]
    output_size = NUM_BUCKETS
    config = transformer.TransformerConfig(
        vocab_size=utils.NUM_ACTIONS,
        output_size=output_size,
        pos_encodings=transformer.PositionalEncodings.LEARNED,
        max_sequence_length=tokenizer.SEQUENCE_LENGTH + 2,
        num_heads=8,
        num_layers=8,
        embedding_dim=256,
        apply_post_ln=True,
        apply_qk_layernorm=False,
        use_causal_mask=False,
    )
    predictor = transformer.build_transformer_predictor(config=config)
    init = predictor.initial_params(
        rng=jrandom.PRNGKey(1), targets=np.ones((1, 1), dtype=np.uint32)
    )
    params = ocp.Checkpointer(ocp.PyTreeCheckpointHandler()).restore(
        os.path.abspath(os.path.join(checkpoints, name, str(step), "params")),
        restore_args=ocp.checkpoint_utils.construct_restore_args(init),
    )
    _, bucket_values = utils.get_uniform_buckets_edges_values(NUM_BUCKETS)
    return neural_engines.ENGINE_FROM_POLICY[policy](
        return_buckets_values=bucket_values,
        predict_fn=neural_engines.wrap_predict_fn(
            predictor=predictor, params=params, batch_size=batch_size
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--puzzles", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    # action-value scores every legal move; batching them (with padding)
    # doesn't change results, it only saves passes
    engine = build_engine(args.model, args.checkpoints, batch_size=64)
    puzzles = load_puzzles(args.puzzles, args.limit)
    start = time.time()
    results = solve_all(puzzles, engine.play)
    print(f"{args.model} on {len(puzzles)} puzzles ({time.time() - start:.0f}s)")
    print(summarize(results))


if __name__ == "__main__":
    main()
