"""pi0.5 on LIBERO through FlashRT-Train's policy schedule: the observation and the action conventions.

The observation follows openpi's LIBERO policy as the public pi0.5 LIBERO checkpoints are configured: the agent view
and the wrist view, the third camera absent (left out, or fed blank and masked), the task text as the prompt (no state
in it), actions unnormalized by the checkpoint's quantile statistics.
"""

import json
import os
import pathlib

import numpy as np

from ..views import ViewPolicy, device_images  # noqa: F401

ACTION_DIM, ENV_ACTION_DIM = 32, 7


class Prompts:
    """Prompts as the model's text columns: openpi's prompt without a state (bos, the cleaned text, a newline)."""

    def __init__(self, tokenizer=None, text_tokens=64):
        import sentencepiece

        # PaliGemma's SentencePiece model (openpi caches it under ~/.cache/openpi/big_vision)
        tokenizer = tokenizer or os.path.expanduser("~/.cache/openpi/big_vision/paligemma_tokenizer.model")
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer))
        self.text_tokens, self._tokens = text_tokens, {}

    def __call__(self, prompts):
        """(token ids int64 [B, text_tokens], masks uint8 [B, text_tokens]), on the host."""
        rows, masks = [], []
        for p in prompts:
            if p not in self._tokens:
                ids = self.tokenizer.encode(p.strip().replace("_", " ").replace("\n", " "), add_bos=True) + self.tokenizer.encode("\n")
                if len(ids) > self.text_tokens:
                    raise ValueError(f"prompt of {len(ids)} tokens does not fit {self.text_tokens} text columns")
                tok, mask = np.zeros(self.text_tokens, dtype=np.int64), np.zeros(self.text_tokens, dtype=np.uint8)
                tok[: len(ids)], mask[: len(ids)] = ids, 1
                self._tokens[p] = (tok, mask)
            rows.append(self._tokens[p][0])
            masks.append(self._tokens[p][1])
        return np.stack(rows), np.stack(masks)


class Policy(ViewPolicy):
    """The checkpoint behind the trainer's policy schedule, with the LIBERO observation and action conventions."""

    def __init__(self, checkpoint_dir, *, tokenizer=None, text_tokens=64, horizon=10, trainable=False, arena_gib=24.0, device=0,
                 graph=False, trainer_kwargs=None, cameras=2):
        checkpoint_dir = pathlib.Path(checkpoint_dir)
        stats = json.loads((checkpoint_dir / "assets" / "physical-intelligence" / "libero" / "norm_stats.json").read_text())["norm_stats"]["actions"]
        self.q01 = np.asarray(stats["q01"], dtype=np.float32)[:ENV_ACTION_DIM]
        self.q99 = np.asarray(stats["q99"], dtype=np.float32)[:ENV_ACTION_DIM]
        self.prompts = Prompts(tokenizer, text_tokens)
        # LIBERO has two views. cameras=2 (the default) runs the model on them alone; cameras=3 feeds the third slot a
        # blank image with its mask off, the host policy's form: the same function at the cost of a third of the
        # prefix (examples/camera_slots_libero.py reads the difference between the two).
        super().__init__(checkpoint_dir / "model.safetensors", text_tokens=text_tokens, horizon=horizon, trainable=trainable, arena_gib=arena_gib,
                         device=device, graph=graph, trainer_kwargs=trainer_kwargs, cameras=cameras)

    def tokens(self, prompts):
        return self.prompts(prompts)

    def env_actions(self, raw):
        """The simulator's actions [B, horizon, 7] from the model's normalized output (the checkpoint's quantile
        statistics); `raw`: a device array [B, horizon, action_dim], or its values on the host."""
        x = (raw if isinstance(raw, np.ndarray) else raw.numpy())[..., :ENV_ACTION_DIM].astype(np.float32)
        return (x + 1.0) / 2.0 * (self.q99 - self.q01 + 1e-6) + self.q01
