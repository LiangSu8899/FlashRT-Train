"""pi0.5 on LIBERO through FlashRT-Train's policy schedule: the observation and the action conventions.

The observation follows openpi's LIBERO policy as the public pi0.5 LIBERO checkpoints are configured: the agent view
and the wrist view, the third camera absent (left out, or fed blank and masked), the task text as the prompt (no state in it), actions unnormalized by the
checkpoint's quantile statistics.
"""

import json
import os
import pathlib

import numpy as np
import torch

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


def device_images(views, device):
    """bf16 [B, 3, 224, 224] in [-1, 1] on the device from a view's uint8 [B, 224, 224, 3]."""
    x = torch.from_numpy(np.ascontiguousarray(views)).to(device)
    return (x.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0).to(torch.bfloat16).contiguous()


class Policy:
    """The checkpoint behind the trainer's policy schedule, with the LIBERO observation and action conventions."""

    def __init__(self, checkpoint_dir, *, tokenizer=None, text_tokens=64, horizon=10, trainable=False, arena_gib=24.0, device=0,
                 graph=False, trainer_kwargs=None, cameras=2):
        from flashrt_train.native import Trainer

        checkpoint_dir = pathlib.Path(checkpoint_dir)
        stats = json.loads((checkpoint_dir / "assets" / "physical-intelligence" / "libero" / "norm_stats.json").read_text())["norm_stats"]["actions"]
        self.q01 = np.asarray(stats["q01"], dtype=np.float32)[:ENV_ACTION_DIM]
        self.q99 = np.asarray(stats["q99"], dtype=np.float32)[:ENV_ACTION_DIM]
        self.text_tokens, self.horizon = text_tokens, horizon
        # LIBERO has two views. cameras=2 (the default) runs the model on them alone; cameras=3 feeds the third slot a
        # blank image with its mask off, the host policy's form: the same function at the cost of a third of the
        # prefix (examples/camera_slots_libero.py reads the difference between the two).
        self.cameras = cameras
        self.device = torch.device("cuda", device)
        self.prompts = Prompts(tokenizer, text_tokens)
        kwargs = dict(objective="policy", gemm_algo="invariant", text_tokens=text_tokens, suffix_len=horizon, frozen=["paligemma."],
                      cameras=cameras, optimizer=trainable, max_grad_norm=1.0, device=device, arena_bytes=int(arena_gib * (1 << 30)))
        kwargs.update(trainer_kwargs or {})
        self.trainer = Trainer(str(checkpoint_dir / "model.safetensors"), **kwargs)
        if graph:
            self.trainer.set_policy_graph(True)

    def tokens(self, prompts):
        rows, masks = self.prompts(prompts)
        return torch.from_numpy(rows).to(self.device), masks

    def images(self, observations):
        """bf16 [B, 3, 224, 224] in [-1, 1] per camera slot (agent view, wrist view and, with three slots, a blank third)
        and the slots' masks."""
        def cam(key):
            return device_images(np.stack([o[key] for o in observations]), self.device)

        base, wrist = cam("image"), cam("wrist_image")
        if self.cameras == 2:
            return [base, wrist], np.ones((len(observations), 2), dtype=np.uint8)
        blank = torch.full_like(base, -1.0)
        return [base, wrist, blank], np.tile(np.asarray([[1, 1, 0]], dtype=np.uint8), (len(observations), 1))

    def observation(self, observations, prompts):
        """The engine's inputs for a batch of observations, on the device. They must outlive the calls that read them."""
        images, cameras = self.images(observations)
        tokens, masks = self.tokens(prompts)
        return {"images": images, "tokens": tokens, "masks": masks, "cameras": cameras}

    def prefix(self, inputs):
        """The kept prefix of `observation`'s result."""
        self.trainer.policy_prefix(inputs["images"], inputs["tokens"], inputs["masks"], image_masks=inputs["cameras"])

    def env_actions(self, raw):
        """The simulator's actions [B, horizon, 7] from the model's normalized output (the checkpoint's quantile statistics)."""
        x = raw[..., :ENV_ACTION_DIM].float().cpu().numpy()
        return (x + 1.0) / 2.0 * (self.q99 - self.q01 + 1e-6) + self.q01
