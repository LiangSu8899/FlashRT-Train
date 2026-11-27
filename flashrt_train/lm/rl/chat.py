"""The model family's chat layout as tokens, for the robot-use conversation: a system message, then user turns of text
and labelled camera frames, each answered by the model. What the family's chat template renders for these messages
with thinking on and no tools, written out:

    <|im_start|>system\\n{reasoning}\\n\\n{system}<|im_end|>\\n
    <|im_start|>user\\n{text}[camera]<|vision_start|><|image_pad|>...<|vision_end|>...<|im_end|>\\n
    <|im_start|>assistant\\n<think>\\n         <- the model goes on from here; its answer ends with its <|im_end|>

The answer's closing <|im_end|> is the model's own token (the stop token it sampled); the line break after it and
the next turn are injected.

An image is its merged patches as that many <|image_pad|> tokens. The answer's own tokens are kept as generated;
only what is injected (the turn's text and markers) is tokenized, and a piece of text between two special tokens is
tokenized by itself, so the tokens of a conversation built turn by turn are those of the whole rendered at once.

The tokenizer is the family's tokenizer.json through the ``tokenizers`` library (scaffolding: the one dependency of
this module).
"""
from __future__ import annotations

import json
import os
from typing import Sequence

REASONING = ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider "
             "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.")
THINK_END = "</think>"


class Chat:
    def __init__(self, model_dir: str) -> None:
        import tokenizers

        self.tokenizer = tokenizers.Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        with open(os.path.join(model_dir, "config.json")) as f:
            config = json.load(f)
        vision = config["vision_config"]
        self.patch, self.merge = int(vision["patch_size"]), int(vision["spatial_merge_size"])
        self.image_pad = int(config["image_token_id"])
        self.vision_start = self._id("<|vision_start|>")
        self.vision_end = self._id("<|vision_end|>")
        self.im_end = self._id("<|im_end|>")
        with open(os.path.join(model_dir, "generation_config.json")) as f:
            eos = json.load(f)["eos_token_id"]
        self.stops = [int(t) for t in (eos if isinstance(eos, list) else [eos])]

    def _id(self, token: str) -> int:
        value = self.tokenizer.token_to_id(token)
        if value is None:
            raise ValueError(f"the tokenizer has no {token}")
        return int(value)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    def image_tokens(self, height: int, width: int) -> int:
        """The <|image_pad|> tokens of a frame; frames come in sizes the processor keeps (whole merged patches)."""
        cell = self.patch * self.merge
        if height % cell or width % cell:
            raise NotImplementedError(f"a {height} x {width} frame is not whole {cell}-pixel cells: the processor would resize it")
        return (height // cell) * (width // cell)

    def _user(self, text: str, cameras: Sequence[str], frames: Sequence[tuple[int, int]]) -> list[int]:
        """A user turn after its opening marker: the text, then "[camera]" and the frame per camera, and the markers that
        hand the turn to the model."""
        ids: list[int] = []
        lead = text
        for name, (height, width) in zip(cameras, frames):
            ids += self.encode(lead + f"[{name}]") if not ids else self.encode(f"[{name}]")
            ids += [self.vision_start] + [self.image_pad] * self.image_tokens(height, width) + [self.vision_end]
            lead = ""
        if not ids:  # a turn without frames
            ids = self.encode(lead)
        return ids + self.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n")

    def first_prompt(self, system: str, text: str, cameras: Sequence[str], frames: Sequence[tuple[int, int]]) -> list[int]:
        head = "<|im_start|>system\n" + REASONING + "\n\n" + system.strip() + "<|im_end|>\n<|im_start|>user\n"
        # the head's last piece of text and the turn's text are one piece: tokenized together
        return self._turn(head, text, cameras, frames)

    def next_turn(self, text: str, cameras: Sequence[str], frames: Sequence[tuple[int, int]], closed: bool = True) -> list[int]:
        """What follows an answer: the next user turn. ``closed``: the answer ended with its own <|im_end|> (the stop
        token the model sampled); otherwise the marker is injected first."""
        return self._turn(("" if closed else "<|im_end|>") + "\n<|im_start|>user\n", text, cameras, frames)

    def _turn(self, head: str, text: str, cameras: Sequence[str], frames: Sequence[tuple[int, int]]) -> list[int]:
        return self._user(head + text.strip() if not cameras else head + text.lstrip(), cameras, frames)
