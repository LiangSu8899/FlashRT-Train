"""Does flashrt_train.lm.rl.chat lay a conversation out as the host's chat template did? Recorded trajectories
(``input_ids`` with the ``generated`` mask, as tools/lm/lm_score_check.py reads them) are taken apart into the system
text, each turn's text and the answers' own tokens, built again turn by turn, and compared token for token.

    python tools/lm/lm_rl_chat_check.py <checkpoint dir> <trajectory.safetensors> [more ...]
"""
import sys

import numpy as np
from safetensors.numpy import load_file

from flashrt_train.lm.rl.chat import REASONING, Chat


def check(chat: Chat, path: str) -> tuple[int, int, int]:
    t = load_file(path)
    ids = np.asarray(t["input_ids"]).reshape(-1)
    # `generated` is by row: row r's next token was sampled. By token: token j is the model's own when row j - 1 says so
    gen = np.concatenate([[False], np.asarray(t["generated"]).reshape(-1).astype(bool)[:-1]])
    cell = chat.patch * chat.merge
    switches = (np.flatnonzero(gen[1:] != gen[:-1]) + 1).tolist()
    spans = [0] + switches + [ids.size]  # injected, generated, injected, ...
    rebuilt: list[int] = []
    for k in range(len(spans) - 1):
        piece = ids[spans[k] : spans[k + 1]]
        if k % 2 == 1:  # an answer: its own tokens
            rebuilt += piece.tolist()
            continue
        if piece.size and not (piece == chat.image_pad).any():  # the closing marker after the last answer
            rebuilt += chat.encode(chat.decode(piece))
            continue
        # an injected turn: its text up to the first frame, the cameras' labels and the frames' sizes
        starts = np.flatnonzero(piece == chat.vision_start)
        ends = np.flatnonzero(piece == chat.vision_end)
        lead = chat.decode(piece[: starts[0]])
        cameras, sizes = [], []
        for i, (a, b) in enumerate(zip(starts, ends)):
            label = lead if i == 0 else chat.decode(piece[ends[i - 1] + 1 : a])
            cameras.append(label[label.rindex("[") + 1 : -1])
            side = int(round((b - a - 1) ** 0.5)) * cell
            sizes.append((side, side))
        text = lead[: lead.rindex("[")]
        if k == 0:
            head, user = "<|im_start|>system\n" + REASONING + "\n\n", "<|im_end|>\n<|im_start|>user\n"
            assert text.startswith(head), text[:80]
            system, text = text[len(head) :].split(user)
            rebuilt += chat.first_prompt(system, text, cameras, sizes)
        else:
            user = "\n<|im_start|>user\n"  # after the answer's own <|im_end|>
            assert text.startswith(user), text[:80]
            rebuilt += chat.next_turn(text[len(user) :], cameras, sizes)
    same = min(len(rebuilt), ids.size)
    differ = int((np.asarray(rebuilt[:same]) != ids[:same]).sum()) + abs(len(rebuilt) - ids.size)
    return ids.size, len(spans) // 2, differ


def main() -> None:
    chat = Chat(sys.argv[1])
    failures = 0
    for path in sys.argv[2:]:
        tokens, answers, differ = check(chat, path)
        failures += differ != 0
        print(f"{'ok  ' if differ == 0 else 'FAIL'}  {tokens} tokens, {answers} answers: built turn by turn == recorded ({differ} differ)  {path.split('/')[-1][:24]}")
    print("all ok" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
