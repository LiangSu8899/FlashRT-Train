"""flashrt_train/hosts/vllm/frt_block_hash.py against vLLM's stock block hasher, no GPU: a request whose prompt ends inside a block
that holds two images is hashed as the engine does it (the prompt's blocks on arrival, the rest as tokens are
generated), and the hashes are compared with those of the next turn's request, whose prompt contains all of it.

  check_block_hash.py     prints, for the stock and the patched hasher, how many leading blocks agree
"""
import importlib
import os
import sys
import types

kv = importlib.import_module("vllm.v1.core.kv_cache_utils")
kv.init_none_hash(hash)  # the root of the hash chain, as the engine sets it up
BLOCK = 800


def feature(name, offset, length):
    return types.SimpleNamespace(identifier=name, mm_position=types.SimpleNamespace(offset=offset, length=length))


class Req:
    lora_request = None
    cache_salt = None
    prompt_embeds = None

    def __init__(self, tokens, n, features):
        self.all_token_ids, self.num_tokens, self.mm_features, self.block_hashes = tokens, n, features, []


def engine_hashes(tokens, prompt_len, features, hasher):
    r = Req(tokens, prompt_len, features)
    r.block_hashes += hasher(r)  # on arrival
    for n in range(prompt_len + 1, len(tokens) + 1):  # one generated token at a time
        r.num_tokens = n
        r.block_hashes += hasher(r)
    return r.block_hashes


def agree(layouts):
    hasher = kv.get_request_block_hasher(BLOCK, hash)
    out = []
    for name, prompt_len, images in layouts:
        tokens = list(range(5 * BLOCK))
        features = [feature(f"img{i}", o, 256) for i, o in enumerate(images)]
        first = engine_hashes(tokens, prompt_len, features, hasher)
        nxt = Req(tokens, len(tokens), features)
        second = hasher(nxt)
        same = 0
        while same < len(first) and first[same] == second[same]:
            same += 1
        out.append((name, same, len(first)))
    return out


LAYOUTS = [  # name, where the prompt ends, where the 256-token images start
    ("two images start in the block the prompt ends in", 1500, [900, 1200]),
    ("one image runs into that block, another starts in it", 1500, [700, 1000]),
    ("only the last image runs into that block", 1700, [1100, 1400]),
    ("no image in that block", 1700, [100, 400]),
]
print("stock  ", agree(LAYOUTS))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "flashrt_train", "hosts", "vllm"))
importlib.import_module("frt_block_hash").install(kv)
print("patched", agree(LAYOUTS))
