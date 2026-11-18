"""Prefix-cache block hashes of multimodal requests, for blocks completed while decoding.

vLLM hashes a request's blocks in two places: the blocks inside the prompt when the request arrives, walking all of
its multimodal inputs, and the blocks that generated tokens complete, later, where the stock hasher looks at the
request's *last* multimodal input only (request_block_hasher passes start_mm_idx = -1). The first block completed
while decoding starts inside the prompt. When that block holds tokens of two images (an agent observation with two
camera views), the image before the last one is left out of its hash, the next turn's request hashes the same block
with both, and nothing from that block on is served from the cache: the whole previous turn is prefilled again.

The patch makes the late path walk the inputs from the first one, as the arrival path does, so both give the same
hash. Blocks that the stock code already hashed consistently keep their hashes."""
import os


def install(module):
    stock = module._gen_mm_extra_hash_keys

    def _gen_mm_extra_hash_keys(request, start_token_idx, end_token_idx, start_mm_idx):
        return stock(request, start_token_idx, end_token_idx, max(start_mm_idx, 0))

    module._gen_mm_extra_hash_keys = _gen_mm_extra_hash_keys
    print(f"[frt_block_hash] pid {os.getpid()}: block hashes completed while decoding walk every multimodal input", flush=True)
