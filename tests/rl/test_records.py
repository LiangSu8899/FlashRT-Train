"""The record store: the layout it assumes and the round trip with an absent camera left out (CPU)."""

import torch

from flashrt_train.rl.records import RecordLayout, Records


def test_layout_of_pi05_records():
    layout = RecordLayout()
    assert layout.keys(40, 10) == 3 * 256 + 40 + 10
    assert layout.record_bytes(40, 10) == 15_923_264
    assert layout.record_bytes(64, 10) % 64 == 0


def small():
    return RecordLayout(layers=2, head_dim=4, camera_tokens=8, cameras=3)


def test_round_trip_with_an_absent_camera():
    layout = small()
    size = layout.record_bytes(5, 3)
    store = Records(size, 16, horizon=3, text_tokens=5, absent_cameras=[2], layout=layout)
    assert store.known_layout and store.compact
    assert store.stored == size - 2 * layout.layers * 8 * layout.head_dim * 2
    g = torch.Generator().manual_seed(0)
    rec = torch.randint(0, 256, (6, size), dtype=torch.uint8, generator=g)
    columns = rec[:, : store.kv].view(6, 2 * layout.layers, store.keys, layout.head_dim * 2)
    columns[:, :, 16:24] = 0  # the absent camera's keys and values: padding the engine never reads
    store.put(slice(4, 10), rec)
    idx = torch.tensor([9, 4, 7])
    assert torch.equal(store.get(idx), rec[idx - 4])


def test_whole_records_when_asked_or_when_the_layout_is_unknown():
    layout = small()
    size = layout.record_bytes(5, 3)
    g = torch.Generator().manual_seed(1)
    rec = torch.randint(0, 256, (4, size), dtype=torch.uint8, generator=g)
    whole = Records(size, 4, horizon=3, text_tokens=5, absent_cameras=[2], full=True, layout=layout)
    assert not whole.compact and whole.stored == size
    whole.put(slice(0, 4), rec)
    assert torch.equal(whole.get(torch.arange(4)), rec)
    unknown = Records(size + 64, 4, horizon=3, text_tokens=5, absent_cameras=[2], layout=layout)
    assert not unknown.known_layout and not unknown.compact and unknown.stored == size + 64
