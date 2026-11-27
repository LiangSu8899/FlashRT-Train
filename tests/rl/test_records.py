"""The record store: the layout it assumes and the round trip with an absent camera left out (CPU)."""

import numpy as np

from flashrt_train import device
from flashrt_train.rl.records import RecordLayout, Records


def test_layout_of_pi05_records():
    layout = RecordLayout()
    assert layout.keys(40, 10) == 3 * 256 + 40 + 10
    assert layout.record_bytes(40, 10) == 15_923_264
    assert layout.record_bytes(64, 10) % 64 == 0


def small():
    return RecordLayout(layers=2, head_dim=4, camera_tokens=8, cameras=3)


def rows(index):
    return device.from_numpy(None, np.asarray(index, dtype=np.int64))


def test_round_trip_with_an_absent_camera():
    layout = small()
    size = layout.record_bytes(5, 3)
    store = Records(size, 16, horizon=3, text_tokens=5, absent_cameras=[2], layout=layout)
    assert store.known_layout and store.compact and not store.in_place
    assert store.stored == size - 2 * layout.layers * 8 * layout.head_dim * 2
    rec = np.random.default_rng(0).integers(0, 256, size=(6, size), dtype=np.uint8)
    columns = rec[:, : store.kv].reshape(6, 2 * layout.layers, store.keys, layout.head_dim * 2)
    columns[:, :, 16:24] = 0  # the absent camera's keys and values: padding the engine never reads
    store.put(4, device.from_numpy(None, rec))
    idx = np.asarray([9, 4, 7])
    assert np.array_equal(store.get(rows(idx)).numpy(), rec[idx - 4])
    assert np.array_equal(store.get(rows(idx[:2])).numpy(), rec[idx[:2] - 4])  # another batch size


def test_whole_records_when_asked_or_when_the_layout_is_unknown():
    layout = small()
    size = layout.record_bytes(5, 3)
    rec = np.random.default_rng(1).integers(0, 256, size=(4, size), dtype=np.uint8)
    whole = Records(size, 4, horizon=3, text_tokens=5, absent_cameras=[2], full=True, layout=layout)
    assert not whole.compact and whole.stored == size
    whole.put(0, device.from_numpy(None, rec))
    assert np.array_equal(whole.get(rows(np.arange(4))).numpy(), rec)
    whole.rows(1, 2).set(rec[:2])  # the engine's export target: the store's own rows
    assert np.array_equal(whole.get(rows([1, 2])).numpy(), rec[:2])
    unknown = Records(size + 64, 4, horizon=3, text_tokens=5, absent_cameras=[2], layout=layout)
    assert not unknown.known_layout and not unknown.compact and unknown.stored == size + 64
