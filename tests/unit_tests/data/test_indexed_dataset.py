# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import mmap
import pickle

import numpy
import pytest

from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
from megatron.core.datasets.indexed_dataset import _IndexWriter


def test_sequence_pointers():
    writer = _IndexWriter("unused", numpy.int32)
    cases = (
        ([], []),
        ([1, 2, 3], [0, 4, 12]),
        (
            numpy.array([(1 << 31) - 100, 123, 1], dtype=numpy.int32),
            [0, 8_589_934_192, 8_589_934_684],
        ),
    )

    for sequence_lengths, expected in cases:
        numpy.testing.assert_array_equal(
            writer._sequence_pointers(sequence_lengths), numpy.array(expected, dtype=numpy.int64)
        )


@pytest.mark.skipif(not hasattr(mmap, "MADV_RANDOM"), reason="MADV_RANDOM is unavailable")
@pytest.mark.parametrize("bin_random, mmap_bin", [(False, True), (True, True), (True, False)])
def test_mmap_bin_random_advice(tmp_path, monkeypatch, bin_random, mmap_bin):
    """Check that only mapped token files receive advice, including after unpickling."""
    calls = []

    class RecordingMmap(mmap.mmap):
        """Identify the token and index files by their different sizes."""

        def madvise(self, option, *args):
            """Record and forward advice to the OS."""
            calls.append((self.size(), option))
            return super().madvise(option, *args)

    monkeypatch.setattr(mmap, "mmap", RecordingMmap)
    prefix = str(tmp_path / "data")
    tokens = numpy.array([1, 2, 3, 4], dtype=numpy.int32)
    tokens.tofile(prefix + ".bin")
    with _IndexWriter(prefix + ".idx", numpy.int32) as writer:
        writer.write([2, 2], None, [0, 1, 2])
    config = GPTDatasetConfig(
        random_seed=1234, sequence_length=2, mmap_bin_files=mmap_bin, mmap_bin_random=bin_random
    )
    expected = [(tokens.nbytes, mmap.MADV_RANDOM)] if mmap_bin and bin_random else []
    dataset = GPTDataset.build_low_level_dataset(prefix, config)
    numpy.testing.assert_array_equal(dataset.get(1), [3, 4])
    assert calls == expected

    calls.clear()
    reopened = pickle.loads(pickle.dumps(dataset))
    numpy.testing.assert_array_equal(reopened.get(1), [3, 4])
    assert calls == expected
