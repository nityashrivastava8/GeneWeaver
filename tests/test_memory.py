from geneweaver.memory import safe_chunk_size


def test_clamps_to_free_vram():
    free = 1024 ** 3
    expected = int((free - 256 * 1024 ** 2) * 0.5) // 2
    assert safe_chunk_size(free, 10 ** 9) == expected


def test_small_request_untouched():
    assert safe_chunk_size(8 * 1024 ** 3, 1_000_000) == 1_000_000


def test_never_below_minimum():
    assert safe_chunk_size(0, 10 ** 9) == 1 << 16