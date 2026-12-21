"""Exercise prefix streaming, both encodings and output integrity without network."""

import io, struct, tempfile
from pathlib import Path
import numpy as np
import zstandard as zstd
from restore import clip_values, crop, samples, write, verify_wav


class Chunk:
    def __init__(self, data):
        self.data = data

    def read(self, n):
        n = min(n, 13107)
        x = self.data[:n]
        self.data = self.data[n:]
        return x


def test():
    rng = np.random.default_rng(11621)
    a = [rng.normal(size=(5, 102445 + i)).astype("f") for i in range(3)]
    payload = bytearray()
    for x in a:
        f = io.BytesIO()
        np.save(f, x, allow_pickle=False)
        b = f.getvalue()
        payload += struct.pack("<I", len(b)) + b
    for plain in [False, True]:
        raw = (bytes([3, 0, 0, 0, 184, 7, 1]) if plain else b"") + bytes(payload)
        v = zstd.ZstdCompressor(level=1).compress(raw)
        with zstd.ZstdDecompressor(max_window_size=2**20).stream_reader(
            Chunk(v), closefd=False, read_across_frames=False
        ) as reader:
            recovered = dict(
                clip_values(reader, dict(row=380, plain=plain, count=476), {380, 382})
            )
        assert all(np.array_equal(recovered[i], a[i - 380]) for i in (380, 382))
    y = crop(a[2], 4.005, 4.118)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "derived.wav"
        h = samples(y)
        write(path, y, h)
        verify_wav(path, h)
        write(path, y, h)
        try:
            write(path, y, "0" * 64)
        except ValueError:
            pass
        else:
            raise AssertionError
        try:
            verify_wav(path, "1" * 64)
        except ValueError:
            pass
        else:
            raise AssertionError
    print("Dictionary, plain, prefix, WAV, resume and wrong digest checks passed")


if __name__ == "__main__":
    test()
