import numpy as np

INT16_MIN       = -32768
INT16_MAX       = 32767

INT16_FLOOR     = 1 / np.abs(INT16_MIN)
INT16_FLOOR_DB  = 20 * np.log10(INT16_FLOOR)


def mapping(x, in_min, in_max, out_min, out_max, clip=False):
    res = (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min

    if clip:
        return np.clip(res, out_min, out_max)

    return res


def mapping_coeff(in_min, in_max, out_min, out_max):
    factor = (out_max - out_min) / (in_max - in_min)
    offset = out_min - in_min * factor

    return factor, offset


def get_db(val, floor):
    return 20 * np.log10(np.maximum(val, floor))


def get_inverse_db(val):
    return 10 ** (val / 20)


def get_mid_side(audio_l, audio_r):
    if len(audio_l) != len(audio_r):
        raise ValueError("Both audio must have same length")

    mid = (audio_l + audio_r) / 2
    side = (audio_l - audio_r) / 2

    return mid, side


def get_rms(audio):
    if audio.ndim != 1:
        raise ValueError("Array dimension must be 1 dimension")

    audio_squared = audio ** 2
    return np.sqrt(np.sum(audio_squared) / audio.shape[0])


class CircularBuffer:
    def __init__(self, size):
        if size <= 0:
            raise ValueError("Buffer size must be positive")

        self.size = size
        self.buffer = np.empty(size, dtype=np.float32)

        self.start = 0
        self.count = 0

        self.output = np.empty(size, dtype=np.float32)


    def append(self, items):
        items = np.asarray(items, dtype=np.float32)

        if items.ndim != 1:
            raise ValueError("Input must be a 1D array")

        n = items.size

        if n == 0:
            return

        if n >= self.size:
            np.copyto(self.buffer, items[-self.size:])
            self.start = 0
            self.count = self.size

            return

        write_idx = (self.start + self.count) % self.size
        first = min(n, self.size - write_idx)
        np.copyto(self.buffer[write_idx:write_idx + first], items[:first])

        remaining = n - first

        if remaining > 0:
            np.copyto(self.buffer[:remaining], items[first:])

        overflow = max(0, self.count + n - self.size)

        self.start = (self.start + overflow) % self.size
        self.count = min(self.size, self.count + n)


    def read_into(self, out=None):
        if out is None:
            out = self.output

        else:
            if out.dtype != np.float32:
                raise TypeError("Output must have dtype float32")

            if out.ndim != 1 or out.size < self.count:
                raise ValueError("Output array is too small")

        n = self.count
        if n == 0:
            return out[:0]

        first = min(n, self.size - self.start)
        np.copyto(out[:first], self.buffer[self.start:self.start + first])

        remaining = n - first
        if remaining > 0:
            np.copyto(out[first:n], self.buffer[:remaining])

        return out[:n]


    def get(self):
        self.output.fill(0)

        if self.count == 0:
            return self.output

        data = self.read_into(
            np.empty(self.count, dtype=np.float32)
        )

        self.output[-self.count:] = data

        return self.output


    def get_last(self, n):
        if n < 0 or n > self.size:
            raise ValueError("n must be between 0 and buffer size")

        out = np.zeros(n, dtype=np.float32)

        if n == 0 or self.count == 0:
            return out

        available = min(n, self.count)

        offset = n - available

        start_idx = (
            self.start + self.count - available
        ) % self.size

        first = min(available, self.size - start_idx)

        np.copyto(
            out[offset:offset + first],
            self.buffer[start_idx:start_idx + first]
        )

        remaining = available - first

        if remaining > 0:
            np.copyto(
                out[offset + first:],
                self.buffer[:remaining]
            )

        return out


    def get_first(self, n):
        if n < 0 or n > self.size:
            raise ValueError("n must be between 0 and buffer size")

        out = np.zeros(n, dtype=np.float32)

        if n == 0 or self.count == 0:
            return out

        available = min(n, self.count)

        first = min(available, self.size - self.start)

        np.copyto(
            out[:first],
            self.buffer[self.start:self.start + first]
        )

        remaining = available - first

        if remaining > 0:
            np.copyto(
                out[first:available],
                self.buffer[:remaining]
            )

        return out