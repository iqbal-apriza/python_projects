import numpy as np


def get_fft(sample, window, cg, n_fft=2048):
    N = len(sample)

    sample_windowed = sample * window
    jw = np.fft.rfft(sample_windowed, n=n_fft)

    magnitude = np.abs(jw) / (N * cg)
    magnitude[1:-1] *= 2

    return magnitude


def get_pink_compensated_db(freq, magnitude, ref_freq=1000, floor=-60):
    magnitude_db = 20 * np.log10(np.maximum(magnitude, 1e-10))
    compensation = np.zeros_like(freq)

    valid = freq > 0

    compensation[valid] = 10 * np.log10(
        freq[valid] / ref_freq
    )

    compensated_db = magnitude_db + compensation
    compensated_db = np.maximum(compensated_db, floor)

    return compensated_db


def get_pink_compensated(freq, ref_freq=1000):
    compensation = np.zeros_like(freq)
    valid = freq > 0
    compensation[valid] = 10 * np.log10(freq[valid] / ref_freq)

    return compensation


def get_pink_compensated_linear(freq, ref_freq=1000):
    compensation = np.zeros_like(freq)
    valid = freq > 0
    compensation[valid] = 10 * np.log10(freq[valid] / ref_freq)

    return 10 ** (compensation / 20)


def compensate_pink(magnitude_db, compensation_coeff, floor=-60):
    compensated = magnitude_db + compensation_coeff
    return np.maximum(compensated, floor)


def compensate_pink_linear(magnitude, compensation_coeff, floor=0.0):
    compensated = magnitude * compensation_coeff
    return np.maximum(compensated, floor)


class LogFrequencyBinner:
    def __init__(
        self,
        sample_rate,
        fft_size,
        num_bars,
        min_freq,
        max_freq
    ):
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.num_bars = num_bars
        self.min_freq = min_freq
        self.max_freq = max_freq

        # Validate parameters
        if not (0 < min_freq < max_freq <= sample_rate / 2):
            raise ValueError("Invalid frequency range")

        if num_bars <= 0:
            raise ValueError("num_bars must be positive")

        # FFT frequency bins
        self.num_bins = fft_size // 2 + 1

        self.frequencies = (
            np.arange(self.num_bins) * sample_rate / fft_size
        )

        # Logarithmic frequency boundaries
        self.edges = np.geomspace(
            min_freq,
            max_freq,
            num_bars + 1
        )

        # Assign FFT bins to logarithmic bars
        self.valid_bins = np.where(
            (self.frequencies >= min_freq) &
            (self.frequencies < max_freq)
        )[0]

        self.bar_indices = (
            np.searchsorted(
                self.edges,
                self.frequencies[self.valid_bins],
                side='right'
            ) - 1
        )

        # Detect bars containing FFT bins
        self.occupied = (
            np.bincount(
                self.bar_indices,
                minlength=num_bars
            ) > 0
        )

        # Precompute interpolation parameters for empty bars
        self.centres = np.sqrt(
            self.edges[:-1] * self.edges[1:]
        )

        self.right = np.searchsorted(
            self.frequencies,
            self.centres
        )

        self.right = np.clip(
            self.right,
            1,
            self.num_bins - 1
        )

        self.left = self.right - 1

        self.alpha = (
            (self.centres - self.frequencies[self.left]) /
            (
                self.frequencies[self.right] -
                self.frequencies[self.left]
            )
        )

        # Reusable output buffer
        self.result = np.empty(num_bars, dtype=np.float64)


    def get_freq_position(self, f):
        return np.log10(f / self.min_freq) / np.log10(self.max_freq / self.min_freq)


    def get_frequencies(self):
        return self.centres.copy()


    def process(self, fft_magnitude):
        if len(fft_magnitude) != self.num_bins:
            raise ValueError(
                f"Expected {self.num_bins} FFT bins, "
                f"got {len(fft_magnitude)}"
            )

        # Reset output values
        self.result.fill(-np.inf)

        # MAX aggregation
        np.maximum.at(
            self.result,
            self.bar_indices,
            fft_magnitude[self.valid_bins]
        )

        # Interpolate empty bars
        empty = ~self.occupied

        self.result[empty] = (
            fft_magnitude[self.left[empty]] *
            (1 - self.alpha[empty]) +

            fft_magnitude[self.right[empty]] *
            self.alpha[empty]
        )

        return self.result


class MelFrequencyBinner:
    def __init__(
        self,
        sample_rate,
        fft_size,
        num_bars,
        min_freq,
        max_freq
    ):
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.num_bars = num_bars
        self.min_freq = min_freq
        self.max_freq = max_freq

        # Validate parameters
        if not (0 < min_freq < max_freq <= sample_rate / 2):
            raise ValueError("Invalid frequency range")

        if num_bars <= 0:
            raise ValueError("num_bars must be positive")

        # FFT frequency bins
        self.num_bins = fft_size // 2 + 1

        self.frequencies = (
            np.arange(self.num_bins) * sample_rate / fft_size
        )

        # Mel frequency boundaries
        mel_min = self.hz_to_mel(min_freq)
        mel_max = self.hz_to_mel(max_freq)

        mel_edges = np.linspace(
            mel_min,
            mel_max,
            num_bars + 1
        )

        self.edges = self.mel_to_hz(mel_edges)

        # Assign FFT bins to Mel bars
        self.valid_bins = np.where(
            (self.frequencies >= min_freq) &
            (self.frequencies < max_freq)
        )[0]

        self.bar_indices = (
            np.searchsorted(
                self.edges,
                self.frequencies[self.valid_bins],
                side='right'
            ) - 1
        )

        # Detect bars containing FFT bins
        self.occupied = (
            np.bincount(
                self.bar_indices,
                minlength=num_bars
            ) > 0
        )

        # Precompute interpolation parameters
        mel_centres = (
            mel_edges[:-1] + mel_edges[1:]
        ) / 2

        self.centres = self.mel_to_hz(mel_centres)

        self.right = np.searchsorted(
            self.frequencies,
            self.centres
        )

        self.right = np.clip(
            self.right,
            1,
            self.num_bins - 1
        )

        self.left = self.right - 1

        self.alpha = (
            (self.centres - self.frequencies[self.left]) /
            (
                self.frequencies[self.right] -
                self.frequencies[self.left]
            )
        )

        # Reusable output buffer
        self.result = np.empty(num_bars, dtype=np.float64)

    def hz_to_mel(self, f):
        return 2595 * np.log10(1 + f / 700)


    def mel_to_hz(self, m):
        return 700 * (10 ** (m / 2595) - 1)


    def get_freq_position(self, f):
        mel_min = self.hz_to_mel(self.min_freq)
        mel_max = self.hz_to_mel(self.max_freq)

        return (
            self.hz_to_mel(f) - mel_min
        ) / (mel_max - mel_min)


    def get_frequencies(self):
        return self.centres.copy()


    def process(self, fft_magnitude):
        if len(fft_magnitude) != self.num_bins:
            raise ValueError(
                f"Expected {self.num_bins} FFT bins, "
                f"got {len(fft_magnitude)}"
            )

        # Reset output values
        self.result.fill(-np.inf)

        # MAX aggregation
        np.maximum.at(
            self.result,
            self.bar_indices,
            fft_magnitude[self.valid_bins]
        )

        # Interpolate empty bars
        empty = ~self.occupied

        self.result[empty] = (
            fft_magnitude[self.left[empty]] *
            (1 - self.alpha[empty]) +

            fft_magnitude[self.right[empty]] *
            self.alpha[empty]
        )

        return self.result


class LinearFrequencyBinner:
    def __init__(
        self,
        sample_rate,
        fft_size,
        num_bars,
        min_freq,
        max_freq
    ):
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.num_bars = num_bars
        self.min_freq = min_freq
        self.max_freq = max_freq

        # Validate parameters
        if not (0 < min_freq < max_freq <= sample_rate / 2):
            raise ValueError("Invalid frequency range")

        if num_bars <= 0:
            raise ValueError("num_bars must be positive")

        # FFT frequency bins
        self.num_bins = fft_size // 2 + 1

        self.frequencies = (
            np.arange(self.num_bins) * sample_rate / fft_size
        )

        # Linear frequency boundaries
        self.edges = np.linspace(
            min_freq,
            max_freq,
            num_bars + 1
        )

        # Assign FFT bins to linear bars
        self.valid_bins = np.where(
            (self.frequencies >= min_freq) &
            (self.frequencies < max_freq)
        )[0]

        self.bar_indices = (
            np.searchsorted(
                self.edges,
                self.frequencies[self.valid_bins],
                side='right'
            ) - 1
        )

        # Detect bars containing FFT bins
        self.occupied = (
            np.bincount(
                self.bar_indices,
                minlength=num_bars
            ) > 0
        )

        # Linear interpolation points
        self.centres = (
            self.edges[:-1] + self.edges[1:]
        ) / 2

        self.right = np.searchsorted(
            self.frequencies,
            self.centres
        )

        self.right = np.clip(
            self.right,
            1,
            self.num_bins - 1
        )

        self.left = self.right - 1

        self.alpha = (
            (self.centres - self.frequencies[self.left]) /
            (
                self.frequencies[self.right] -
                self.frequencies[self.left]
            )
        )

        # Reusable output buffer
        self.result = np.empty(num_bars, dtype=np.float64)


    def get_frequencies(self):
        return self.centres.copy()


    def process(self, fft_magnitude):
        if len(fft_magnitude) != self.num_bins:
            raise ValueError(
                f"Expected {self.num_bins} FFT bins, "
                f"got {len(fft_magnitude)}"
            )

        # Reset output values
        self.result.fill(-np.inf)

        # MAX aggregation
        np.maximum.at(
            self.result,
            self.bar_indices,
            fft_magnitude[self.valid_bins]
        )

        # Interpolate empty bars
        empty = ~self.occupied

        self.result[empty] = (
            fft_magnitude[self.left[empty]] *
            (1 - self.alpha[empty]) +

            fft_magnitude[self.right[empty]] *
            self.alpha[empty]
        )

        return self.result


class LinearFrequencyBinnerFirst:
    def __init__(
        self,
        sample_rate,
        fft_size,
        num_bars,
        min_freq,
        max_freq
    ):
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.num_bars = num_bars
        self.min_freq = min_freq
        self.max_freq = max_freq

        # Validate parameters
        if not (0 < min_freq < max_freq <= sample_rate / 2):
            raise ValueError("Invalid frequency range")

        if num_bars <= 0:
            raise ValueError("num_bars must be positive")

        # FFT frequency bins
        self.num_bins = fft_size // 2 + 1

        self.frequencies = (
            np.arange(self.num_bins) * sample_rate / fft_size
        )

        # Linear frequency boundaries
        self.edges = np.linspace(
            min_freq,
            max_freq,
            num_bars + 1
        )

        # Assign FFT bins to linear bars
        self.valid_bins = np.where(
            (self.frequencies >= min_freq) &
            (self.frequencies < max_freq)
        )[0]

        self.bar_indices = (
            np.searchsorted(
                self.edges,
                self.frequencies[self.valid_bins],
                side='right'
            ) - 1
        )

        # Detect bars containing FFT bins
        self.occupied = (
            np.bincount(
                self.bar_indices,
                minlength=num_bars
            ) > 0
        )

        # Find first FFT bin for each bar
        self.first_bins = np.full(
            num_bars,
            self.num_bins,
            dtype=np.int64
        )

        np.minimum.at(
            self.first_bins,
            self.bar_indices,
            self.valid_bins
        )

        # Linear interpolation points
        self.centres = (
            self.edges[:-1] + self.edges[1:]
        ) / 2

        self.right = np.searchsorted(
            self.frequencies,
            self.centres
        )

        self.right = np.clip(
            self.right,
            1,
            self.num_bins - 1
        )

        self.left = self.right - 1

        self.alpha = (
            (self.centres - self.frequencies[self.left]) /
            (
                self.frequencies[self.right] -
                self.frequencies[self.left]
            )
        )

        # Reusable output buffer
        self.result = np.empty(num_bars, dtype=np.float64)


    def get_frequencies(self):
        return self.centres.copy()


    def process(self, fft_magnitude):
        if len(fft_magnitude) != self.num_bins:
            raise ValueError(
                f"Expected {self.num_bins} FFT bins, "
                f"got {len(fft_magnitude)}"
            )

        # First-bin selection
        self.result[self.occupied] = (
            fft_magnitude[self.first_bins[self.occupied]]
        )

        # Interpolate empty bars
        empty = ~self.occupied

        self.result[empty] = (
            fft_magnitude[self.left[empty]] *
            (1 - self.alpha[empty]) +

            fft_magnitude[self.right[empty]] *
            self.alpha[empty]
        )

        return self.result


class LinearFrequencyBinnerMean:
    def __init__(
        self,
        sample_rate,
        fft_size,
        num_bars,
        min_freq,
        max_freq
    ):
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.num_bars = num_bars
        self.min_freq = min_freq
        self.max_freq = max_freq

        # Validate parameters
        if not (0 < min_freq < max_freq <= sample_rate / 2):
            raise ValueError("Invalid frequency range")

        if num_bars <= 0:
            raise ValueError("num_bars must be positive")

        # FFT frequency bins
        self.num_bins = fft_size // 2 + 1

        self.frequencies = (
            np.arange(self.num_bins) * sample_rate / fft_size
        )

        # Linear frequency boundaries
        self.edges = np.linspace(
            min_freq,
            max_freq,
            num_bars + 1
        )

        # Assign FFT bins to linear bars
        self.valid_bins = np.where(
            (self.frequencies >= min_freq) &
            (self.frequencies < max_freq)
        )[0]

        self.bar_indices = (
            np.searchsorted(
                self.edges,
                self.frequencies[self.valid_bins],
                side='right'
            ) - 1
        )

        # Count FFT bins in each bar
        self.bin_counts = np.bincount(
            self.bar_indices,
            minlength=num_bars
        )

        # Detect occupied bars
        self.occupied = self.bin_counts > 0

        # Linear interpolation points
        self.centres = (
            self.edges[:-1] + self.edges[1:]
        ) / 2

        self.right = np.searchsorted(
            self.frequencies,
            self.centres
        )

        self.right = np.clip(
            self.right,
            1,
            self.num_bins - 1
        )

        self.left = self.right - 1

        self.alpha = (
            (self.centres - self.frequencies[self.left]) /
            (
                self.frequencies[self.right] -
                self.frequencies[self.left]
            )
        )

        # Reusable buffers
        self.result = np.empty(num_bars, dtype=np.float64)
        self.sums = np.zeros(num_bars, dtype=np.float64)

    def get_frequencies(self):
        return self.centres.copy()

    def process(self, fft_magnitude):
        if len(fft_magnitude) != self.num_bins:
            raise ValueError(
                f"Expected {self.num_bins} FFT bins, "
                f"got {len(fft_magnitude)}"
            )

        # Reset accumulation buffer
        self.sums.fill(0)

        # Sum magnitudes per bar
        np.add.at(
            self.sums,
            self.bar_indices,
            fft_magnitude[self.valid_bins]
        )

        # Calculate mean
        self.result[self.occupied] = (
            self.sums[self.occupied] /
            self.bin_counts[self.occupied]
        )

        # Interpolate empty bars
        empty = ~self.occupied

        self.result[empty] = (
            fft_magnitude[self.left[empty]] *
            (1 - self.alpha[empty]) +

            fft_magnitude[self.right[empty]] *
            self.alpha[empty]
        )

        return self.result


class Window:
    def __init__(self, win_type, n_fft):
        self.windows = {
            'rectangular': np.ones(n_fft),
            'hann': np.hanning(n_fft),
            'hamming': np.hamming(n_fft),
            'blackman': np.blackman(n_fft)
        }

        self.window_gains = {
            name: np.mean(window)
            for name, window in self.windows.items()
        }

        self.type = win_type


    def get_window(self):
        return self.windows[self.type]


    def get_cg(self):
        return self.window_gains[self.type]