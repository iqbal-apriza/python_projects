import sys
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets, QtGui

import sounddevice as sd
import threading

import numpy as np
import time

INT16_MIN       = -32768
INT16_MAX       = 32767

INT16_FLOOR     = 1 / np.abs(INT16_MIN)
INT16_FLOOR_DB  = 20 * np.log10(INT16_FLOOR)


def get_db(val, floor):
    return 20 * np.log10(np.maximum(val, floor))


def get_freq(sample, fs, window, cg, n_fft=2048):
    N = len(sample)

    sample_windowed = sample * window

    jw = np.fft.rfft(sample_windowed, n=n_fft)

    magnitude = np.abs(jw) / (N * cg)
    magnitude[1:-1] *= 2

    freq = np.fft.rfftfreq(n_fft, d=1/fs)

    return freq, magnitude


def get_fft(sample, fs, window, cg, n_fft=2048):
    N = len(sample)

    sample_windowed = sample * window
    jw = np.fft.rfft(sample_windowed, n=n_fft)

    magnitude = np.abs(jw) / (N * cg)
    magnitude[1:-1] *= 2

    return magnitude


def get_pink_compensated_db(freq, magnitude, ref_freq=1000, floor=-60):
    # Calculate magnitude in dB
    magnitude_db = 20 * np.log10(np.maximum(magnitude, 1e-10))

    # Calculate pink noise compensation
    compensation = np.zeros_like(freq)

    valid = freq > 0

    compensation[valid] = 10 * np.log10(
        freq[valid] / ref_freq
    )

    # Apply compensation
    compensated_db = magnitude_db + compensation

    # Apply floor after compensation
    compensated_db = np.maximum(compensated_db, floor)

    return compensated_db


def get_pink_compensated(freq, ref_freq=1000):
    compensation = np.zeros_like(freq)
    valid = freq > 0
    compensation[valid] = 10 * np.log10(freq[valid] / ref_freq)

    return compensation


def compensate_pink(magnitude_db, compensation_coeff, floor=-60):
    compensated = magnitude_db + compensation_coeff
    return np.maximum(compensated, floor)


def mapping(x, in_min, in_max, out_min, out_max):
    return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min


def generate_minor_ticks(major_ticks, divisions=10):
    minor_ticks = []

    major_positions = [tick[0] for tick in major_ticks]

    for i in range(len(major_positions) - 1):
        start = major_positions[i]
        end = major_positions[i + 1]

        minor_positions = np.linspace(
            start, end, divisions + 1
        )[1:-1]

        for pos in minor_positions:
            minor_ticks.append((pos, ""))

    return minor_ticks


def get_mid_side(audio_l, audio_r):
    if len(audio_l) != len(audio_r):
        raise ValueError("Both audio must have same length")

    mid = (audio_l + audio_r) / 2
    side = (audio_l - audio_r) / 2

    return mid, side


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


class AudioStream:
    def __init__(self, device=None, n_buff=4096):
        self.device = device
        self.max_l = 0
        self.max_r = 0

        # self.buff = None
        self.buff_l = CircularBuffer(n_buff)
        self.buff_r = CircularBuffer(n_buff)

        self.lock = threading.Lock()


    def start(self, buffsize=None):
        self.stream = sd.InputStream(
            samplerate=44100,
            channels=2,
            dtype='float32',
            blocksize=buffsize,
            callback=self.audio_callback
        )

        self.stream.start()


    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None


    def audio_callback(self, indata, frames, time, status):
        if status:
            self.status = status

        peaks = np.max(np.abs(indata), axis=0)

        with self.lock:
            self.max_l = max(self.max_l, peaks[0])
            self.max_r = max(self.max_r, peaks[1])

            # self.buff = indata
            self.buff_l.append(indata[:, 0])
            self.buff_r.append(indata[:, 1])


    def get_max(self):
        temp_l = temp_r = None

        with self.lock:
            temp_l = self.max_l
            temp_r = self.max_r

            self.max_l = 0
            self.max_r = 0

        return temp_l, temp_r


    def get_buffer(self):
        temp_l = temp_r = None
        with self.lock:
            temp_l = self.buff_l.get()
            temp_r = self.buff_r.get()

        return temp_l, temp_r


class MeterScale(QtWidgets.QWidget):
    def __init__(self, min_db=-60, max_db=0, left_offset=25, parent=None):
        super().__init__(parent)

        self.ticks = [-90, -84, -78, -72, -66,
                      -60, -54, -48, -42, -36,
                      -30, -24, -18, -12, -6, 0]

        self.min_db = min_db
        self.max_db = max_db
        self.left_offset = left_offset

        self.setFixedHeight(25)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)

        painter.setRenderHint(
            QtGui.QPainter.RenderHint.Antialiasing
        )

        width = self.width() - self.left_offset

        for db in self.ticks:

            # Convert dB to horizontal position
            # x = self.left_offset + (db + 60) / 60 * width
            x = self.left_offset + ((db - self.min_db) / (self.max_db - self.min_db)) * width

            # Draw tick
            painter.setPen(QtGui.QPen(
                QtGui.QColor("#9ca3af"), 1
            ))

            painter.drawLine(
                int(x), 0,
                int(x), 5
            )

            # Draw label
            painter.setPen(QtGui.QColor("#d1d5db"))

            if db == self.max_db:
                # Align text to the right
                rect = QtCore.QRectF(x - 20, 7, 30, 15)

            else:
                # Centre alignment
                rect = QtCore.QRectF(x - 15, 7, 30, 15)

            painter.drawText(
                rect,
                QtCore.Qt.AlignmentFlag.AlignCenter,
                str(db)
            )

        painter.end()


class AudioLevelBar(QtWidgets.QProgressBar):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setRange(0, 100)
        self.setValue(0)
        self.setTextVisible(False)
        self.setFixedHeight(18)

        self.setStyleSheet("""
            QProgressBar {
                background-color: #40515c;
                border: none;
                border-radius: 4px;
            }

            QProgressBar::chunk {
                background-color: transparent;
            }
        """)


    def paintEvent(self, event):
        painter = QtGui.QPainter(self)

        painter.setRenderHint(
            QtGui.QPainter.RenderHint.Antialiasing
        )

        rect = self.rect()

        width = rect.width()
        height = rect.height()

        radius = 4

        # Background
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor("#40515c"))

        painter.drawRoundedRect(
            rect, radius, radius
        )

        # Progress width
        progress_width = width * self.value() / 100

        # Colour zones
        zones = [
            (0.0, 0.9, "#009434", "#facc15"),
            (0.9, 0.95, "#facc15", "#ef4444"),
            (0.95, 1.0, "#ef4444", "#ff0000")
        ]

        painter.save()

        painter.setClipRect(
            0, 0, int(progress_width), height
        )

        for start, end, color_start, color_end in zones:

            x1 = width * start
            x2 = width * end

            gradient = QtGui.QLinearGradient(
                x1, 0,
                x2, 0
            )

            gradient.setColorAt(
                0, QtGui.QColor(color_start)
            )

            gradient.setColorAt(
                1, QtGui.QColor(color_end)
            )

            painter.setBrush(gradient)

            painter.drawRect(
                int(x1), 0,
                int(x2 - x1) + 1, height
            )

        painter.restore()

        painter.end()


class AudioMonitor:
    def __init__(self):

        # ----- Main Window -----
        self.app = QtWidgets.QApplication(sys.argv)

        self.win = QtWidgets.QMainWindow()
        self.win.setWindowTitle("Audio Monitor")
        self.win.resize(1100, 800)

        # Central Widget
        central = QtWidgets.QWidget()
        self.win.setCentralWidget(central)

        main_layout = QtWidgets.QVBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        # ----- Header -----
        header = QtWidgets.QLabel("AUDIO MONITOR")

        header.setStyleSheet("""
            font-size: 18px;
            font-weight: bold;
            padding: 5px;
        """)

        main_layout.addWidget(header)

        # ----- Graphics Layout -----
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("#17232c")
        self.graphics.setViewportUpdateMode(
            QtWidgets.QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate
        )

        main_layout.addWidget(self.graphics, stretch=1)

        # ----- Waveform Left -----
        self.plot_l = self.graphics.addPlot(
            row=0,
            col=0,
            title="Waveform - Left"
        )

        self.plot_l.setLabel("left", "Amplitude")
        self.plot_l.setLabel("bottom", "Time", units="s")
        self.plot_l.setXRange(0, 0.015, padding=0)
        self.plot_l.setYRange(-1, 1)
        self.plot_l.showGrid(x=True, y=True, alpha=0.25)
        self.plot_l.setMouseEnabled(x=False, y=False)

        self.curve_l = self.plot_l.plot(
            pen=pg.mkPen("#22d3ee", width=1),
            clipToView=True
        )


        # ----- Waveform Right -----
        self.plot_r = self.graphics.addPlot(
            row=0,
            col=1,
            title="Waveform - Right"
        )

        self.plot_r.setLabel("left", "Amplitude")
        self.plot_r.setLabel("bottom", "Time", units="s")
        self.plot_r.setXRange(0, 0.015, padding=0)
        self.plot_r.setYRange(-1, 1)
        self.plot_r.showGrid(x=True, y=True, alpha=0.25)
        self.plot_r.setMouseEnabled(x=False, y=False)


        self.curve_r = self.plot_r.plot(
            pen=pg.mkPen("#facc15", width=1),
            clipToView=True
        )


        # ----- Frequency Spectrum -----
        major_tick = [
            (np.log10(20), "20"),
            (np.log10(30), "30"),
            (np.log10(50), "50"),
            (np.log10(100), "100"),
            (np.log10(200), "200"),
            (np.log10(300), "300"),
            (np.log10(500), "500"),
            (np.log10(1000), "1k"),
            (np.log10(2000), "2k"),
            (np.log10(3000), "3k"),
            (np.log10(5000), "5k"),
            (np.log10(7000), "7k"),
            (np.log10(10000), "10k"),
            (np.log10(16000), "16k"),
            (np.log10(20000), "20k")
        ]
    
        minor_tick = generate_minor_ticks(major_tick)

        self.plot_sl = self.graphics.addPlot(
            row=1,
            col=0,
            title="Frequency - Left"
        )

        self.plot_sl.setLabel("left", "Magnitude", units="dBFS")
        self.plot_sl.setLabel("bottom", "Frequency", units="Hz")
        self.plot_sl.setLogMode(x=True, y=False)
        self.plot_sl.setXRange(np.log10(20), np.log10(20000), padding=0)
        self.plot_sl.setYRange(-100, 0)
        self.plot_sl.showGrid(x=True, y=True, alpha=0.25)
        self.plot_sl.setMouseEnabled(x=False, y=False)
        
        x_axis = self.plot_sl.getAxis("bottom")
        x_axis.setTicks([major_tick, minor_tick])

        self.curve_sl = self.plot_sl.plot(
            pen=pg.mkPen("#22d3ee", width=1),
            clipToView=True,
            skipFiniteCheck=True,
            fillLevel=-100
        )

        self.plot_sr = self.graphics.addPlot(
            row=1,
            col=1,
            title="Frequency - Right"
        )

        self.plot_sr.setLabel("left", "Magnitude", units="dBFS")
        self.plot_sr.setLabel("bottom", "Frequency", units="Hz")
        self.plot_sr.setLogMode(x=True, y=False)
        self.plot_sr.setXRange(np.log10(20), np.log10(20000), padding=0)
        self.plot_sr.setYRange(-100, 0)
        self.plot_sr.showGrid(x=True, y=True, alpha=0.25)
        self.plot_sr.setMouseEnabled(x=False, y=False)
        
        x_axis = self.plot_sr.getAxis("bottom")
        x_axis.setTicks([major_tick, minor_tick])

        self.curve_sr = self.plot_sr.plot(
            pen=pg.mkPen("#facc15", width=1),
            clipToView=True,
            skipFiniteCheck=True
        )

        # ----- Level Meter -----
        level_container = QtWidgets.QWidget()
        # level_layout = QtWidgets.QHBoxLayout(level_container)
        level_layout = QtWidgets.QVBoxLayout(level_container)

        level_layout.setContentsMargins(5, 10, 5, 5)
        level_layout.setSpacing(8)

        # Left Level
        self.level_l, self.bar_l = self.create_level_meter("L")

        # Right Level
        self.level_r, self.bar_r = self.create_level_meter("R")

        # Mid Level
        self.level_m, self.bar_m = self.create_level_meter("M")

        # Side Level
        self.level_s, self.bar_s = self.create_level_meter("S")

        scale = MeterScale(left_offset=25, min_db=INT16_FLOOR_DB)

        level_layout.addWidget(self.level_l)
        level_layout.addWidget(self.level_r)
        level_layout.addWidget(self.level_m)
        level_layout.addWidget(self.level_s)
        level_layout.addWidget(scale)

        main_layout.addWidget(level_container)

        self.status = QtWidgets.QLabel(
            "Sample Rate: 44.1 kHz | Stereo | FFT: 1024"
        )

        self.status.setStyleSheet("""
            padding: 5px;
            color: gray;
        """)

        main_layout.addWidget(self.status)

        self.win.show()


    def create_level_meter(self, name, show_tick=False):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(widget)

        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        label = QtWidgets.QLabel(name)
        label.setFixedWidth(15)
        label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        meter = QtWidgets.QProgressBar()

        meter.setRange(0, 1000)
        meter.setValue(1000)
        meter.setTextVisible(False)
        meter.setFixedHeight(18)

        meter.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed
        )

        # Reverse direction
        meter.setInvertedAppearance(True)

        meter.setStyleSheet("""
            QProgressBar {
                background: qlineargradient(
                    x1: 0, y1: 0,
                    x2: 1, y2: 0,

                    stop: 0.0 #008000,
                    stop: 0.5 #008000,
                    stop: 0.9 #ffff00,
                    stop: 1.0 #ff0000
                );

                border: none;
            }

            QProgressBar::chunk {
                background-color: #40515c;
                border: none;
            }
        """)

        # Tick scale
        layout.addWidget(label)
        layout.addWidget(meter, 1)

        if show_tick:
            scale = MeterScale()
            value = QtWidgets.QLabel("dBFS")
            value.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

            layout.addWidget(scale)
            layout.addWidget(value)

        return widget, meter


    def run(self):
        return self.app.exec()


    def update_waveform(self, tm, audio_l, audio_r):
        self.curve_l.setData(tm, audio_l, skipFiniteCheck=True)
        self.curve_r.setData(tm, audio_r, skipFiniteCheck=True)


    def update_spectrum(self, freq, audio_l, audio_r):
        # self.curve_sl.setData(freq_l, audio_l)
        # self.curve_sr.setData(freq_r, audio_r)

        self.curve_sl.setData(freq, audio_l)
        self.curve_sr.setData(freq, audio_r)


    def update_bar(self, peak_l, peak_r):
        db_l = get_db(peak_l, INT16_FLOOR)
        db_r = get_db(peak_r, INT16_FLOOR)

        val_l = mapping(db_l, INT16_FLOOR_DB, 0, 1000, 0)
        val_r = mapping(db_r, INT16_FLOOR_DB, 0, 1000, 0)

        val_l = int(round(val_l))
        val_r = int(round(val_r))

        val_l = np.clip(val_l, 0, 1000)
        val_r = np.clip(val_r, 0, 1000)

        self.bar_l.setValue(val_l)
        self.bar_r.setValue(val_r)


    def update_mid_side(self, mid, side):
        db_m = get_db(mid, INT16_FLOOR)
        db_s = get_db(side, INT16_FLOOR)

        val_m = mapping(db_m, INT16_FLOOR_DB, 0, 1000, 0)
        val_s = mapping(db_s, INT16_FLOOR_DB, 0, 1000, 0)

        val_m = int(round(val_m))
        val_s = int(round(val_s))

        val_m = np.clip(val_m, 0, 1000)
        val_s = np.clip(val_s, 0, 1000)

        self.bar_m.setValue(val_m)
        self.bar_s.setValue(val_s)


def main():
    pg.setConfigOptions(antialias=False)

    fs = 44100
    n_fft = 8192
    n_wave = 662

    t_wave = np.arange(n_wave) / fs
    freq = np.fft.rfftfreq(n=n_fft, d=1/fs)

    pink_compensated = get_pink_compensated(freq)

    audio = AudioStream(n_buff=n_fft)
    monitor = AudioMonitor()
    binner = LogFrequencyBinner(fs, n_fft, 128, 20, 20000)
    f_plot = binner.get_frequencies()

    audio.start()

    WINDOWS = {
        'rectangular': np.ones(n_fft),
        'hann': np.hanning(n_fft),
        'hamming': np.hamming(n_fft),
        'blackman': np.blackman(n_fft)
    }

    # Precalculate coherent gain
    WINDOW_GAINS = {
        name: np.mean(window)
        for name, window in WINDOWS.items()
    }

    def update_plot():
        audio_buff = audio.get_buffer()

        if audio_buff is None:
            return

        win = WINDOWS['rectangular']
        cg = WINDOW_GAINS['rectangular']

        left = audio_buff[0]
        right = audio_buff[1]
        max_l, max_r = audio.get_max()
        mid, side = get_mid_side(left[-1024:], right[-1024:])

        mid = np.max(mid)
        side = np.max(side)

        mag_l = get_fft(left, fs, win, cg, n_fft=n_fft)
        mag_r = get_fft(right, fs, win, cg, n_fft=n_fft)

        mag_l = get_db(mag_l, 1e-10)
        mag_r = get_db(mag_r, 1e-10)

        mag_l = compensate_pink(mag_l, pink_compensated, floor=-100)
        mag_r = compensate_pink(mag_r, pink_compensated, floor=-100)

        # spectrum_l = binner.process(mag_l).copy()
        # spectrum_r = binner.process(mag_r).copy()

        monitor.update_waveform(t_wave, left[-n_wave:][::-1], right[-n_wave:][::-1])
        monitor.update_spectrum(freq, mag_l, mag_r)
        monitor.update_bar(max_l, max_r)
        monitor.update_mid_side(mid, side)
        

    timer = QtCore.QTimer()
    timer.timeout.connect(update_plot)
    timer.start(41)

    try:
        sys.exit(monitor.run())

    finally:
        timer.stop()
        audio.stop()


if __name__ == "__main__":
    main()
