import sys
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

import sounddevice as sd
import threading

import numpy as np
import time

N_SAMPLE = 1024
N_FFT = 2048
FS = 44100

class AudioStream:
    def __init__(self, device=None):
        self.device = device
        self.max_l = 0
        self.max_r = 0

        self.buff = None

        self.lock = threading.Lock()


    def start(self):
        self.stream = sd.InputStream(
            samplerate=44100,
            channels=2,
            dtype='float32',
            blocksize=1024,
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

            self.buff = indata


    def get_max(self):
        temp_l = temp_r = None

        with self.lock:
            temp_l = self.max_l
            temp_r = self.max_r

            self.max_l = 0
            self.max_r = 0

        return temp_l, temp_r


    def get_buffer(self):
        temp = None
        with self.lock:
            temp = self.buff

        return temp


def get_freq(sample, fs, window, cg, n_fft=2048):
    N = len(sample)

    sample_windowed = sample * window

    jw = np.fft.rfft(sample_windowed, n=n_fft)

    magnitude = np.abs(jw) / (N * cg)
    magnitude[1:-1] *= 2

    freq = np.fft.rfftfreq(n_fft, d=1/fs)

    return freq, magnitude


def get_db(val, floor):
    return 20 * np.log10(np.maximum(val, floor))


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


def logarithmic_binning(freq, mag, num_bars=100):
    # Generate logarithmic bin boundaries
    edges = np.geomspace(
        20,
        20000,
        num_bars + 1
    )

    # Calculate magnitude for each bin
    mag_new = np.zeros(num_bars)

    for i in range(num_bars):

        mask = (freq >= edges[i]) & (freq < edges[i + 1])

        if np.any(mask):
            mag_new[i] = np.max(mag[mask])

    # Calculate centre frequency for each bar
    freq_new = np.sqrt(edges[:-1] * edges[1:])

    return freq_new, mag_new, edges


def pink_noise_compensation(freq, magnitude_db, ref_freq=1000):
    compensation = np.zeros_like(freq)

    valid = freq > 0

    compensation[valid] = 10 * np.log10(
        freq[valid] / ref_freq
    )

    return magnitude_db + compensation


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


class LogAxis(pg.AxisItem):
    def tickValues(self, minVal, maxVal, size):
        ticks = []

        min_exp = int(np.floor(np.log10(max(minVal, 1))))
        max_exp = int(np.ceil(np.log10(maxVal)))

        for exp in range(min_exp, max_exp + 1):
            major = 10 ** exp
            ticks.append((major, [major]))

        return ticks

    def tickStrings(self, values, scale, spacing):
        return [f"{v:g}" for v in values]


def main():
    audio = AudioStream()
    audio.start()

    WINDOWS = {
        'rectangular': np.ones(N_SAMPLE),
        'hann': np.hanning(N_SAMPLE),
        'hamming': np.hamming(N_SAMPLE),
        'blackman': np.blackman(N_SAMPLE)
    }

    # Precalculate coherent gain
    WINDOW_GAINS = {
        name: np.mean(window)
        for name, window in WINDOWS.items()
    }

    app = QtWidgets.QApplication(sys.argv)
    pg.setConfigOptions(antialias=False)

    win = pg.GraphicsLayoutWidget(show=True)
    win.setWindowTitle("Audio Spectrum Monitor")
    win.resize(1000, 600)

    major_tick = [
        (np.log10(20), "20"),
        (np.log10(50), "50"),
        (np.log10(100), "100"),
        (np.log10(300), "300"),
        (np.log10(500), "500"),
        (np.log10(1000), "1k"),
        (np.log10(3000), "3k"),
        (np.log10(5000), "5k"),
        (np.log10(10000), "10k"),
        (np.log10(20000), "20k")
    ]

    minor_tick = generate_minor_ticks(major_tick)


    plot_l = win.addPlot(title="Left Channel")
    plot_l.setLogMode(x=True, y=False)
    plot_l.setLabel("left", "Amplitude")
    plot_l.setLabel("bottom", "Freq", units="Hz")
    plot_l.setXRange(np.log10(20), np.log10(20000))
    plot_l.setYRange(20 * np.log10(3e-5), 0)
    plot_l.showGrid(x=True, y=True, alpha=0.4)

    x_axis = plot_l.getAxis("bottom")
    x_axis.setTicks([major_tick, minor_tick])

    win.nextRow()

    plot_r = win.addPlot(title="Right Channel")
    plot_r.setLogMode(x=True, y=False)
    plot_r.setLabel("left", "Amplitude")
    plot_r.setLabel("bottom", "Freq", units="Hz")
    plot_r.setXRange(np.log10(20), np.log10(20000))
    plot_r.setYRange(20 * np.log10(3e-5), 0)
    plot_r.showGrid(x=True, y=True, alpha=0.4)

    x_axis = plot_r.getAxis("bottom")
    x_axis.setTicks([major_tick, minor_tick])

    curve_l = plot_l.plot(pen="c")
    curve_r = plot_r.plot(pen="y")

    def update_plot():
        audio_data = audio.get_buffer()

        if audio_data is not None:
            window = WINDOWS['rectangular']
            cg = WINDOW_GAINS['rectangular']

            freq_l, mag_l = get_freq(audio_data[:, 0], FS, window, cg)
            freq_r, mag_r = get_freq(audio_data[:, 1], FS, window, cg)

            # mag_l = get_db(mag_l, 3e-5)
            # mag_r = get_db(mag_r, 3e-5)

            mag_l = get_pink_compensated_db(freq_l, mag_l, floor=-90)
            mag_r = get_pink_compensated_db(freq_r, mag_r, floor=-90)

            curve_l.setData(freq_l, mag_l)
            curve_r.setData(freq_r, mag_r)

    timer = QtCore.QTimer()
    timer.timeout.connect(update_plot)
    timer.start(30)
        

    try:
        app.exec()

    finally:
        timer.stop()
        audio.stop()


if __name__ == "__main__":
    main()