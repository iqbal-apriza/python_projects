import sys
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets, QtGui

import sounddevice as sd
import threading

import numpy as np
import time

prev_l = prev_r = 0
max_ms = 0

def get_db(val, floor):
    return 20 * np.log10(max(val, floor))


def get_freq(sample, fs, window, cg, n_fft=2048):
    N = len(sample)

    sample_windowed = sample * window

    jw = np.fft.rfft(sample_windowed, n=n_fft)

    magnitude = np.abs(jw) / (N * cg)
    magnitude[1:-1] *= 2

    freq = np.fft.rfftfreq(n_fft, d=1/fs)

    return freq, magnitude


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


class AudioStream:
    def __init__(self, device=None):
        self.device = device
        self.max_l = 0
        self.max_r = 0

        self.buff = None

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


class MeterScale(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.ticks = [-60, -54, -48, -42, -36, -30, -24, -18, -12, -6, 0]

        self.setFixedHeight(25)

    def paintEvent(self, event):

        painter = QtGui.QPainter(self)

        painter.setRenderHint(
            QtGui.QPainter.RenderHint.Antialiasing
        )

        width = self.width()

        for db in self.ticks:

            # Convert dB to horizontal position
            x = (db + 60) / 60 * width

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

            painter.drawText(
                QtCore.QRectF(x - 15, 7, 30, 15),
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

        # ==========================
        # Main Window
        # ==========================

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

        # ==========================
        # Header
        # ==========================

        header = QtWidgets.QLabel("AUDIO MONITOR")

        header.setStyleSheet("""
            font-size: 18px;
            font-weight: bold;
            padding: 5px;
        """)

        main_layout.addWidget(header)

        # ==========================
        # Graphics Layout
        # ==========================

        self.graphics = pg.GraphicsLayoutWidget()

        self.graphics.setBackground("#17232c")

        main_layout.addWidget(self.graphics, stretch=1)

        # ==========================
        # Waveform Left
        # ==========================

        self.plot_l = self.graphics.addPlot(
            row=0,
            col=0,
            title="Waveform - Left"
        )

        self.plot_l.setLabel("left", "Amplitude")
        self.plot_l.setLabel("bottom", "Time", units="s")
        self.plot_l.setYRange(-1, 1)
        self.plot_l.showGrid(x=True, y=True, alpha=0.25)

        self.curve_l = self.plot_l.plot(
            pen=pg.mkPen("#22d3ee", width=1.5)
        )


        # ==========================
        # Waveform Right
        # ==========================

        self.plot_r = self.graphics.addPlot(
            row=0,
            col=1,
            title="Waveform - Right"
        )

        self.plot_r.setLabel("left", "Amplitude")
        self.plot_r.setLabel("bottom", "Time", units="s")
        self.plot_r.setYRange(-1, 1)
        self.plot_r.showGrid(x=True, y=True, alpha=0.25)

        self.curve_r = self.plot_r.plot(
            pen=pg.mkPen("#facc15", width=1.5)
        )


        # ==========================
        # Frequency Spectrum
        # ==========================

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
            (np.log10(16000), "16k"),
            (np.log10(20000), "20k")
        ]
    
        minor_tick = generate_minor_ticks(major_tick)

        self.plot_s = self.graphics.addPlot(
            row=1,
            col=0,
            colspan=2,
            title="Frequency Spectrum"
        )

        self.plot_s.setLabel("left", "Magnitude", units="dBFS")
        self.plot_s.setLabel("bottom", "Frequency", units="Hz")

        self.plot_s.setLogMode(x=True, y=False)

        self.plot_s.setXRange(np.log10(20), np.log10(20000), padding=0)
        self.plot_s.setYRange(-100, 0)

        self.plot_s.showGrid(
            x=True,
            y=True,
            alpha=0.25
        )

        self.plot_s.setMouseEnabled(x=False, y=False)

        x_axis = self.plot_s.getAxis("bottom")
        x_axis.setTicks([major_tick, minor_tick])

        self.curve_sl = self.plot_s.plot(
            pen=pg.mkPen("#22d3ee", width=1.5)
        )

        self.curve_sr = self.plot_s.plot(
            pen=pg.mkPen("#facc15", width=1.5)
        )

        # ==========================
        # Level Meter
        # ==========================

        level_container = QtWidgets.QWidget()

        level_layout = QtWidgets.QHBoxLayout(level_container)

        level_layout.setContentsMargins(5, 10, 5, 5)
        level_layout.setSpacing(15)

        # Left Level
        self.level_l, self.bar_l = self.create_level_meter(
            "Left Channel",
            "#22d3ee"
        )

        # Right Level
        self.level_r, self.bar_r = self.create_level_meter(
            "Right Channel",
            "#facc15"
        )

        level_layout.addWidget(self.level_l)
        level_layout.addWidget(self.level_r)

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


    def create_level_meter(self, name, color):
        widget = QtWidgets.QWidget()

        layout = QtWidgets.QVBoxLayout(widget)

        label = QtWidgets.QLabel(name)

        value = QtWidgets.QLabel("dBFS")
        value.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        meter = QtWidgets.QProgressBar()
        # meter = AudioLevelBar()

        meter.setRange(0, 100)
        meter.setValue(0)
        meter.setTextVisible(False)
        meter.setFixedHeight(18)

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
        scale = MeterScale()

        layout.addWidget(label)
        layout.addWidget(meter)
        layout.addWidget(scale)
        layout.addWidget(value)

        return widget, meter


    def run(self):
        return self.app.exec()


    def update_waveform(self, audio_l, audio_r):
        self.curve_l.setData(audio_l)
        self.curve_r.setData(audio_r)


    def update_spectrum(self, freq_l, audio_l, freq_r, audio_r):
        self.curve_sl.setData(freq_l, audio_l)
        self.curve_sr.setData(freq_r, audio_r)


    def update_bar(self, peak_l, peak_r):
        db_l = get_db(peak_l, 1e-3)
        db_r = get_db(peak_r, 1e-3)

        val_l = mapping(db_l, -60, 0, 100, 0)
        val_r = mapping(db_r, -60, 0, 100, 0)

        val_l = int(round(val_l))
        val_r = int(round(val_r))

        self.bar_l.setValue(val_l)
        self.bar_r.setValue(val_r)


def main():
    pg.setConfigOptions(antialias=False)

    fs = 44100
    n = 2048

    audio = AudioStream()
    monitor = AudioMonitor()

    audio.start(n)

    WINDOWS = {
        'rectangular': np.ones(n),
        'hann': np.hanning(n),
        'hamming': np.hamming(n),
        'blackman': np.blackman(n)
    }

    # Precalculate coherent gain
    WINDOW_GAINS = {
        name: np.mean(window)
        for name, window in WINDOWS.items()
    }

    def update_plot():
        global prev_l, prev_r, max_ms

        win = WINDOWS['blackman']
        cg = WINDOW_GAINS['blackman']

        max_l, max_r = audio.get_max()

        if max_l == 0 and prev_l != 0:
            max_l = prev_l
            prev_l = 0
        else:
            prev_l = max_l

        if max_r == 0 and prev_r != 0:
            max_r = prev_r
            prev_r = 0
        else:
            prev_r = max_r

        monitor.update_bar(max_l, max_r)

        audio_buff = audio.get_buffer()

        if audio_buff is not None:
            left = audio_buff[:, 0]
            right = audio_buff[:, 1]

            freq_l, mag_l = get_freq(left, fs, win, cg, n_fft=4096)
            freq_r, mag_r = get_freq(right, fs, win, cg, n_fft=4096)

            mag_l = get_pink_compensated_db(freq_l, mag_l, floor=-100)
            mag_r = get_pink_compensated_db(freq_r, mag_r, floor=-100)

            monitor.update_waveform(left, right)
            monitor.update_spectrum(freq_l, mag_l, freq_r, mag_r)
        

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
