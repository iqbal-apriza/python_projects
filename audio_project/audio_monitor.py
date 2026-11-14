import sys
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets, QtGui

import numpy as np

from processing import audio_lib as al
from processing import fourier as ft
from capture import linux_capture as cp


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

        scale = MeterScale(left_offset=25, min_db=al.INT16_FLOOR_DB)

        level_layout.addWidget(self.level_l)
        level_layout.addWidget(self.level_r)
        # level_layout.addWidget(self.level_m)
        # level_layout.addWidget(self.level_s)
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
        self.curve_sl.setData(freq, audio_l)
        self.curve_sr.setData(freq, audio_r)


    def update_bar(self, peak_l, peak_r):
        db_l = al.get_db(peak_l, al.INT16_FLOOR)
        db_r = al.get_db(peak_r, al.INT16_FLOOR)

        val_l = al.mapping(db_l, al.INT16_FLOOR_DB, 0, 1000, 0)
        val_r = al.mapping(db_r, al.INT16_FLOOR_DB, 0, 1000, 0)

        val_l = int(round(val_l))
        val_r = int(round(val_r))

        val_l = np.clip(val_l, 0, 1000)
        val_r = np.clip(val_r, 0, 1000)

        self.bar_l.setValue(val_l)
        self.bar_r.setValue(val_r)


    def update_mid_side(self, mid, side):
        db_m = al.get_db(mid, al.INT16_FLOOR)
        db_s = al.get_db(side, al.INT16_FLOOR)

        val_m = al.mapping(db_m, al.INT16_FLOOR_DB, 0, 1000, 0)
        val_s = al.mapping(db_s, al.INT16_FLOOR_DB, 0, 1000, 0)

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

    pink_compensate = ft.get_pink_compensated(freq)

    audio = cp.AudioStream(n_buff=n_fft)
    monitor = AudioMonitor()
    window = ft.Window("rectangular", n_fft=n_fft)

    audio.start()

    def update_plot():
        audio_buff = audio.get_buffer()

        if audio_buff is None:
            return

        win = window.get_window()
        cg = window.get_cg()

        left = audio_buff[0]
        right = audio_buff[1]
        max_l, max_r = audio.get_max()

        mag_l = ft.get_fft(left, win, cg, n_fft=n_fft)
        mag_r = ft.get_fft(right, win, cg, n_fft=n_fft)

        mag_l = al.get_db(mag_l, 1e-10)
        mag_r = al.get_db(mag_r, 1e-10)

        mag_l = ft.compensate_pink(mag_l, pink_compensate, floor=-100)
        mag_r = ft.compensate_pink(mag_r, pink_compensate, floor=-100)

        monitor.update_waveform(t_wave, left[-n_wave:][::-1], right[-n_wave:][::-1])
        monitor.update_spectrum(freq, mag_l, mag_r)
        monitor.update_bar(max_l, max_r)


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