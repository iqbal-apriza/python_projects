import sys
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

import sounddevice as sd
import threading

import numpy as np
import time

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


def main():
    audio = AudioStream()
    fs = 44100
    n = 1024
    audio.start()

    app = QtWidgets.QApplication(sys.argv)
    pg.setConfigOptions(antialias=False)

    win = pg.GraphicsLayoutWidget(show=True)
    win.setWindowTitle("Audio Waveform Monitor")
    win.resize(1000, 600)

    plot_l = win.addPlot(title="Left Channel")
    plot_l.setLabel("left", "Amplitude")
    plot_l.setLabel("bottom", "Time", units="s")
    plot_l.setYRange(-1, 1)

    win.nextRow()

    plot_r = win.addPlot(title="Right Channel")
    plot_r.setLabel("left", "Amplitude")
    plot_r.setLabel("bottom", "Time", units="s")
    plot_r.setYRange(-1, 1)

    x = np.arange(n, dtype=np.float32) / fs

    curve_l = plot_l.plot(pen="c")
    curve_r = plot_r.plot(pen="y")

    def update_plot():
        audio_data = audio.get_buffer()

        left = audio_data[:, 0]
        right = audio_data[:, 1]

        curve_l.setData(x, left)
        curve_r.setData(x, right)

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