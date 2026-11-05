import subprocess
import numpy as np
import time
import argparse

import sounddevice as sd
import threading

import sys
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

ALPHA           = 0.0
MAX_BAR         = 70
CUTOFF_DB       = -60

BAR_CHAR        = "#"
BAR_PLACE       = "-" * MAX_BAR

CLEAR_SCREEN    = "\033[2J"
CURSOR_HOME     = "\033[H"
CLEAR_LINE      = "\033[K"
RESET_COLOR     = "\033[0m"
COLOR_GREEN     = "\033[32m"
COLOR_YELLOW    = "\033[33m"
COLOR_RED       = "\033[31m"

# MEASURE_MODE    = "linear"

def mapping(x, in_min, in_max, out_min, out_max):
    return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min


def rms(val):
    data_len = len(val)
    val_sqr = val ** 2

    return np.sqrt(np.sum(val_sqr) / data_len)


def render_terminal(val_l, val_r, mode):
    peak_l = " "
    peak_r = " "
    
    if mode == "decibel":
        bar_l = np.round(mapping(val_l, CUTOFF_DB, 0, 0, MAX_BAR)).astype(int)
        bar_r = np.round(mapping(val_r, CUTOFF_DB, 0, 0, MAX_BAR)).astype(int)

        if val_l >= 0:
            peak_l = "\033[31m#\033[0m"

        if val_r >= 0:
            peak_r = "\033[31m#\033[0m"

        sl, vl = ("-", abs(val_l)) if val_l < 0 else (" ", val_l)
        sr, vr = ("-", abs(val_r)) if val_r < 0 else (" ", val_r)

        unit = "dB"

    if mode == "linear":
        bar_l = np.round(mapping(val_l, 0, 1, 0, MAX_BAR)).astype(int)
        bar_r = np.round(mapping(val_r, 0, 1, 0, MAX_BAR)).astype(int)

        if val_l >= 1.0:
            peak_l = "\033[31m#\033[0m"

        if val_r >= 1.0:
            peak_r = "\033[31m#\033[0m"

        vl = val_l
        vr = val_r

        sl = sr = ''
        unit = ''

    show_bar_l = BAR_CHAR * int(bar_l)
    show_bar_r = BAR_CHAR * int(bar_r)

    print(
        f"{CURSOR_HOME}"
        f"Audio L\t\t: {sl}{vl:5.2f} {unit}{CLEAR_LINE}\n"
        f"Audio R\t\t: {sr}{vr:5.2f} {unit}{CLEAR_LINE}\n\n"
        f"L: {BAR_PLACE}{peak_l}\r"
        f"L: {show_bar_l}\n"
        f"R: {BAR_PLACE}{peak_r}\r"
        f"R: {show_bar_r}\n"
    )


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
            blocksize=512,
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


class VUFilter:
    def __init__(self, attack, release):
        self.attack = attack
        self.release = release

        self.prev_val = 0
        self.prev_t = time.time()


    def update(self, val):
        now = time.time()
        dt = now - self.prev_t
        self.prev_t = now

        tau = self.attack if val > self.prev_val else self.release
        alpha = 1.0 - np.exp(-dt / tau)

        out = self.prev_val + alpha * (val - self.prev_val)
        self.prev_val = out

        return out


def main():
    audio = AudioStream()
    stop_event = threading.Event()
    
    try:
        audio.start()
        print(CLEAR_SCREEN)

        while not stop_event.wait(0.033):
            max_l, max_r = audio.get_max()
            
            if max_l < 0.001:
                max_l = 0.001

            if max_r < 0.001:
                max_r = 0.001

            db_l = 20 * np.log10(max_l)
            db_r = 20 * np.log10(max_r)

            render_terminal(db_l, db_r, "decibel")

    except KeyboardInterrupt:
        print("\nRecording Stopped")

    finally:
        stop_event.set()
        audio.stop()


if __name__ == "__main__":
    main()
