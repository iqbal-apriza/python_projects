import numpy as np
import sys

import time
import threading
import argparse

from processing import audio_lib as al

if sys.platform == "win32":
    from capture import windows_capture as cp

elif sys.platform == "linux":
    from capture import linux_capture as cp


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

ATTACK = 0.1
RELEASE = 0.3


def render_terminal(val_l, val_r, mode, val_m=None, val_s=None):
    peak_l = " "
    peak_r = " "
    peak_m = " "
    peak_s = " "
    
    if mode == "decibel":
        bar_l = np.round(al.mapping(val_l, CUTOFF_DB, 0, 0, MAX_BAR)).astype(int)
        bar_r = np.round(al.mapping(val_r, CUTOFF_DB, 0, 0, MAX_BAR)).astype(int)

        if val_l >= 0:
            peak_l = "\033[31m#\033[0m"

        if val_r >= 0:
            peak_r = "\033[31m#\033[0m"

        if val_m is not None:
            bar_m = np.round(al.mapping(val_m, CUTOFF_DB, 0, 0, MAX_BAR)).astype(int)
            
            if val_m >= 0:
                peak_m = "\033[31m#\033[0m"


        if val_s is not None:
            bar_s = np.round(al.mapping(val_s, CUTOFF_DB, 0, 0, MAX_BAR)).astype(int)

            if val_s >= 0:
                peak_s = "\033[31m#\033[0m"

        sl, vl = ("-", abs(val_l)) if val_l < 0 else (" ", val_l)
        sr, vr = ("-", abs(val_r)) if val_r < 0 else (" ", val_r)

        unit = "dB"

    if mode == "linear":
        bar_l = np.round(al.mapping(val_l, 0, 1, 0, MAX_BAR)).astype(int)
        bar_r = np.round(al.mapping(val_r, 0, 1, 0, MAX_BAR)).astype(int)

        if val_l >= 1.0:
            peak_l = "\033[31m#\033[0m"

        if val_r >= 1.0:
            peak_r = "\033[31m#\033[0m"

        if val_m is not None:
            bar_m = np.round(al.mapping(val_m, 0, 1, 0, MAX_BAR)).astype(int)
            
            if val_m >= 1.0:
                peak_m = "\033[31m#\033[0m"


        if val_s is not None:
            bar_s = np.round(al.mapping(val_s, 0, 1, 0, MAX_BAR)).astype(int)

            if val_s >= 1.0:
                peak_s = "\033[31m#\033[0m"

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

    if val_m is not None:
        show_bar_m = BAR_CHAR * int(bar_m)
        print(
            f"M: {BAR_PLACE}{peak_m}\r"
            f"M: {show_bar_m}"
        )

    if val_s is not None:
        show_bar_s = BAR_CHAR * int(bar_s)
        print(
            f"S: {BAR_PLACE}{peak_s}\r"
            f"S: {show_bar_s}"
        )

    print("")


def get_mid_side(audio_l, audio_r):
    mid = (audio_l + audio_r) / 2
    side = (audio_l - audio_r) / 2

    return mid, side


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
    ap = argparse.ArgumentParser(description="Python program for capturing system audio and show it in VU")
    ap.add_argument("-m", type=str, default="decibel", help="Measuring mode. Available mode 'linear' and 'decibel'")
    ap.add_argument("--old-vu", action="store_true", help="Simulate classic analog vu meter pointer movement")
    ap.add_argument("--show-midside", action="store_true", help="Show mid-side meter")

    args = ap.parse_args()
    measure_mode = args.m

    audio = cp.AudioStream()
    filer_l = VUFilter(ATTACK, RELEASE)
    filer_r = VUFilter(ATTACK, RELEASE)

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

            if measure_mode == "decibel":
                out_l = 20 * np.log10(max_l)
                out_r = 20 * np.log10(max_r)

            elif measure_mode == "linear":
                out_l = max_l
                out_r = max_r

            if args.old_vu:
                out_l = filer_l.update(out_l)
                out_r = filer_r.update(out_r)

            render_terminal(out_l, out_r, measure_mode)

    except KeyboardInterrupt:
        print("\nRecording Stopped")

    finally:
        stop_event.set()
        audio.stop()


if __name__ == "__main__":
    main()