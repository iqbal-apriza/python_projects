import cv2
import numpy as np
import time
import sys

import argparse

from processing import audio_lib as al
from processing import fourier as ft

if sys.platform == "win32":
    from capture import windows_capture as cp

elif sys.platform == "linux":
    from capture import linux_capture as cp


def fill_frame(spectrum, min_val, max_val, frame_buff, rows):
    height, width = frame_buff.shape

    if spectrum.shape[0] != width:
        raise ValueError("Frame columns must match the spectrum size")

    bar_val = al.mapping(spectrum, min_val, max_val, 0, height, clip=True)
    bar_val = np.round(bar_val).astype(int)

    split_row = height - bar_val
    frame_buff[:] = (rows >= split_row[None, :]) * 255


def fade_out(target, display, alpha=0.9):
    active = target == 255

    display[active] = 255
    display[~active] = (display[~active] * alpha).astype(np.uint8)

    return display


def main():
    ap = argparse.ArgumentParser(description="Audio spectrum visualization")
    ap.add_argument("--dev-idx", type=int, help="Device index to use")
    ap.add_argument("--n-fft", type=int, default=4096, help="Buffer size for fft")

    args = ap.parse_args()

    n_fft = args.n_fft
    dev = args.dev_idx

    height = 220
    width = 500

    gap = 10
    frame_h = (height - gap) // 2

    audio = cp.AudioStream(device=dev, n_buff=n_fft)

    fs = audio.sample_rate

    freq = np.fft.rfftfreq(n=n_fft, d=1/fs)
    pink_compensated = ft.get_pink_compensated(freq)

    window = ft.Window("rectangular", n_fft=n_fft)
    binner = ft.LogFrequencyBinner(fs, n_fft, width, 20, 20000)

    cv2.namedWindow(
        "Spectrum Visualiser",
        cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL
    )

    audio.start()
    
    frame_l = np.zeros((frame_h, width), dtype=np.uint8)
    frame_r = np.zeros((frame_h, width), dtype=np.uint8)

    display_l = np.zeros_like(frame_l)
    display_r = np.zeros_like(frame_r)

    rows = np.arange(frame_h)[:, None]

    output_frame = np.zeros((height, width), dtype=np.uint8)

    while True:
        t0 = time.perf_counter()
        audio_l, audio_r = audio.get_buffer()

        win = window.get_window()
        cg = window.get_cg()

        mag_l = ft.get_fft(sample=audio_l, window=win, cg=cg, n_fft=n_fft)
        mag_r = ft.get_fft(sample=audio_r, window=win, cg=cg, n_fft=n_fft)

        mag_l = al.get_db(mag_l, 1e-10)
        mag_r = al.get_db(mag_r, 1e-10) 

        mag_l = ft.compensate_pink(mag_l, pink_compensated, floor=-60)
        mag_r = ft.compensate_pink(mag_r, pink_compensated, floor=-60)

        mag_l = binner.process(mag_l).copy()
        mag_r = binner.process(mag_r).copy()
        
        fill_frame(mag_l, -60, -25, frame_l, rows)
        fill_frame(mag_r, -60, -25, frame_r, rows)

        fade_out(frame_l, display_l, alpha=0.8)
        fade_out(frame_r, display_r, alpha=0.8)

        output_frame[:frame_h] = display_l
        output_frame[frame_h + gap:] = display_r

        cv2.imshow("Spectrum Visualiser", output_frame)

        time_exec = (time.perf_counter() - t0) * 1000
        # print(f"Time execution: {time_exec}")

        key = cv2.waitKey(41) & 0xFF
        if key == ord('q') or key == 27:
            break

        try:
            visible = cv2.getWindowProperty(
                "Spectrum Visualiser",
                cv2.WND_PROP_VISIBLE
            )

            if visible < 1:
                break

        except cv2.error:
            break

    cv2.destroyAllWindows()
    audio.stop()


if __name__ == "__main__":
    main()