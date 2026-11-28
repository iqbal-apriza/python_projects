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


LOG_F_TICKS = [
    (20, "20"), (30, "30"), (50, "50"), (100, "100"), (200, "200"), (300, "300"),
    (500, "500"), (1000, "1k"), (2000, "2k"), (3000, "3k"), (5000, "5k"), (7000, "7k"), 
    (10000, "10k"), (16000, "16k"), (20000, "20k")
]

MEL_F_TICKS = [
    (20, "20"), (60, "60"), (200, "200"), (500, "500"), (1000, "1k"), (1500, "1.5k"),
    (2000, "2k"), (3000, "3k"), (4000, "4k"), (5000, "5k"), (7000, "7k"), 
    (10000, "10k"), (13000, "13k"), (16000, "16k"), (20000, "20k")
]

FREQ_SCALE_ARGS = [
    "log", "mel"
]

MAGNITUDE_SCALE_ARGS = [
    "decibel", "linear"
]


tick_freq = {
    "log" : LOG_F_TICKS,
    "mel" : MEL_F_TICKS
}


def fill_frame(spectrum, min_val, max_val, frame_buff, rows):
    height, width = frame_buff.shape

    if spectrum.shape[0] != width:
        raise ValueError("Frame columns must match the spectrum size\n"
                         f"Frame columns : {width}\n"
                         f"Spectrum size : {spectrum.shape[0]}")

    bar_val = al.mapping(spectrum, min_val, max_val, 0, height, clip=True)
    bar_val = np.round(bar_val).astype(int)

    split_row = height - bar_val
    frame_buff[:] = (rows >= split_row[None, :]) * 255


def fade_out(target, display, alpha=0.9):
    active = target == 255

    display[active] = 255
    display[~active] = (display[~active] * alpha).astype(np.uint8)

    return display


def draw_centered_text(img, text, position,
                       font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=0.5,
                       color=(255, 255, 255), thickness=1):
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x = int(position[0] - text_width / 2)
    y = int(position[1])

    cv2.putText(img, text,
                (x, y), font, font_scale,
                color, thickness)


def create_axis(axis_buff, binner, ticks):
    height, width = axis_buff.shape
    axis_pos = 3

    # cv2.line(axis_buff,
    #          (0, axis_pos), (width-1, axis_pos),
    #          (255, 255, 255), 1)

    for t in ticks:
        pos = binner.get_freq_position(t[0])
        pixel_pos = int(pos * (width-1))

        if pixel_pos == 0 or pixel_pos == width-1:
            continue

        cv2.line(axis_buff,
                 (pixel_pos, axis_pos), (pixel_pos, axis_pos + 5),
                 (255, 255, 255), 1)

        draw_centered_text(axis_buff, str(t[1]), 
                           (pixel_pos, axis_pos + 15),
                           font_scale=0.4)


def main():
    ap = argparse.ArgumentParser(description="Audio spectrum visualization")
    ap.add_argument("--dev-idx", type=int, help="Device index to use")
    ap.add_argument("--n-fft", type=int, default=4096, help="Buffer size for fft")
    ap.add_argument("--freq-scale", type=str, default="log", help=f"Frequency axis scale. Available scale: {FREQ_SCALE_ARGS}")
    ap.add_argument("--mag-scale", type=str, default="decibel", help=f"Magnitude axis scale. Available scale: {MAGNITUDE_SCALE_ARGS}")
    ap.add_argument("--show-freq", action="store_true", help="Show frequency axis")

    args = ap.parse_args()

    if args.freq_scale not in FREQ_SCALE_ARGS:
        ap.error(f"Unknown scale {args.freq_scale}. Available scale {FREQ_SCALE_ARGS}")

    if args.mag_scale not in MAGNITUDE_SCALE_ARGS:
        ap.error(f"Unknown scale {args.mag_scale}. Available scale {MAGNITUDE_SCALE_ARGS}")

    n_fft = args.n_fft
    dev = args.dev_idx

    height = 220
    width = 500

    gap = 10
    frame_h = (height - gap) // 2

    if args.show_freq:
        axis_height = 20
        height += axis_height

    audio = cp.AudioStream(device=dev, n_buff=n_fft)

    fs = audio.sample_rate

    freq = np.fft.rfftfreq(n=n_fft, d=1/fs)
    pink_compensated = ft.get_pink_compensated(freq)
    pink_compensated_lin = ft.get_pink_compensated_linear(freq)

    window = ft.Window("rectangular", n_fft=n_fft)

    if args.freq_scale == "log":
        binner = ft.LogFrequencyBinner(fs, n_fft, width, 20, 20000)

    if args.freq_scale == "mel":
        binner = ft.MelFrequencyBinner(fs, n_fft, width, 20, 20000)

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

    frame_l_pos = [0, frame_h]
    frame_r_pos = [frame_h + gap, 2 * frame_h + gap]

    if args.show_freq:
        axis_frame = np.zeros((axis_height, width), dtype=np.uint8)

        create_axis(axis_frame, binner, tick_freq[args.freq_scale])
        output_frame[2 * frame_h + gap:] = axis_frame

    while True:
        t0 = time.perf_counter()
        audio_l, audio_r = audio.get_buffer()

        win = window.get_window()
        cg = window.get_cg()

        mag_l = ft.get_fft(sample=audio_l, window=win, cg=cg, n_fft=n_fft)
        mag_r = ft.get_fft(sample=audio_r, window=win, cg=cg, n_fft=n_fft)

        if args.mag_scale == "decibel":
            mag_l = al.get_db(mag_l, 1e-10)
            mag_r = al.get_db(mag_r, 1e-10) 

            mag_l = ft.compensate_pink(mag_l, pink_compensated, floor=-60)
            mag_r = ft.compensate_pink(mag_r, pink_compensated, floor=-60)

            mag_l = binner.process(mag_l).copy()
            mag_r = binner.process(mag_r).copy()

            fill_frame(mag_l, -60, -25, frame_l, rows)
            fill_frame(mag_r, -60, -25, frame_r, rows)

        if args.mag_scale == "linear":
            mag_l = ft.compensate_pink_linear(mag_l, pink_compensated_lin)
            mag_r = ft.compensate_pink_linear(mag_r, pink_compensated_lin)

            mag_l = binner.process(mag_l).copy()
            mag_r = binner.process(mag_r).copy()
            
            fill_frame(mag_l, 0, 0.03, frame_l, rows)
            fill_frame(mag_r, 0, 0.03, frame_r, rows)

        fade_out(frame_l, display_l, alpha=0.8)
        fade_out(frame_r, display_r, alpha=0.8)

        output_frame[frame_l_pos[0] : frame_l_pos[1]] = display_l
        output_frame[frame_r_pos[0] : frame_r_pos[1]] = display_r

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