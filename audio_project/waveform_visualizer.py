import cv2
import numpy as np
import time

from processing import audio_lib as al
from capture import linux_capture as cap


def downsample_minmax(audio, target_size):
    audio = np.asarray(audio)

    factor = len(audio) // target_size

    if factor == 0:
        return audio

    audio = audio[:factor * target_size]

    grouped = audio.reshape(target_size, factor)

    min_idx = grouped.argmin(axis=1)
    max_idx = grouped.argmax(axis=1)

    min_val = np.take_along_axis(
        grouped, min_idx[:, None], axis=1
    )

    max_val = np.take_along_axis(
        grouped, max_idx[:, None], axis=1
    )

    minimum_first = min_idx < max_idx

    result = np.empty(
        (target_size, 2),
        dtype=audio.dtype
    )

    result[:, 0] = np.where(
        minimum_first,
        min_val[:, 0],
        max_val[:, 0]
    )

    result[:, 1] = np.where(
        minimum_first,
        max_val[:, 0],
        min_val[:, 0]
    )

    return result.reshape(-1)


def fill_frame(audio, frame_buff):
    height, width = frame_buff.shape

    audio_ds = downsample_minmax(audio, width)

    pixel_pos = al.mapping(
        audio_ds, -1, 1,
        0, height - 1,
        clip=True
    )

    pixel_pos = np.round(pixel_pos).astype(np.int32)

    points = np.column_stack((
        np.repeat(np.arange(width), 2),
        pixel_pos
    ))

    frame_buff.fill(0)

    cv2.polylines(
        frame_buff,
        [points],
        isClosed=False,
        color=255,
        thickness=1,
        lineType=cv2.LINE_8
    )


def main():
    height = 220
    width = 500

    gap = 10
    frame_h = (height - gap) // 2

    frame_l = np.zeros((frame_h, width), dtype=np.uint8)
    frame_r = np.zeros((frame_h, width), dtype=np.uint8)
    output_frame = np.zeros((height, width), dtype=np.uint8)

    audio = cap.AudioStream()

    time_capture = 33
    audio_buff_len = (time_capture * audio.sample_rate) / 1000
    audio_buff_len = np.round(audio_buff_len).astype(int)

    audio.set_buff_len(audio_buff_len)
    
    cv2.namedWindow(
        "Waveform visualizer",
        cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL
    )

    audio.start()

    while True:
        t0 = time.perf_counter()
        audio_l, audio_r = audio.get_buffer()

        fill_frame(audio_l[::-1], frame_l)
        fill_frame(audio_r[::-1], frame_r)

        output_frame[:frame_h] = frame_l
        output_frame[frame_h + gap:] = frame_r

        cv2.imshow("Waveform visualizer", output_frame)

        time_exec = (time.perf_counter() - t0) * 1000
        # print(f"Time execution: {time_exec}")

        key = cv2.waitKey(time_capture) & 0xFF
        if key == ord('q') or key == 27:
            break

        try:
            visible = cv2.getWindowProperty(
                "Waveform visualizer",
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