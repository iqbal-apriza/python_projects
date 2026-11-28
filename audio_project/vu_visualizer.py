import cv2
import numpy as np
import time

from processing import audio_lib as al
from capture import linux_capture as cap


def fill_buffer(audio, frame_buff, min_val, max_val):
    height, width = frame_buff.shape

    pixel_size = al.mapping(audio, min_val, max_val, 0, width)
    pixel_size = int(pixel_size)

    frame_buff.fill(0)
    frame_buff[:, :pixel_size] = 255


def main():
    audio = cap.AudioStream()

    height = 100
    width = 500

    frame = np.zeros((height, width), dtype=np.uint8)
    frame_l = np.zeros((10, width-50), dtype=np.uint8)
    frame_r = np.zeros((10, width-50), dtype=np.uint8)

    cv2.namedWindow(
        "VU Meter",
        cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL
    )

    audio.start()

    while True:
        max_l, max_r = audio.get_max()
        db_l = al.get_db(max_l, al.INT16_FLOOR)
        db_r = al.get_db(max_r, al.INT16_FLOOR)

        fill_buffer(db_l, frame_l, min_val=al.INT16_FLOOR_DB, max_val=0)
        fill_buffer(db_r, frame_r, min_val=al.INT16_FLOOR_DB, max_val=0)

        frame[10:20, 50:] = frame_l
        frame[30:40, 50:] = frame_r
        cv2.imshow("VU Meter", frame)

        key = cv2.waitKey(41) & 0xFF
        if key == ord('q') or key == 27:
            break

        try:
            visible = cv2.getWindowProperty(
                "VU Meter",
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