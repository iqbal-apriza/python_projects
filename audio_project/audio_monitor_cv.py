import numpy as np
import time
import cv2

from processing import audio_lib as al
from processing import fourier as ft
from capture import linux_capture as cap


WINDOW_NAME     = "Audio Monitoring"
FRAME_PER_S     = 30
FFT_SIZE        = 8192

WAVE_X_TICKS    = [0, 5, 10, 15, 20, 25, 30, 35]
WAVE_Y_TICKS    = [-1, -0.5, 0, 0.5, 1]

SPEC_X_TICKS    = [(20, "20"), (30, "30"), (50, "50"), (100, "100"), (200, "200"), (300, "300"),
                   (500, "500"), (1000, "1k"), (2000, "2k"), (3000, "3k"), (5000, "5k"), (7000, "7k"), 
                   (10000, "10k"), (16000, "16k"), (20000, "20k")]
SPEC_Y_TICKS    = [-100, -80, -60, -40, -20, 0]

BAR_TICKS       = [-90, -84, -78, -72, -66,
                   -60, -54, -48, -42, -36,
                   -30, -24, -18, -12, -6, 0]

SPECTRUM_FLOOR  = -100
BAR_FLOOR       = -90


def draw_aligned_text(img, text, position,
                      font=cv2.FONT_HERSHEY_SIMPLEX,
                      font_scale=0.5,
                      color=(255, 255, 255),
                      thickness=1,
                      vert_align="center",
                      horiz_align="center"):

    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness)

    x, y = position

    # Horizontal alignment
    if horiz_align == "center":
        x -= text_width / 2
    elif horiz_align == "right":
        x -= text_width

    # Vertical alignment
    if vert_align == "center":
        y += (text_height - baseline) / 2
    elif vert_align == "top":
        y += text_height

    x = int(x)
    y = int(y)

    cv2.putText(
        img, text,
        (x, y),
        font, font_scale,
        color, thickness
    )


class Waveform:
    def __init__(self, frame, t_range, a_range, padding=0):
        self.frame = frame
        self.padding = padding
        self.padding_wave = 10

        self.wave_frame = frame[self.padding + self.padding_wave : self.frame.shape[0] - (self.padding + self.padding_wave),
                                self.padding + self.padding_wave : self.frame.shape[1] - (self.padding + self.padding_wave)]

        self.t_range = t_range
        self.a_range = a_range


    def set_ticks(self, x_tick, y_tick):
        # ----- Generate x axis -----
        pixel_range = [self.padding + self.padding_wave,
                       self.frame.shape[1] - (self.padding + self.padding_wave)]

        axis_offset = self.frame.shape[0] - self.padding

        cv2.line(self.frame,
                 (pixel_range[0], axis_offset),
                 (pixel_range[1], axis_offset),
                 255, 1)

        for t in x_tick:
            pos = al.mapping(t, self.t_range[0], self.t_range[1], pixel_range[0], pixel_range[1])
            pos = int(pos)

            if pos < pixel_range[0] or pos > pixel_range[1]:
                continue

            cv2.line(self.frame,
                     (pos, axis_offset),
                     (pos, axis_offset + 5),
                     255, 1)

            draw_aligned_text(self.frame, str(t),
                              (pos, axis_offset + 15),
                              font_scale=0.4)

        # ----- Generate y axis -----
        pixel_range = [self.padding + self.padding_wave,
                       self.frame.shape[0] - (self.padding + self.padding_wave)]

        axis_offset = self.padding

        cv2.line(self.frame,
                 (axis_offset, pixel_range[0]),
                 (axis_offset, pixel_range[1]),
                 255, 1)

        for t in y_tick:
            pos = al.mapping(t, self.a_range[0], self.a_range[1], pixel_range[1], pixel_range[0])
            pos = int(pos)

            if pos < pixel_range[0] or pos > pixel_range[1]:
                continue

            cv2.line(self.frame,
                     (axis_offset, pos),
                     (axis_offset - 5, pos),
                     255, 1)

            draw_aligned_text(self.frame, str(t),
                              (axis_offset - 7, pos),
                              font_scale=0.4, horiz_align="right")

    def fill_frame(self, wave):
        height, width = self.wave_frame.shape

        audio_ds = self.__downsample_minmax(wave, width)

        pixel_pos = al.mapping(audio_ds, -1, 1, 0, height - 1, clip=True)
        pixel_pos = np.round(pixel_pos).astype(np.int32)

        points = np.column_stack((np.repeat(np.arange(width), 2), pixel_pos))
        self.wave_frame.fill(0)
        cv2.polylines(self.wave_frame, [points], isClosed=False, 
                      color=255, thickness=1, lineType=cv2.LINE_8)


    def __downsample_minmax(self, audio, target_size):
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


class Spectrum:
    def __init__(self, frame, f_range, m_range, fs, padding=0, fft_size=4096):
        self.frame = frame
        self.padding = padding
        self.padding_spec = 10

        self.spec_frame = frame[self.padding + self.padding_spec : self.frame.shape[0] - (self.padding + self.padding_spec),
                                self.padding + self.padding_spec : self.frame.shape[1] - (self.padding + self.padding_spec)]

        self.f_range = f_range
        self.m_range = m_range

        self.binner = ft.LogFrequencyBinner(44100, fft_size, self.spec_frame.shape[1], f_range[0], f_range[1])
        self.rows = np.arange(self.spec_frame.shape[0])[:, None]


    def set_ticks(self, x_tick, y_tick):
        # ----- Generate x axis -----
        pixel_range = [self.padding + self.padding_spec,
                       self.frame.shape[1] - (self.padding + self.padding_spec)]

        axis_offset = self.frame.shape[0] - self.padding

        cv2.line(self.frame,
                 (pixel_range[0], axis_offset),
                 (pixel_range[1], axis_offset),
                 255, 1)

        for t in x_tick:
            pos = self.binner.get_freq_position(t[0])
            pos = al.mapping(pos, 0, 1, pixel_range[0], pixel_range[1])
            pos = int(pos)

            if pos < pixel_range[0] or pos > pixel_range[1]:
                continue

            cv2.line(self.frame,
                     (pos, axis_offset),
                     (pos, axis_offset + 5),
                     255, 1)

            draw_aligned_text(self.frame, str(t[1]),
                              (pos, axis_offset + 15),
                              font_scale=0.4)

        # ----- Generate y axis -----
        pixel_range = [self.padding + self.padding_spec,
                               self.frame.shape[0] - (self.padding + self.padding_spec)]
        
        axis_offset = self.padding

        cv2.line(self.frame,
                 (axis_offset, pixel_range[0]),
                 (axis_offset, pixel_range[1]),
                 255, 1)

        for t in y_tick:
            pos = al.mapping(t, self.m_range[0], self.m_range[1], pixel_range[1], pixel_range[0])
            pos = int(pos)

            if pos < pixel_range[0] or pos > pixel_range[1]:
                continue

            cv2.line(self.frame,
                     (axis_offset, pos),
                     (axis_offset - 5, pos),
                     255, 1)

            draw_aligned_text(self.frame, str(t),
                              (axis_offset - 7, pos),
                              font_scale=0.4, horiz_align="right")

    
    def fill_frame(self, spectrum):
        spectrum_bin = self.binner.process(spectrum)

        height, width = self.spec_frame.shape

        if spectrum_bin.shape[0] != width:
            raise ValueError("Frame columns must match the spectrum_bin size\n"
                            f"Frame columns : {width}\n"
                            f"Spectrum size : {spectrum_bin.shape[0]}")

        bar_val = al.mapping(spectrum_bin, self.m_range[0], self.m_range[1], 0, height, clip=True)
        bar_val = np.round(bar_val).astype(int)

        split_row = height - bar_val
        self.spec_frame[:] = (self.rows >= split_row[None, :]) * 255


class VUMeter:
    def __init__(self, frame, vol_range):
        self.frame = frame
        self.vol_range = vol_range
        self.floor = al.get_inverse_db(vol_range[0])

        self.padding = [5, 30, 35, 30] 

        section_frame = frame[self.padding[0] : frame.shape[0] - self.padding[2],
                              self.padding[3] : frame.shape[1] - self.padding[1]]
        mid = section_frame.shape[0] // 2

        section_l = section_frame[:mid]
        section_r = section_frame[mid:]

        self.bar_padding_l = [15, 10, 5, 25]
        self.bar_padding_r = [5, 10, 15, 25]

        self.bar_frame_l = section_l[self.bar_padding_l[0] : section_l.shape[0] - self.bar_padding_l[2],
                                     self.bar_padding_l[3] : section_l.shape[1] - self.bar_padding_l[1]]
        self.bar_frame_r = section_r[self.bar_padding_r[0] : section_r.shape[0] - self.bar_padding_r[2],
                                     self.bar_padding_r[3] : section_r.shape[1] - self.bar_padding_r[1]]

        draw_aligned_text(section_l, "L",
                          (10, self.bar_padding_l[0] + (self.bar_frame_l.shape[0] // 2)),
                          font_scale=0.6)

        draw_aligned_text(section_r, "R",
                          (10, self.bar_padding_r[0] + (self.bar_frame_r.shape[0] // 2)),
                          font_scale=0.6)

        self.bar_map_coeff = al.mapping_coeff(self.vol_range[0], self.vol_range[1], 0, self.bar_frame_l.shape[1])


    def set_ticks(self, ticks):
        pixel_range = [self.padding[3] + self.bar_padding_l[3],
                       self.frame.shape[1] - (self.padding[1] + self.bar_padding_l[1])]

        axis_offset = self.frame.shape[0] - (self.padding[2] + 5)

        # cv2.line(self.frame,
        #          (pixel_range[0], axis_offset),
        #          (pixel_range[1], axis_offset),
        #          255, 1)

        for t in ticks:
            pos = al.mapping(t, self.vol_range[0], self.vol_range[1], pixel_range[0], pixel_range[1])
            pos = int(pos)

            cv2.line(self.frame,
                     (pos, axis_offset),
                     (pos, axis_offset + 5),
                     255, 1)

            draw_aligned_text(self.frame, str(t),
                              (pos, axis_offset + 15),
                              font_scale=0.4)


    def fill_frame(self, val_l, val_r):
        db_l = al.get_db(val_l, self.floor)
        db_r = al.get_db(val_r, self.floor)

        # bar_l = al.mapping(db_l, self.vol_range[0], self.vol_range[1], 0, self.bar_frame_l.shape[1], clip=True)
        # bar_r = al.mapping(db_r, self.vol_range[0], self.vol_range[1], 0, self.bar_frame_r.shape[1], clip=True)

        bar_l = np.clip(db_l * self.bar_map_coeff[0] + self.bar_map_coeff[1], 0, self.bar_frame_l.shape[1])
        bar_r = np.clip(db_r * self.bar_map_coeff[0] + self.bar_map_coeff[1], 0, self.bar_frame_l.shape[1])

        bar_l = int(bar_l)
        bar_r = int(bar_r)

        self.bar_frame_l.fill(30)
        self.bar_frame_r.fill(30)

        self.bar_frame_l[:, :bar_l] = 255
        self.bar_frame_r[:, :bar_r] = 255


    def fill_rms_frame(self, audio_l, audio_r):
        rms_l = al.get_rms(audio_l)
        rms_r = al.get_rms(audio_r)

        rms_l = al.get_db(rms_l, self.floor)
        rms_r = al.get_db(rms_r, self.floor)

        # bar_l = al.mapping(rms_l, self.vol_range[0], self.vol_range[1], 0, self.bar_frame_l.shape[1], clip=True)
        # bar_r = al.mapping(rms_r, self.vol_range[0], self.vol_range[1], 0, self.bar_frame_r.shape[1], clip=True)

        bar_l = np.clip(rms_l * self.bar_map_coeff[0] + self.bar_map_coeff[1], 0, self.bar_frame_l.shape[1])
        bar_r = np.clip(rms_r * self.bar_map_coeff[0] + self.bar_map_coeff[1], 0, self.bar_frame_l.shape[1])

        bar_l = int(bar_l)
        bar_r = int(bar_r)

        self.bar_frame_l[:, :bar_l] += 155
        self.bar_frame_r[:, :bar_r] += 155



def main():
    height = 720
    width = 1280

    volume_bar_height = 120

    mid_height = (height - volume_bar_height) // 2
    mid_width = width // 2

    time_update = 1 / FRAME_PER_S
    target_update_ns = time_update * 1_000_000_000

    buff_size = FFT_SIZE

    audio = cap.AudioStream(n_buff=buff_size)
    fs = audio.sample_rate

    wave_time = 0.035
    wave_size = wave_time * fs
    wave_size = np.round(wave_size).astype(int)

    output_frame = np.zeros((height, width), dtype=np.uint8)

    wave_l_roi = output_frame[:mid_height, :mid_width]
    wave_r_roi = output_frame[:mid_height, mid_width:]
    spec_l_roi = output_frame[mid_height:height-volume_bar_height, :mid_width]
    spec_r_roi = output_frame[mid_height:height-volume_bar_height, mid_width:]
    vu_roi     = output_frame[height-volume_bar_height:, ]

    wave_l = Waveform(wave_l_roi, (0, wave_time * 1000), (-1, 1), padding=50)
    wave_r = Waveform(wave_r_roi, (0, wave_time * 1000), (-1, 1), padding=50)

    spec_l = Spectrum(spec_l_roi, (20, 20000), (SPECTRUM_FLOOR, 0), padding=50, fs=fs, fft_size=buff_size)
    spec_r = Spectrum(spec_r_roi, (20, 20000), (SPECTRUM_FLOOR, 0), padding=50, fs=fs, fft_size=buff_size)

    vu_meter = VUMeter(vu_roi, (BAR_FLOOR, 0))

    wave_l.set_ticks(WAVE_X_TICKS, WAVE_Y_TICKS)
    wave_r.set_ticks(WAVE_X_TICKS, WAVE_Y_TICKS)

    spec_l.set_ticks(SPEC_X_TICKS, SPEC_Y_TICKS)
    spec_r.set_ticks(SPEC_X_TICKS, SPEC_Y_TICKS)

    vu_meter.set_ticks(BAR_TICKS)

    window = ft.Window("blackman", buff_size)
    pink_compensated = ft.get_pink_compensated(np.fft.rfftfreq(n=buff_size, d=1/fs), ref_freq=20)

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL
    )

    audio.set_buff_len(buff_size)
    audio.start(64)

    next_frame = time.perf_counter_ns()

    while True:
        audio_l, audio_r = audio.get_buffer()
        # max_l, max_r = audio.get_max()

        max_l = np.abs(np.max(audio_l[-1024:]))
        max_r = np.abs(np.max(audio_r[-1024:]))

        win = window.get_window()
        cg = window.get_cg()

        mag_l = ft.get_fft(audio_l, win, cg, buff_size)
        mag_r = ft.get_fft(audio_r, win, cg, buff_size)

        mag_l = al.get_db(mag_l, 1e-10)
        mag_r = al.get_db(mag_r, 1e-10)

        # mag_l = ft.compensate_pink(mag_l, pink_compensated, floor=SPECTRUM_FLOOR)
        # mag_r = ft.compensate_pink(mag_r, pink_compensated, floor=SPECTRUM_FLOOR)

        wave_l.fill_frame(audio_l[-wave_size:][::-1])
        wave_r.fill_frame(audio_r[-wave_size:][::-1])

        spec_l.fill_frame(mag_l)
        spec_r.fill_frame(mag_r)

        vu_meter.fill_frame(max_l, max_r)
        # vu_meter.fill_rms_frame(audio_l, audio_r)

        cv2.imshow(WINDOW_NAME, output_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

        next_frame += target_update_ns
        remaining = next_frame - time.perf_counter_ns()

        if remaining > 0:
            time.sleep(remaining / 1_000_000_000)
        else:
            next_frame = time.perf_counter_ns()

        try:
            visible = cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE
            )

            if visible < 1:
                break

        except cv2.error:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
