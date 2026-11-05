import sounddevice as sd
import numpy as np
import time
import threading

import audio_capture as ac


class AudioStream:
    def __init__(self, device=None):
        self.device = device
        self.max_l = 0
        self.max_r = 0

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


    def get_max(self):
        temp_l = temp_r = None

        with self.lock:
            temp_l = self.max_l
            temp_r = self.max_r

            self.max_l = 0
            self.max_r = 0

        return temp_l, temp_r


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
    filter_l = VUFilter(0.1, 0.3)
    filter_r = VUFilter(0.1, 0.3)

    try:
        audio.start()
        print(ac.CLEAR_SCREEN)

        while True:
            max_l, max_r = audio.get_max()

            if max_l < 0.001:
                max_l = 0.001

            if max_r < 0.001:
                max_r = 0.001

            db_l = 20 * np.log10(max_l)
            db_r = 20 * np.log10(max_r)

            ac.render_terminal(db_l, db_r, "decibel")
            
            sd.sleep(33)

    except KeyboardInterrupt:
        print("\nRecording Stopped")
        audio.stop()


if __name__ == '__main__':
    main()