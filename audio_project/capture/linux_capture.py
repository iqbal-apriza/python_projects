import sounddevice as sd
import threading
import numpy as np

from processing import audio_lib as al


class AudioStream:
    def __init__(self, device=None, n_buff=None):
        self.device = device
        self.max_l = 0
        self.max_r = 0

        self.buff_l = self.buff_r = None

        if n_buff is not None:
            self.buff_l = al.CircularBuffer(n_buff)
            self.buff_r = al.CircularBuffer(n_buff)

        self.lock = threading.Lock()

        self.device_info = sd.query_devices(
            device=device,
            kind='input'
        )

        self.__get_device_metadata()


    def list_device(self):
        print(sd.query_devices())


    def set_device(self, device_idx):
        self.device = device_idx
        self.device_info = sd.query_devices(device_idx)

        self.__get_device_metadata()


    def set_buff_len(self, n_buff):
        self.buff_l = al.CircularBuffer(n_buff)
        self.buff_r = al.CircularBuffer(n_buff)


    def start(self, buffsize=None):
        # if self.buff_l is None or self.buff_r is None:
        #     raise ValueError("Uninisialized buffer. Please initialize buffer first")

        self.stream = sd.InputStream(
            device=self.device,
            samplerate=self.sample_rate,
            channels=2,
            dtype='float32',
            blocksize=buffsize,
            callback=self.audio_callback
        )

        self.stream.start()


    def stop(self):
        if not hasattr(self, "stream"):
            return

        if self.stream is None:
            return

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

            if self.buff_l is None or self.buff_r is None:
                return
            
            self.buff_l.append(indata[:, 0])
            self.buff_r.append(indata[:, 1])


    def get_max(self):
        temp_l = temp_r = None

        with self.lock:
            temp_l = self.max_l
            temp_r = self.max_r

            self.max_l = 0
            self.max_r = 0

        return temp_l, temp_r


    def get_buffer(self):
        if self.buff_l is None or self.buff_r is None:
            raise ValueError("Uninisialized buffer. Please initialize buffer first")

        temp_l = temp_r = None
        with self.lock:
            temp_l = self.buff_l.get()
            temp_r = self.buff_r.get()

        return temp_l, temp_r


    def __get_device_metadata(self):
        self.sample_rate = int(self.device_info['default_samplerate'])
        self.channels = int(self.device_info['max_input_channels'])
        self.device_name = self.device_info['name']
        self.device_index = self.device_info['index']