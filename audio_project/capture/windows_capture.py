import pyaudiowpatch as pyaudio
import threading
import numpy as np

from processing import audio_lib as al


class AudioStream:
    def __init__(self, device=None, n_buff=4096):
        self.device = device
        self.max_l = 0
        self.max_r = 0

        self.buff_l = al.CircularBuffer(n_buff)
        self.buff_r = al.CircularBuffer(n_buff)

        self.lock = threading.Lock()
        self.p = pyaudio.PyAudio()

        if self.device is None:
            self.device_info = self.p.get_default_input_device_info()
        else:
            self.device_info = self.p.get_device_info_by_index(self.device)

        self.__get_device_metadata()


    def list_device(self):
        for i in range(self.p.get_device_count()):
            info = self.p.get_device_info_by_index(i)

            print(f"[{i}]\t{info['name']}")


    def set_device(self, device_idx):
        self.device = device_idx
        self.device_info = self.p.get_device_info_by_index(device_idx)

        self.__get_device_metadata()


    def start(self):
        self.stream = self.p.open(
            format=pyaudio.paFloat32,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            input_device_index=self.device,
            frames_per_buffer=0,
            stream_callback=self.audio_callback
        )


    def stop(self):
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()


    def audio_callback(self, in_data, frame_count, time_info, status):
        if status:
            self.status = status

        audio = np.frombuffer(in_data, dtype=np.float32)
        audio = audio.reshape(frame_count, 2)

        peaks = np.max(np.abs(audio), axis=0)

        with self.lock:
            self.max_l = max(self.max_l, peaks[0])
            self.max_r = max(self.max_r, peaks[1])

            self.buff_l.append(audio[:, 0])
            self.buff_r.append(audio[:, 1])

        return (None, pyaudio.paContinue)


    def get_max(self):
        temp_l = temp_r = None
        
        with self.lock:
            temp_l = self.max_l
            temp_r = self.max_r

            self.max_l = 0
            self.max_r = 0

        return temp_l, temp_r


    def get_buffer(self):
        temp_l = temp_r = None
        with self.lock:
            temp_l = self.buff_l.get()
            temp_r = self.buff_r.get()

        return temp_l, temp_r


    def __get_device_metadata(self):
        self.sample_rate = int(self.device_info['defaultSampleRate'])
        self.channels = int(self.device_info['maxInputChannels'])
        self.device_name = self.device_info['name']
        self.device_index = self.device_info['index']


if __name__ == "__main__":
    audio = AudioStream()
    audio.set_device(10)