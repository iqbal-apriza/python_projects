import serial
import numpy as np

from enum import Enum, auto
import time

PORT = "COM5"
BAUD = 115200

COMM_HANDSHAKE = 0xAA
COMM_OK = 0xBB

COMM_HEADER_1 = 0xFA
COMM_HEADER_2 = 0xFB

COMM_TIMEOUT = 0.5


class RxState:
    FIND_H1 = 0
    FIND_H2 = 1
    DAT_LEN = 2
    PAYLOAD = 3
    CHECKSUM = 4


class SerialComm:
    def __init__(self, port, baud):
        self.dev = serial.Serial(port=port, baudrate=baud, timeout=1.0)
        self.auth = False

        self.packet_ready = False
        self.rx_state = RxState.FIND_H1
        self.last_comm = time.time()

        self.payload = bytearray()
        self.payload_idx = 0
        self.payload_sum = 0

    def send_handshake(self):
        self.dev.reset_output_buffer()

        while True:
            self.dev.write(bytes([COMM_HANDSHAKE]))
            time.sleep(0.5)

            if self.dev.in_waiting <= 0:
                continue

            response = self.dev.read(1)

            if response[0] == COMM_OK:
                self.auth = True
                break

    def wait_handshake(self):
        self.dev.reset_input_buffer()

        while True:
            if self.dev.in_waiting <= 0:
                continue

            data = self.dev.read(1)

            if data[0] == COMM_HANDSHAKE:
                break

        self.dev.write(bytes([COMM_OK]))
        self.dev.reset_input_buffer()

        self.auth = True

    def get_payload(self):
        self._read_serial()

        if not self.packet_ready:
            return None

        r = self.payload.copy()
        self._reset_rx()

        return r

    def _read_serial(self):
        if time.time() - self.last_comm > COMM_TIMEOUT:
            if self.rx_state != RxState.FIND_H1:
                self._reset_rx()

            while self.dev.in_waiting > 0:
                data = self.dev.read(self.dev.in_waiting)

                for d in data:
                    self._process(d)

    def _reset_rx(self):
        self.rx_state = RxState.FIND_H1
        self.last_comm = time.time()

        self.payload_idx = 0
        self.payload_sum = 0
        self.packet_ready = False

    def _process(self, b):
        match self.rx_state:
            case RxState.FIND_H1:
                if b == COMM_HEADER_1:
                    self.rx_state = RxState.FIND_H2

            case RxState.FIND_H2:
                if b == COMM_HEADER_2:
                    self.rx_state = RxState.DAT_LEN

                elif b == COMM_HEADER_1:
                    self.rx_state = RxState.FIND_H2

                else:
                    self.rx_state = RxState.FIND_H1

            case RxState.DAT_LEN:
                if b == 0:
                    self.rx_state = RxState.FIND_H1

                else:
                    if len(self.payload < b):
                        self.payload.extend(bytes(b - len(self.payload)))

                    self.payload_sum = b
                    self.rx_state = RxState.PAYLOAD

            case RxState.PAYLOAD:
                self.payload[self.payload_idx] = b

                self.payload_idx += 1
                self.payload_sum += b

                if self.payload_idx >= len(self.payload):
                    self.rx_state = RxState.CHECKSUM

            case RxState.CHECKSUM:
                checksum_rx = b
                checksum_pl = (~self.payload_sum) & 0xFF

                if checksum_rx == checksum_pl:
                    self.packet_ready = True

                self.rx_state = RxState.FIND_H1


def main():
    comm = SerialComm(PORT, BAUD)

    print("Waiting for handshake")
    comm.wait_handshake()

    print("Handshake received")

    if comm.auth:
        print("Device authorized")

    else:
        print("Device not authorized")


if __name__ == "__main__":
    main()
