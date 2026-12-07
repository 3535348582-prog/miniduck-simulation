import adafruit_bno055
from adafruit_bus_device.i2c_device import I2CDevice
import numpy as np
import os
import pickle
from pathlib import Path

from queue import Empty, Full, Queue
from threading import Thread
import time

from mini_bdx_runtime.hardware_io import create_i2c_bus


class _NoEmptyProbeBNO055(adafruit_bno055.BNO055_I2C):
    """Validate the chip through its ID, without a zero-length I2C write."""

    def __init__(self, i2c, address=0x28):
        # The Linux/H618 empty-write probe disturbed this robot's BNO055.
        self.buffer = bytearray(2)
        self.i2c_device = I2CDevice(i2c, address, probe=False)
        adafruit_bno055.BNO055.__init__(self)


class Imu:
    def __init__(
        self, sampling_freq, user_pitch_bias=0, calibrate=False, upside_down=True,
        sample_callback=None,
    ):
        self.sampling_freq = sampling_freq
        self.sample_callback = sample_callback
        self.calibrate = calibrate
        calibration_override = os.environ.get("MINIDUCK_IMU_CALIBRATION", "").strip()
        self.calibration_path = Path(
            calibration_override
            or "~/.config/miniduck/imu_calib_data.pkl"
        ).expanduser()

        i2c = create_i2c_bus()
        self.imu = _NoEmptyProbeBNO055(i2c)
        self.expected_axis_remap = (1, 0, 2, 1, 1, 1) if upside_down else (1, 0, 2, 1, 0, 0)
        self.sensor_fault = None
        self.last_contract_check = None

        # self.imu.mode = adafruit_bno055.IMUPLUS_MODE
        # self.imu.mode = adafruit_bno055.ACCGYRO_MODE
        # self.imu.mode = adafruit_bno055.GYRONLY_MODE
        self.imu.mode = adafruit_bno055.NDOF_MODE
        # self.imu.mode = adafruit_bno055.NDOF_FMC_OFF_MODE

        if upside_down:
            self.imu.axis_remap = (
                adafruit_bno055.AXIS_REMAP_Y,
                adafruit_bno055.AXIS_REMAP_X,
                adafruit_bno055.AXIS_REMAP_Z,
                adafruit_bno055.AXIS_REMAP_NEGATIVE,
                adafruit_bno055.AXIS_REMAP_NEGATIVE,
                adafruit_bno055.AXIS_REMAP_NEGATIVE,
            )

        else:
            self.imu.axis_remap = (
                adafruit_bno055.AXIS_REMAP_Y,
                adafruit_bno055.AXIS_REMAP_X,
                adafruit_bno055.AXIS_REMAP_Z,
                adafruit_bno055.AXIS_REMAP_NEGATIVE,
                adafruit_bno055.AXIS_REMAP_POSITIVE,
                adafruit_bno055.AXIS_REMAP_POSITIVE,
            )

        if self.calibrate:
            self.imu.mode = adafruit_bno055.NDOF_MODE
            stable_samples = 0
            required_stable_samples = 20
            while stable_samples < required_stable_samples:
                status = self.imu.calibration_status
                component_calibrated = all(value == 3 for value in status[1:])
                stable_samples = stable_samples + 1 if component_calibrated else 0
                print(
                    "Calibration status:",
                    status,
                    f"stable={stable_samples}/{required_stable_samples}",
                )
                time.sleep(0.1)
            print(
                "CALIBRATION COMPONENTS READY; saving offsets. "
                f"Final status: {self.imu.calibration_status}"
            )
            offsets_accelerometer = self.imu.offsets_accelerometer
            offsets_gyroscope = self.imu.offsets_gyroscope
            offsets_magnetometer = self.imu.offsets_magnetometer

            imu_calib_data = {
                "offsets_accelerometer": offsets_accelerometer,
                "offsets_gyroscope": offsets_gyroscope,
                "offsets_magnetometer": offsets_magnetometer,
            }
            for k, v in imu_calib_data.items():
                print(k, v)

            self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
            with self.calibration_path.open("wb") as calibration_file:
                pickle.dump(imu_calib_data, calibration_file)

            print("Saved", self.calibration_path)
            exit()

        if self.calibration_path.exists():
            with self.calibration_path.open("rb") as calibration_file:
                imu_calib_data = pickle.load(calibration_file)
            self.imu.mode = adafruit_bno055.CONFIG_MODE
            time.sleep(0.1)
            self.imu.offsets_accelerometer = imu_calib_data["offsets_accelerometer"]
            self.imu.offsets_gyroscope = imu_calib_data["offsets_gyroscope"]
            self.imu.offsets_magnetometer = imu_calib_data["offsets_magnetometer"]
            self.imu.mode = adafruit_bno055.NDOF_MODE
            time.sleep(0.1)
        else:
            print(f"IMU calibration not found: {self.calibration_path}")
            print("Imu is running uncalibrated")

        deadline = time.monotonic() + 1.5
        while True:
            try:
                self._check_sensor_contract()
                break
            except (OSError, RuntimeError) as error:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"IMU startup validation failed: {error}") from error
                time.sleep(0.05)

        self.x_offset = 0

        # self.tare_x()

        self.last_imu_data = [0, 0, 0, 0]
        self.last_imu_data = {
            "gyro": [0, 0, 0],
            "accelero": [0, 0, 0],
            "gravity": [0, 0, 9.81],
        }
        self.imu_queue = Queue(maxsize=1)
        self.last_update_monotonic = None
        self.read_error_count = 0
        Thread(target=self.imu_worker, daemon=True).start()

    def _check_sensor_contract(self):
        """Called only before the worker starts, or by that worker itself."""
        sensor = self.imu
        state = {
            "page": sensor._read_register(0x07),
            "mode": sensor.mode,
            "axis_remap": tuple(sensor.axis_remap),
            "units": sensor._read_register(0x3B),
            "status": sensor._read_register(0x39),
            "error": sensor._read_register(0x3A),
        }
        if (state["page"] != 0 or state["mode"] != adafruit_bno055.NDOF_MODE
                or state["axis_remap"] != self.expected_axis_remap
                or state["units"] & 0x03 or state["status"] != 5
                or state["error"] != 0):
            raise RuntimeError(f"IMU configuration/health mismatch: {state}")
        self.last_contract_check = time.monotonic()
        return state

    def _ensure_sensor_contract(self):
        if (self.last_contract_check is None
                or time.monotonic() - self.last_contract_check >= 0.20):
            try:
                self._check_sensor_contract()
            except Exception as error:
                self.sensor_fault = str(error)
                raise RuntimeError(f"IMU fault latched; restart required: {error}") from error

    @staticmethod
    def _valid_vec(value, norm_range=None):
        if value is None:
            return None
        array = np.asarray(value, dtype=np.float32)
        if array.shape != (3,) or not np.all(np.isfinite(array)):
            return None
        if norm_range is not None:
            norm = float(np.linalg.norm(array))
            if norm < norm_range[0] or norm > norm_range[1]:
                return None
        return array.copy()

    def tare_x(self):
        print("Taring x ...")
        x_values = []
        num_values = 100
        ok = False
        while not ok:
            x_values.append(np.array(self.imu.acceleration)[0])

            x_values = x_values[-num_values:]

            if len(x_values) == num_values:
                mean = np.mean(x_values)
                std = np.std(x_values)
                if std < 0.05:
                    ok = True
                    self.x_offset = mean
                    print("Tare x done")
                else:
                    print(std)

            time.sleep(0.01)

    def imu_worker(self):
        period = 1 / self.sampling_freq
        while True:
            start = time.monotonic()
            try:
                self._ensure_sensor_contract()
            except RuntimeError as error:
                print("[IMU]:", error)
                return
            try:
                gyro = self._valid_vec(self.imu.gyro)
                accelero = self._valid_vec(self.imu.acceleration)
                gravity = self._valid_vec(self.imu.gravity, norm_range=(2.0, 20.0))
            except Exception as e:
                print("[IMU]:", e)
                self.read_error_count += 1
                time.sleep(period)
                continue

            if gyro is None or accelero is None or gravity is None:
                self.read_error_count += 1
                time.sleep(period)
                continue

            accelero[0] -= self.x_offset

            data = {
                "gyro": gyro,
                "accelero": accelero,
                "gravity": gravity,
            }

            sample_time = time.monotonic()
            data["sample_monotonic"] = sample_time
            callback = getattr(self, "sample_callback", None)
            if callback is not None:
                try:
                    callback(data)
                except Exception as error:
                    self.sensor_fault = f"IMU sample processing failed: {error}"
                    return
            self.last_update_monotonic = sample_time
            try:
                self.imu_queue.put_nowait(data)
            except Full:
                try:
                    self.imu_queue.get_nowait()
                except Empty:
                    pass
                self.imu_queue.put_nowait(data)
            self.read_error_count = 0
            took = time.monotonic() - start
            time.sleep(max(0, period - took))

    def get_data(self):
        if self.sensor_fault is not None:
            raise RuntimeError(f"IMU fault latched; restart required: {self.sensor_fault}")
        try:
            self.last_imu_data = self.imu_queue.get_nowait()
        except Empty:
            pass

        return self.last_imu_data

    def data_age(self):
        if self.sensor_fault is not None:
            return float("inf")
        last_update = self.last_update_monotonic
        if last_update is None:
            return float("inf")
        return max(0.0, time.monotonic() - last_update)


if __name__ == "__main__":
    imu = Imu(50, upside_down=False)
    while True:
        data = imu.get_data()
        # print(data)
        print("gyro", np.around(data["gyro"], 3))
        print("accelero", np.around(data["accelero"], 3))
        print("gravity", np.around(data["gravity"], 3))
        print("---")
        time.sleep(1 / 25)
