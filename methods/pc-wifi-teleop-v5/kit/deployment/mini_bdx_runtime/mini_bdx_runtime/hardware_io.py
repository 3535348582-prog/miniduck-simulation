"""Board-specific GPIO, PWM and I2C access for the MiniDuck expansion board.

The expansion board keeps Raspberry Pi physical header positions. Orange Pi
Zero 2W uses different SoC GPIO names, so all mappings live in this module.
"""

import glob
import os
import re
import time


PLATFORM_RASPBERRY_PI = "raspberry_pi"
PLATFORM_ORANGE_PI_ZERO_2W = "orange_pi_zero_2w"

# Physical header positions used by the fixed MiniDuck expansion board.
RPI_BOARD_PIN_BY_PHYSICAL = {
    13: "D27",
    15: "D22",
    16: "D23",
    18: "D24",
    22: "D25",
    32: "D12",
    33: "D13",
}

# Orange Pi Zero 2W H618 GPIO line offsets from the official 40-pin table.
ORANGE_PI_ZERO_2W_GPIO_BY_PHYSICAL = {
    13: (227, "PH3"),
    15: (261, "PI5"),
    16: (270, "PI14"),
    18: (228, "PH4"),
    22: (262, "PI6"),
}

# Physical pin 32 is PWM1/PI11 and physical pin 33 is PWM2/PI12.
ORANGE_PI_ZERO_2W_PWM_BY_PHYSICAL = {32: 1, 33: 2}
ORANGE_PI_ZERO_2W_I2C_CONTROLLER = "5002400.i2c"  # I2C1 on pins 3/5.


class HardwareConfigurationError(RuntimeError):
    pass


def _read_board_model():
    override = os.environ.get("MINIDUCK_BOARD_MODEL")
    if override:
        return override
    try:
        with open("/proc/device-tree/model", "rb") as file:
            return file.read().decode("utf-8", errors="replace").rstrip("\x00")
    except OSError:
        return ""


def detect_platform():
    override = os.environ.get("MINIDUCK_HARDWARE_PLATFORM", "").strip().lower()
    aliases = {
        "raspberry_pi": PLATFORM_RASPBERRY_PI,
        "rpi": PLATFORM_RASPBERRY_PI,
        "orange_pi_zero_2w": PLATFORM_ORANGE_PI_ZERO_2W,
        "orangepi_zero2w": PLATFORM_ORANGE_PI_ZERO_2W,
        "opi_zero2w": PLATFORM_ORANGE_PI_ZERO_2W,
    }
    if override:
        if override not in aliases:
            raise HardwareConfigurationError(
                "Unknown MINIDUCK_HARDWARE_PLATFORM=" + repr(override)
            )
        return aliases[override]

    model = _read_board_model().lower().replace("-", " ")
    compact = re.sub(r"[^a-z0-9]", "", model)
    if "orangepi" in compact and "zero2w" in compact:
        return PLATFORM_ORANGE_PI_ZERO_2W
    if "raspberrypi" in compact:
        return PLATFORM_RASPBERRY_PI
    raise HardwareConfigurationError(
        "Unsupported or undetected SBC model: "
        f"{_read_board_model()!r}. Set MINIDUCK_HARDWARE_PLATFORM explicitly."
    )


def _orange_i2c_bus_number():
    override = os.environ.get("MINIDUCK_I2C_BUS")
    if override is not None:
        return int(override)

    sysfs_root = os.environ.get("MINIDUCK_SYSFS_ROOT", "/sys")
    patterns = (
        os.path.join(
            sysfs_root,
            "devices/platform/soc*",
            f"*{ORANGE_PI_ZERO_2W_I2C_CONTROLLER}",
            "i2c-*",
        ),
        os.path.join(
            sysfs_root,
            "bus/platform/devices",
            f"*{ORANGE_PI_ZERO_2W_I2C_CONTROLLER}",
            "i2c-*",
        ),
    )
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            match = re.fullmatch(r"i2c-(\d+)", os.path.basename(path))
            if match:
                return int(match.group(1))

    # The official Ubuntu/Debian image maps Zero 2W I2C1 to /dev/i2c-3.
    return 3


def create_i2c_bus():
    platform = detect_platform()
    if platform == PLATFORM_RASPBERRY_PI:
        import board
        import busio

        return busio.I2C(board.SCL, board.SDA)

    bus_number = _orange_i2c_bus_number()
    device_root = os.environ.get("MINIDUCK_DEV_ROOT", "/dev")
    device_path = os.path.join(device_root, f"i2c-{bus_number}")
    if not os.path.exists(device_path):
        raise HardwareConfigurationError(
            f"Orange Pi Zero 2W I2C device is missing: {device_path}. "
            "Enable the pi-i2c1 overlay for physical pins 3/5 and reboot."
        )
    try:
        from adafruit_extended_bus import ExtendedI2C
    except ImportError as error:
        raise HardwareConfigurationError(
            "Install adafruit-extended-bus for Orange Pi I2C access."
        ) from error
    return ExtendedI2C(bus_number)


def describe_hardware_mapping():
    platform = detect_platform()
    if platform == PLATFORM_RASPBERRY_PI:
        return {
            "platform": platform,
            "i2c": "physical 3/5 (board.SDA/board.SCL)",
            "gpio": dict(RPI_BOARD_PIN_BY_PHYSICAL),
            "pwm": {32: "D12", 33: "D13"},
        }
    return {
        "platform": platform,
        "i2c": f"physical 3/5 (I2C1, /dev/i2c-{_orange_i2c_bus_number()})",
        "gpio": {
            pin: {"line": line, "name": name}
            for pin, (line, name) in ORANGE_PI_ZERO_2W_GPIO_BY_PHYSICAL.items()
        },
        "pwm": dict(ORANGE_PI_ZERO_2W_PWM_BY_PHYSICAL),
    }


def _gpiod_chip_line_count(gpiod, path):
    chip = gpiod.Chip(path)
    try:
        if hasattr(chip, "get_info"):
            return int(chip.get_info().num_lines)
        value = chip.num_lines
        return int(value() if callable(value) else value)
    finally:
        chip.close()


def _find_gpiochip(gpiod, line_offset):
    override = os.environ.get("MINIDUCK_GPIOCHIP")
    if override:
        return override
    device_root = os.environ.get("MINIDUCK_DEV_ROOT", "/dev")
    for path in sorted(glob.glob(os.path.join(device_root, "gpiochip*"))):
        try:
            if _gpiod_chip_line_count(gpiod, path) > line_offset:
                return path
        except (OSError, PermissionError):
            continue
    raise HardwareConfigurationError(
        f"No gpiochip contains Orange Pi GPIO line {line_offset}. "
        "Install python3-libgpiod and check GPIO permissions."
    )


class _GpiodV1Pin:
    def __init__(self, gpiod, chip_path, offset, output, pull_up, initial):
        self.gpiod = gpiod
        self.chip = gpiod.Chip(chip_path)
        self.line = self.chip.get_line(offset)
        request_type = (
            gpiod.LINE_REQ_DIR_OUT if output else gpiod.LINE_REQ_DIR_IN
        )
        flags = 0
        if pull_up:
            if not hasattr(gpiod, "LINE_REQ_FLAG_BIAS_PULL_UP"):
                raise HardwareConfigurationError(
                    "This libgpiod binding cannot configure an input pull-up. "
                    "Upgrade python3-libgpiod before using foot contacts."
                )
            flags = gpiod.LINE_REQ_FLAG_BIAS_PULL_UP
        kwargs = {
            "consumer": "miniduck-runtime",
            "type": request_type,
            "flags": flags,
        }
        if output:
            kwargs["default_vals"] = [int(bool(initial))]
        self.line.request(**kwargs)
        self.output = output

    @property
    def value(self):
        return bool(self.line.get_value())

    @value.setter
    def value(self, state):
        if not self.output:
            raise HardwareConfigurationError("Cannot write an input GPIO.")
        self.line.set_value(int(bool(state)))

    def close(self):
        self.line.release()
        self.chip.close()


class _GpiodV2Pin:
    def __init__(self, gpiod, chip_path, offset, output, pull_up, initial):
        Direction = gpiod.line.Direction
        Value = gpiod.line.Value
        Bias = gpiod.line.Bias
        settings_kwargs = {
            "direction": Direction.OUTPUT if output else Direction.INPUT,
            "bias": Bias.PULL_UP if pull_up else Bias.AS_IS,
        }
        if output:
            settings_kwargs["output_value"] = (
                Value.ACTIVE if initial else Value.INACTIVE
            )
        settings = gpiod.LineSettings(**settings_kwargs)
        self.request = gpiod.request_lines(
            chip_path,
            consumer="miniduck-runtime",
            config={offset: settings},
        )
        self.gpiod = gpiod
        self.offset = offset
        self.output = output

    @property
    def value(self):
        return self.request.get_value(self.offset) == self.gpiod.line.Value.ACTIVE

    @value.setter
    def value(self, state):
        if not self.output:
            raise HardwareConfigurationError("Cannot write an input GPIO.")
        value = (
            self.gpiod.line.Value.ACTIVE
            if state
            else self.gpiod.line.Value.INACTIVE
        )
        self.request.set_value(self.offset, value)

    def close(self):
        self.request.release()


class _OrangePiDigitalPin:
    def __init__(self, physical_pin, output, pull_up=False, initial=False):
        try:
            line_offset, line_name = ORANGE_PI_ZERO_2W_GPIO_BY_PHYSICAL[
                physical_pin
            ]
        except KeyError as error:
            raise HardwareConfigurationError(
                f"Physical pin {physical_pin} is not a configured Zero 2W GPIO."
            ) from error
        try:
            import gpiod
        except ImportError as error:
            raise HardwareConfigurationError(
                "Install the OS package python3-libgpiod for Orange Pi GPIO."
            ) from error
        chip_path = _find_gpiochip(gpiod, line_offset)
        pin_class = _GpiodV2Pin if hasattr(gpiod, "request_lines") else _GpiodV1Pin
        try:
            self.pin = pin_class(
                gpiod, chip_path, line_offset, output, pull_up, initial
            )
        except OSError as error:
            raise HardwareConfigurationError(
                f"Failed to claim physical pin {physical_pin} "
                f"({line_name}, line {line_offset}) on {chip_path}: {error}"
            ) from error

    @property
    def value(self):
        return self.pin.value

    @value.setter
    def value(self, state):
        self.pin.value = state

    def close(self):
        self.pin.close()


class _CircuitPythonDigitalPin:
    def __init__(self, physical_pin, output, pull_up=False, initial=False):
        import board
        import digitalio

        try:
            board_pin = getattr(board, RPI_BOARD_PIN_BY_PHYSICAL[physical_pin])
        except (KeyError, AttributeError) as error:
            raise HardwareConfigurationError(
                f"Physical pin {physical_pin} is unavailable on this Raspberry Pi."
            ) from error
        self.pin = digitalio.DigitalInOut(board_pin)
        if output:
            self.pin.direction = digitalio.Direction.OUTPUT
            self.pin.value = bool(initial)
        else:
            self.pin.direction = digitalio.Direction.INPUT
            if pull_up:
                self.pin.pull = digitalio.Pull.UP

    @property
    def value(self):
        return bool(self.pin.value)

    @value.setter
    def value(self, state):
        self.pin.value = bool(state)

    def close(self):
        self.pin.deinit()


def open_digital_output(physical_pin, initial=False):
    if detect_platform() == PLATFORM_ORANGE_PI_ZERO_2W:
        return _OrangePiDigitalPin(physical_pin, output=True, initial=initial)
    return _CircuitPythonDigitalPin(physical_pin, output=True, initial=initial)


def open_digital_input(physical_pin, pull_up=False):
    if detect_platform() == PLATFORM_ORANGE_PI_ZERO_2W:
        return _OrangePiDigitalPin(
            physical_pin, output=False, pull_up=pull_up
        )
    return _CircuitPythonDigitalPin(
        physical_pin, output=False, pull_up=pull_up
    )


def _write_text(path, value):
    with open(path, "w", encoding="ascii") as file:
        file.write(str(value))


class _OrangePiPWMOut:
    def __init__(self, physical_pin, frequency, duty_cycle):
        try:
            self.channel = ORANGE_PI_ZERO_2W_PWM_BY_PHYSICAL[physical_pin]
        except KeyError as error:
            raise HardwareConfigurationError(
                f"Physical pin {physical_pin} is not a Zero 2W PWM pin."
            ) from error
        if frequency <= 0:
            raise ValueError("PWM frequency must be positive.")
        self.period_ns = int(round(1_000_000_000 / frequency))
        self.chip_path = self._find_pwmchip()
        self.channel_path = os.path.join(
            self.chip_path, f"pwm{self.channel}"
        )
        self.owned_export = not os.path.isdir(self.channel_path)
        try:
            if self.owned_export:
                _write_text(os.path.join(self.chip_path, "export"), self.channel)
                deadline = time.monotonic() + 1.0
                while not os.path.isdir(self.channel_path):
                    if time.monotonic() >= deadline:
                        raise HardwareConfigurationError(
                            f"Timed out exporting PWM channel {self.channel}."
                        )
                    time.sleep(0.01)
            self._disable_if_enabled()
            _write_text(os.path.join(self.channel_path, "duty_cycle"), 0)
            _write_text(os.path.join(self.channel_path, "period"), self.period_ns)
            self._duty_cycle = 0
            self.duty_cycle = duty_cycle
            _write_text(os.path.join(self.channel_path, "enable"), 1)
        except (OSError, PermissionError) as error:
            raise HardwareConfigurationError(
                f"Cannot configure physical pin {physical_pin} as PWM{self.channel}: "
                f"{error}. Enable pi-pwm{self.channel} and check permissions."
            ) from error

    def _find_pwmchip(self):
        override = os.environ.get("MINIDUCK_PWMCHIP")
        if override:
            candidates = [override]
        else:
            root = os.environ.get(
                "MINIDUCK_PWM_SYSFS_ROOT", "/sys/class/pwm"
            )
            candidates = sorted(glob.glob(os.path.join(root, "pwmchip*")))
        for path in candidates:
            try:
                with open(os.path.join(path, "npwm"), encoding="ascii") as file:
                    if int(file.read().strip()) > self.channel:
                        return path
            except (OSError, ValueError):
                continue
        raise HardwareConfigurationError(
            f"PWM{self.channel} is unavailable. Enable the pi-pwm{self.channel} "
            "overlay for the Orange Pi Zero 2W and reboot."
        )

    def _disable_if_enabled(self):
        enable_path = os.path.join(self.channel_path, "enable")
        try:
            with open(enable_path, encoding="ascii") as file:
                enabled = file.read().strip() == "1"
        except OSError:
            enabled = False
        if enabled:
            _write_text(enable_path, 0)

    @property
    def duty_cycle(self):
        return self._duty_cycle

    @duty_cycle.setter
    def duty_cycle(self, value):
        value = min(max(int(value), 0), 65535)
        duty_ns = int(round(self.period_ns * value / 65535))
        _write_text(os.path.join(self.channel_path, "duty_cycle"), duty_ns)
        self._duty_cycle = value

    def close(self):
        self._disable_if_enabled()
        if self.owned_export:
            try:
                _write_text(os.path.join(self.chip_path, "unexport"), self.channel)
            except OSError:
                pass


class _CircuitPythonPWMOut:
    def __init__(self, physical_pin, frequency, duty_cycle):
        import board
        import pwmio

        board_pin = getattr(board, RPI_BOARD_PIN_BY_PHYSICAL[physical_pin])
        self.pin = pwmio.PWMOut(
            board_pin, frequency=frequency, duty_cycle=duty_cycle
        )

    @property
    def duty_cycle(self):
        return self.pin.duty_cycle

    @duty_cycle.setter
    def duty_cycle(self, value):
        self.pin.duty_cycle = value

    def close(self):
        self.pin.deinit()


def open_pwm_output(physical_pin, frequency, duty_cycle):
    if detect_platform() == PLATFORM_ORANGE_PI_ZERO_2W:
        return _OrangePiPWMOut(physical_pin, frequency, duty_cycle)
    return _CircuitPythonPWMOut(physical_pin, frequency, duty_cycle)
