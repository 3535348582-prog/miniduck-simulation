import select
import os
import sys
import termios
import time
import tty

import numpy as np

from mini_bdx_runtime.buttons import Buttons
from mini_bdx_runtime.no_head_constants import X_RANGE, Y_RANGE, YAW_RANGE


class KeyboardController:
    """Non-blocking terminal keyboard controller for no-head deployment."""

    def __init__(
        self,
        command_freq,
        command_timeout=0.25,
        x_range=None,
        y_range=None,
        yaw_range=None,
        one_key=False,
        print_commands=False,
        show_instructions=True,
    ):
        self.command_freq = command_freq
        self.command_timeout = command_timeout
        self.x_range = X_RANGE if x_range is None else x_range
        self.y_range = Y_RANGE if y_range is None else y_range
        self.yaw_range = YAW_RANGE if yaw_range is None else yaw_range
        self.one_key = one_key
        self.print_commands = print_commands
        self.last_commands = [0.0, 0.0, 0.0]
        self._last_key_time = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self.buttons = Buttons()
        self._stdin_fd = sys.stdin.fileno()
        self._old_terminal_settings = None
        self._enabled = sys.stdin.isatty()

        if self._enabled:
            self._old_terminal_settings = termios.tcgetattr(self._stdin_fd)
            tty.setcbreak(self._stdin_fd)
            if not show_instructions:
                return
            print("Keyboard control enabled:")
            print("  W/S: forward/backward")
            print("  A/D: left/right")
            print("  Q/E: rotate left/right")
            print("  Space or P: pause/unpause")
            print("  +/-: phase frequency offset")
            print("  X/B: projector/sound if enabled")
            print("  0: clear velocity command")
            print("  Esc: stop")
            print(
                f"  deadman timeout: {self.command_timeout:.2f} s "
                "(0/P/Esc stop immediately)"
            )
            if self.one_key:
                print("  mode: one-key command, axes do not latch together")
        else:
            print("Warning: stdin is not a TTY, keyboard commands are disabled.")

    def stop(self):
        if self._old_terminal_settings is not None:
            termios.tcsetattr(
                self._stdin_fd,
                termios.TCSADRAIN,
                self._old_terminal_settings,
            )
            self._old_terminal_settings = None

    def _drain_keys(self):
        keys = []
        if not self._enabled:
            return keys

        while select.select([self._stdin_fd], [], [], 0)[0]:
            data = os.read(self._stdin_fd, 64)
            if not data:
                raise KeyboardInterrupt("Keyboard input disconnected")
            keys.extend(data.decode("ascii", errors="ignore"))
            if len(keys) >= 256:
                raise KeyboardInterrupt("Keyboard input flood")

        return keys

    def get_last_command(self):
        now = time.monotonic()
        a_pressed = False
        b_pressed = False
        x_pressed = False
        y_pressed = False
        lb_pressed = False
        rb_pressed = False
        dpad_up = False
        dpad_down = False

        for key in self._drain_keys():
            key = key.lower()

            if key in ("\x1b", "\x03"):
                raise KeyboardInterrupt

            if key == "w":
                if self.one_key:
                    self.last_commands = [0.0, 0.0, 0.0]
                self.last_commands[0] = self.x_range[1]
                self._last_key_time["x"] = now
            elif key == "s":
                if self.one_key:
                    self.last_commands = [0.0, 0.0, 0.0]
                self.last_commands[0] = self.x_range[0]
                self._last_key_time["x"] = now
            elif key == "a":
                if self.one_key:
                    self.last_commands = [0.0, 0.0, 0.0]
                self.last_commands[1] = self.y_range[1]
                self._last_key_time["y"] = now
            elif key == "d":
                if self.one_key:
                    self.last_commands = [0.0, 0.0, 0.0]
                self.last_commands[1] = self.y_range[0]
                self._last_key_time["y"] = now
            elif key == "q":
                if self.one_key:
                    self.last_commands = [0.0, 0.0, 0.0]
                self.last_commands[2] = self.yaw_range[1]
                self._last_key_time["yaw"] = now
            elif key == "e":
                if self.one_key:
                    self.last_commands = [0.0, 0.0, 0.0]
                self.last_commands[2] = self.yaw_range[0]
                self._last_key_time["yaw"] = now
            elif key in (" ", "p"):
                a_pressed = True
            elif key == "b":
                b_pressed = True
            elif key == "x":
                x_pressed = True
            elif key in ("+", "="):
                dpad_up = True
            elif key in ("-", "_"):
                dpad_down = True
            elif key == "0":
                self.last_commands = [0.0, 0.0, 0.0]
                self._last_key_time = {"x": 0.0, "y": 0.0, "yaw": 0.0}

            if self.print_commands:
                print("command=", np.around(self.last_commands, 3), flush=True)

        if self.one_key:
            last_time = max(self._last_key_time.values())
            if now - last_time > self.command_timeout:
                self.last_commands = [0.0, 0.0, 0.0]
        else:
            if now - self._last_key_time["x"] > self.command_timeout:
                self.last_commands[0] = 0.0
            if now - self._last_key_time["y"] > self.command_timeout:
                self.last_commands[1] = 0.0
            if now - self._last_key_time["yaw"] > self.command_timeout:
                self.last_commands[2] = 0.0

        self.buttons.update(
            a_pressed,
            b_pressed,
            x_pressed,
            y_pressed,
            lb_pressed,
            rb_pressed,
            dpad_up,
            dpad_down,
        )

        return (
            np.around(self.last_commands, 3),
            self.buttons,
            0.0,
            0.0,
        )


if __name__ == "__main__":
    controller = KeyboardController(30)
    try:
        while True:
            commands, buttons, _, _ = controller.get_last_command()
            print(
                "commands=",
                commands,
                "pause_triggered=",
                buttons.A.triggered,
                "dpad_up=",
                buttons.dpad_up.triggered,
                "dpad_down=",
                buttons.dpad_down.triggered,
                end="\r",
            )
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        pass
    finally:
        controller.stop()
        print("")
