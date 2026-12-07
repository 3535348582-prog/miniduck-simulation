import time


class Button:
    def __init__(self):
        self.last_pressed_time = time.time()
        self.timeout = 0.2
        self.is_pressed = False
        self.triggered = False
        self.released = True

    def update(self, value):
        if self.is_pressed and not value:
            self.released = True
        self.is_pressed = value
        if (
            self.released
            and self.is_pressed
            and (time.time() - self.last_pressed_time > self.timeout)
        ):
            self.triggered = True
            self.last_pressed_time = time.time()
        else:
            self.triggered = False

        if self.is_pressed:
            self.released = False


class Buttons:
    def __init__(self):
        self.A = Button()
        self.B = Button()
        self.X = Button()
        self.Y = Button()
        self.LB = Button()
        self.RB = Button()
        self.dpad_up = Button()
        self.dpad_down = Button()

    def update(self, A, B, X, Y, LB, RB, dpad_up, dpad_down):
        self.A.update(A)
        self.B.update(B)
        self.X.update(X)
        self.Y.update(Y)
        self.LB.update(LB)
        self.RB.update(RB)
        self.dpad_up.update(dpad_up)
        self.dpad_down.update(dpad_down)


if __name__ == "__main__":
    from mini_bdx_runtime.keyboard_controller import KeyboardController

    controller = KeyboardController(30)
    while True:
        commands, buttons, _, _ = controller.get_last_command()
        print(commands, buttons.A.triggered, buttons.dpad_up.triggered, buttons.dpad_down.triggered)
        time.sleep(0.05)
