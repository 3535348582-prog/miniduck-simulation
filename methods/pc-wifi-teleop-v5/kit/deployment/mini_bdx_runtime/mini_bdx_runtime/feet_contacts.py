import time

from mini_bdx_runtime.hardware_io import open_digital_input


LEFT_FOOT_PIN = 13
RIGHT_FOOT_PIN = 15

class FeetContacts:
    def __init__(self):
        self.left_foot = open_digital_input(LEFT_FOOT_PIN, pull_up=True)
        self.right_foot = open_digital_input(RIGHT_FOOT_PIN, pull_up=True)

    def get(self):
        left = not self.left_foot.value
        right = not self.right_foot.value
        return [left, right]

    def stop(self):
        self.left_foot.close()
        self.right_foot.close()

if __name__ == "__main__":
    feet_contacts = FeetContacts()
    try:
        while True:
            print(feet_contacts.get())
            time.sleep(0.05)
    finally:
        feet_contacts.stop()
