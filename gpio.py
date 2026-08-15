"""
GPIO controller for the MSD Detection System.

Uses gpiozero rather than RPi.GPIO. On the Raspberry Pi 5 the GPIO
lines sit behind the RP1 southbridge and RPi.GPIO cannot drive them
at all; gpiozero picks a working backend automatically on Pi 4 and
Pi 5 alike.

Wiring (BCM numbering):

    GPIO 17  ->  220R  ->  GREEN LED   ->  GND     healthy
    GPIO 27  ->  220R  ->  RED LED     ->  GND     diseased
    GPIO 22  ->  220R  ->  YELLOW LED  ->  GND     uncertain / no leaf
    GPIO 26  ->  BUTTON  ->  GND                   scan trigger

The button uses the internal pull-up, so it needs no external
resistor: one leg to GPIO 26, the other leg to any ground pin.

LED polarity matters. The long leg (anode) goes towards the
resistor and the GPIO pin; the short leg goes to ground.

Standalone wiring test:

    python3 gpio_controller.py --test
"""

import sys
import time

from gpiozero import LED, Button


# Pin Configuration (BCM numbering)


GREEN_PIN = 17
RED_PIN = 27
YELLOW_PIN = 22
BUTTON_PIN = 26

BUTTON_BOUNCE_TIME = 0.10   # seconds, ignores contact chatter

RESULT_DISPLAY_TIME = 4.0   # how long a result stays lit


# Controller


class GPIOController:
    """LED indication and button input for the scanner."""

    def __init__(self):

        self.green = LED(GREEN_PIN)
        self.red = LED(RED_PIN)
        self.yellow = LED(YELLOW_PIN)

        self.button = Button(
            BUTTON_PIN,
            pull_up=True,
            bounce_time=BUTTON_BOUNCE_TIME
        )

        self.all_off()

        print("GPIO initialised")
        print(f"  green  : GPIO {GREEN_PIN}")
        print(f"  red    : GPIO {RED_PIN}")
        print(f"  yellow : GPIO {YELLOW_PIN}")
        print(f"  button : GPIO {BUTTON_PIN}")

    # Primitives

    def all_off(self):
        """Turn every LED off."""

        self.green.off()
        self.red.off()
        self.yellow.off()

    def all_on(self):
        """Turn every LED on."""

        self.green.on()
        self.red.on()
        self.yellow.on()

    def _blink(self, led, times, on_time=0.2, off_time=0.2):
        """Blink one LED a fixed number of times, blocking."""

        for _ in range(times):
            led.on()
            time.sleep(on_time)
            led.off()
            time.sleep(off_time)

    # System States

    def indicate_ready(self):
        """Startup sweep, then hold yellow to show idle.

        The sweep doubles as a wiring check: if an LED stays
        dark here, it is miswired, not a software problem.
        """

        self.all_off()

        for led in (self.green, self.yellow, self.red):
            led.on()
            time.sleep(0.15)
            led.off()

        for led in (self.red, self.yellow, self.green):
            led.on()
            time.sleep(0.15)
            led.off()

        time.sleep(0.2)

        self.yellow.on()   # idle: waiting for a button press

    def indicate_busy(self):
        """Rapid yellow blink while capturing and classifying."""

        self.all_off()
        self._blink(self.yellow, 3, on_time=0.08, off_time=0.08)

    def indicate_healthy(self):
        """Steady green - plant looks healthy."""

        self.all_off()

        self.green.on()
        time.sleep(RESULT_DISPLAY_TIME)
        self.green.off()

        self._back_to_idle()

    def indicate_msd(self):
        """Urgent red blink - disease detected.

        Blinking rather than steady, so a diseased result is
        distinguishable at a glance in bright field sunlight
        where colour alone is hard to judge.
        """

        self.all_off()

        end = time.time() + RESULT_DISPLAY_TIME

        while time.time() < end:
            self.red.on()
            time.sleep(0.25)
            self.red.off()
            time.sleep(0.25)

        self._back_to_idle()

    def indicate_uncertain(self):
        """Slow yellow blink - low confidence or no leaf found."""

        self.all_off()

        self._blink(
            self.yellow,
            4,
            on_time=0.45,
            off_time=0.35
        )

        self._back_to_idle()

    def indicate_error(self):
        """All three LEDs flash together - something failed."""

        for _ in range(3):
            self.all_on()
            time.sleep(0.15)
            self.all_off()
            time.sleep(0.15)

    def _back_to_idle(self):
        """Return to the idle indication after showing a result."""

        self.all_off()
        self.yellow.on()

    # Button

    def wait_for_button(self):
        """Block until the button is pressed and released.

        Waiting for release as well prevents one long press from
        firing several scans in a row.
        """

        self.button.wait_for_press()

        self.button.wait_for_release()

        self.indicate_busy()

    def button_is_held(self, seconds=3.0):
        """True if the button stays down for the given time.

        Useful if you later want a long press to mean shutdown.
        """

        start = time.time()

        while self.button.is_pressed:
            if time.time() - start >= seconds:
                return True
            time.sleep(0.05)

        return False

    # Teardown

    def cleanup(self):
        """Release every pin. Safe to call more than once."""

        try:
            self.all_off()
        except Exception:
            pass

        for device in ("green", "red", "yellow", "button"):
            try:
                getattr(self, device).close()
            except Exception:
                pass

        print("GPIO cleaned up")


# Standalone Wiring Test

def wiring_test():
    """Exercise every LED and the button, without the model.

    Run this before touching inference.py so a hardware fault
    never gets mistaken for a model problem.
    """

    print("=" * 50)
    print(" GPIO Wiring Test")
    print("=" * 50)

    gpio = None

    try:

        gpio = GPIOController()

        print("\n1. Each LED in turn - watch for one that stays dark")

        for name, led in [
            ("GREEN ", gpio.green),
            ("RED   ", gpio.red),
            ("YELLOW", gpio.yellow),
        ]:
            print(f"   {name} on")
            led.on()
            time.sleep(1.2)
            led.off()

        print("\n2. Ready sweep")
        gpio.indicate_ready()
        time.sleep(1.0)

        print("\n3. Healthy pattern - steady green")
        gpio.indicate_healthy()

        print("4. Diseased pattern - blinking red")
        gpio.indicate_msd()

        print("5. Uncertain pattern - slow yellow")
        gpio.indicate_uncertain()

        print("\n6. Button test - press it 3 times")

        for i in range(1, 4):
            print(f"   waiting for press {i} of 3 ...")
            gpio.button.wait_for_press()
            gpio.button.wait_for_release()
            print(f"   press {i} detected")

        print("\nAll checks passed. Wiring looks correct.")

    except KeyboardInterrupt:
        print("\nTest interrupted")

    except Exception as e:
        print("\nTEST FAILED:", e)
        print("\nCommon causes:")
        print("  - LED in backwards (long leg towards the resistor)")
        print("  - button not connected to a ground pin")
        print("  - pin numbers here do not match the breadboard")
        print("  - another process still holding the pins")

    finally:

        if gpio:
            gpio.cleanup()


if __name__ == "__main__":

    if "--test" in sys.argv:
        wiring_test()
    else:
        print(__doc__)
        print("Run the wiring test with:")
        print("    python3 gpio_controller.py --test")