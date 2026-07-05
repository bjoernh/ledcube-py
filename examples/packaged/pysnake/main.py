"""pysnake — Snake across the whole cube surface, in Python (packaged example).

The same game as ``examples/snake.py``, carrying the catalog + requires metadata a
shipped app declares: it is a one-player ``game`` that requires a ``joystick``.
``python -m ledcube package`` turns this directory into ``cube-app-pysnake``.

The showcase is topology: the snake walks with ``ledcube.topo.step``, which carries
it across face edges and rotates its heading automatically, so it glides seamlessly
around all six faces. The d-pad steers; food grows the snake; a ``StepAccumulator``
paces cell advances independently of the render fps; an ``Rng`` places food.
"""

from collections import deque

import ledcube
from ledcube import topo

GROW_PER_FOOD = 3
RED = (255, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)

_OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}


class Snake:
    """Pure game state: body, heading, pending growth, the food cell, an RNG."""

    def __init__(self):
        self.rng = ledcube.Rng(0xC0FFEE11)
        self.body = deque([topo.FacePos("front", 32, 32)])
        self.dir = "right"
        self.grow = 0
        self.food = self.body[0]
        self.place_food()

    def turn(self, d):
        """Change heading, ignoring a reversal onto the neck (and a no-op turn)."""
        if d != self.dir and d != _OPPOSITE[self.dir]:
            self.dir = d

    def advance(self):
        """Advance one cell. Returns False on self-collision (game over)."""
        nxt, self.dir = topo.step(self.body[0], self.dir)
        tail_vacates = self.grow == 0
        last = len(self.body) - 1
        for i, seg in enumerate(self.body):
            if seg == nxt and not (tail_vacates and i == last):
                return False
        self.body.appendleft(nxt)
        if nxt == self.food:
            self.grow += GROW_PER_FOOD
            self.place_food()
        if self.grow > 0:
            self.grow -= 1
        else:
            self.body.pop()
        return True

    def place_food(self):
        """Place food on a cell the snake does not occupy (bias-light Rng)."""
        for _ in range(64):
            face = topo.FACES[self.rng.range(6)]
            pos = topo.FacePos(face, self.rng.range(64), self.rng.range(64))
            if pos not in self.body:
                self.food = pos
                return


class Params(ledcube.Params, schema_version=1):
    speed: float = ledcube.param(6.0, min=1.0, max=30.0)  # cells per second


app = ledcube.App(
    name="pysnake",
    display_name="Snake (Python)",
    version="0.1.0",
    category="game",
    fps=30,
    params=Params,
    requires=ledcube.Requires(inputs=["joystick"]),
    players=(1, 1),
    description="The classic Snake, in Python, gliding across all six cube faces.",
)


@app.init
def init(ctx):
    return {"snake": Snake(), "stepper": ledcube.StepAccumulator(6.0)}


@app.frame
def frame(f, state):
    snake, stepper = state["snake"], state["stepper"]

    d = f.input.dpad()
    if d is not None:
        snake.turn(d)

    stepper.set_hz(max(f.params.speed, 1.0))
    dead = False
    for _ in range(stepper.drain(f.dt)):
        if not dead and not snake.advance():
            dead = True
    if dead:
        state["snake"] = snake = Snake()

    f.clear()
    f.put(snake.food.face, snake.food.x, snake.food.y, RED)
    for i, seg in enumerate(snake.body):
        f.put(seg.face, seg.x, seg.y, WHITE if i == 0 else GREEN)


if __name__ == "__main__":
    app.run()
