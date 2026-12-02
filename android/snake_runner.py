"""Pure-Python Snake policy runner for Pydroid 3.

No PyTorch and no NumPy required.  Load the JSON weight file produced by
``snakerl.export.export_model`` and call ``act(observation)`` with the
25-value feature vector documented in the config JSON.

The feature extraction below mirrors the training environment for a 10x10
board and can be used standalone on a phone if you also reproduce the game
state.  For a typical integration the game code calls:

    runner = Runner.from_json("snake_best.json")
    action = runner.act(features)

where ``features`` is a list/tuple of 25 floats or a compatible object with
an ``__iter__``.
"""
import json
import math


class Runner:
    def __init__(self, weights):
        self.w = weights

    @classmethod
    def from_json(cls, path):
        with open(path, "r") as handle:
            return cls(json.load(handle))

    @staticmethod
    def _linear(x, weight, bias):
        out = []
        for row, b in zip(weight, bias):
            total = b
            for wi, xi in zip(row, x):
                total += wi * xi
            out.append(total)
        return out

    @staticmethod
    def _relu(x):
        return [v if v > 0.0 else 0.0 for v in x]

    def q_values(self, observation):
        if hasattr(observation, "tolist"):
            observation = observation.tolist()
        x = [float(v) for v in observation]
        h1 = self._relu(self._linear(x, self.w["f1.weight"], self.w["f1.bias"]))
        h2 = self._relu(self._linear(h1, self.w["f2.weight"], self.w["f2.bias"]))
        return self._linear(h2, self.w["f3.weight"], self.w["f3.bias"])

    def act(self, observation):
        values = self.q_values(observation)
        best = 0
        best_value = values[0]
        for i in range(1, len(values)):
            if values[i] > best_value:
                best_value = values[i]
                best = i
        return best


# --- feature extraction (identical to the training environment) -------------
DX = (0, 1, 0, -1)
DY = (-1, 0, 1, 0)
TURN = (0, 1, 3)


def make_features(n, body, direction, food):
    """Build the 25-value observation.

    n:         board size
    body:      iterable of cell indices, head first
    direction: 0=up, 1=right, 2=down, 3=left
    food:      food cell index
    """
    cells = n * n
    body = list(body)
    length = len(body)
    head, tail = body[0], body[-1]
    occupied = set(body)
    occupied.discard(tail)

    def next_cell(cell, d):
        x, y = cell % n + DX[d], cell // n + DY[d]
        return y * n + x if 0 <= x < n and 0 <= y < n else -1

    neighbours = {}
    for cell in range(cells):
        if cell in occupied:
            continue
        neighbours[cell] = [nxt for nxt in
                            (next_cell(cell, d) for d in range(4))
                            if nxt >= 0 and nxt not in occupied]

    # BFS from food through free cells.
    dist = {food: 0}
    queue = [food]
    for cell in queue:
        for nxt in neighbours.get(cell, ()):
            if nxt not in dist:
                dist[nxt] = dist[cell] + 1
                queue.append(nxt)

    def area_and_tail(start):
        seen = {start}
        stack = [start]
        for cell in stack:
            for nxt in neighbours.get(cell, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return len(seen), tail in seen

    info = []
    dists = []
    for a in range(3):
        cell = next_cell(head, (direction + TURN[a]) % 4)
        if cell < 0 or cell in occupied:
            info.append(None)
            dists.append(99999)
            continue
        area, tail_ok = area_and_tail(cell)
        d = dist.get(cell, -1)
        info.append((area, tail_ok, d))
        dists.append(d if d >= 0 else 99999)
    best = min(dists)

    features = []
    for a in range(3):
        if info[a] is None:
            features += [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        else:
            area, tail_ok, d = info[a]
            features += [
                0.0,
                1.0 if tail_ok else 0.0,
                area / cells,
                1.0 if area >= length else 0.0,
                d / cells if d >= 0 else 1.0,
                1.0 if dists[a] == best and best < 99999 else 0.0,
            ]
    dx = food % n - head % n
    dy = food // n - head // n
    forward = dx * DX[direction] + dy * DY[direction]
    right = dx * DX[(direction + 1) % 4] + dy * DY[(direction + 1) % 4]
    features += [
        float(forward > 0), float(forward < 0),
        float(right > 0), float(right < 0),
        forward / n, right / n, length / cells,
    ]
    return features


class SnakeGame:
    """Minimal board implementation so the runner can be tested on-device."""

    def __init__(self, n=10, seed=0):
        import random
        self.n = n
        self.rng = random.Random(seed)
        mid = n // 2
        self.body = [mid * n + mid, mid * n + mid - 1, mid * n + mid - 2]
        self.direction = 1
        self.score = 0
        self.food = -1
        self._place_food()

    def _place_food(self):
        free = [c for c in range(self.n * self.n) if c not in self.body]
        self.food = self.rng.choice(free) if free else -1

    def step(self, action):
        self.direction = (self.direction + TURN[action]) % 4
        head = self.body[0]
        x = head % self.n + DX[self.direction]
        y = head // self.n + DY[self.direction]
        if not (0 <= x < self.n and 0 <= y < self.n):
            return True
        new_head = y * self.n + x
        ate = new_head == self.food
        if new_head in self.body and (ate or new_head != self.body[-1]):
            return True
        self.body.insert(0, new_head)
        if ate:
            self.score += 1
            self._place_food()
            if self.food < 0:
                return True
        else:
            self.body.pop()
        return False


def play(runner, n=10, seed=0, max_steps=10000, verbose=False):
    game = SnakeGame(n, seed)
    for _ in range(max_steps):
        features = make_features(n, game.body, game.direction, game.food)
        action = runner.act(features)
        if game.step(action):
            break
        if verbose:
            print("score", game.score)
    return game.score


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "snake_best.json"
    runner = Runner.from_json(path)
    print("greedy score:", play(runner, verbose=False))
