"""Snake environment used by SnakeRL.

The 25-dimensional observation and 3-action relative control interface match
the original notebook exactly, so exported Android weights remain compatible.

Observation (all values float32, 25 numbers)
    For each candidate action a in {straight, right, left} (6 values each):
      0. collision flag for this action
      1. 1 if the candidate cell can reach the tail
      2. reachable free-cell area / number of cells
      3. 1 if reachable area is at least the snake length
      4. shortest path length to the food / number of cells
         (1.0 when the food is unreachable)
      5. 1 if this action has the shortest food path
    Then 7 global values:
      18..21. food direction signs in the snake's relative frame
      22..23. signed forward/right food offset / board size
      24.     snake length / number of cells

Actions are relative: 0 = straight, 1 = turn right, 2 = turn left.
The snake never reverses directly.

Reward modes
    potential: the environment returns the raw task reward; the trainer adds
               F = gamma * Phi(s') - Phi(s) on non-terminal transitions, where
               Phi(s) = -shortest_path_distance(head, food).  This
               terminal rewards are unchanged, so policy invariance is not guaranteed.
    legacy:    the original notebook's +/-0.02 Manhattan shaping.
    none:      no shaping signal.
"""
from __future__ import annotations

import random
from collections import deque
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .config import EnvConfig

# Direction encoding: 0=up, 1=right, 2=down, 3=left.
DX = (0, 1, 0, -1)
DY = (-1, 0, 1, 0)
TURN = (0, 1, 3)  # straight, right, left
N_ACTIONS = 3
N_FEATURES = 25


class Board:
    """Static geometry and bitboard helpers for an N x N board."""

    def __init__(self, n: int):
        if n < 4:
            raise ValueError("board_size must be >= 4")
        self.n = n
        self.cells = n * n
        self.full_mask = (1 << self.cells) - 1
        self.bit = [1 << i for i in range(self.cells)]
        self.cell_ids = list(range(self.cells))

        self.next = [[-1] * 4 for _ in range(self.cells)]
        self.neighbours: List[List[int]] = [[] for _ in range(self.cells)]
        for cell in range(self.cells):
            x, y = cell % n, cell // n
            for d in range(4):
                nx, ny = x + DX[d], y + DY[d]
                if 0 <= nx < n and 0 <= ny < n:
                    nxt = ny * n + nx
                    self.next[cell][d] = nxt
                    self.neighbours[cell].append(nxt)

        col0 = sum(self.bit[y * n] for y in range(n))
        col_last = sum(self.bit[y * n + n - 1] for y in range(n))
        row0 = (1 << n) - 1
        row_last = ((1 << n) - 1) << (self.cells - n)
        self._left_src = self.full_mask ^ col0
        self._right_src = self.full_mask ^ col_last
        self._up_src = self.full_mask ^ row0
        self._down_src = self.full_mask ^ row_last

    def expand(self, mask: int) -> int:
        """All cells orthogonally adjacent to any set cell (bitboard)."""
        return (
            ((mask & self._left_src) >> 1)
            | ((mask & self._right_src) << 1)
            | ((mask & self._up_src) >> self.n)
            | ((mask & self._down_src) << self.n)
        ) & self.full_mask

    def flood(self, start_bit: int, free_mask: int) -> int:
        """Connected component of free cells containing ``start_bit``."""
        seen = start_bit
        while True:
            new = self.expand(seen) & free_mask & ~seen
            if not new:
                return seen
            seen |= new

    def distances_to_targets(self, food: int, free_mask: int, targets: Sequence[int]) -> dict:
        """BFS from food; return {target_bit: distance} for reachable targets.

        The search stops as soon as every requested target has been reached,
        which is much cheaper than a full-board BFS.  Unreachable targets are
        absent from the result.
        """
        result = {}
        remaining = [t for t in targets if t]
        if not remaining:
            return result
        food_bit = self.bit[food]
        if food_bit in remaining:
            result[food_bit] = 0
            remaining.remove(food_bit)
        seen = food_bit
        frontier = food_bit
        level = 0
        while frontier and remaining:
            level += 1
            new = self.expand(frontier) & free_mask & ~seen
            if not new:
                break
            seen |= new
            for target in remaining[:]:
                if new & target:
                    result[target] = level
                    remaining.remove(target)
            frontier = new
        return result


class SnakeEnv:
    """Single Snake game with deterministic seeding and exact Snake rules."""

    def __init__(self, config: Optional[EnvConfig] = None, seed: Optional[int] = None):
        self.config = config or EnvConfig()
        self.board = Board(self.config.board_size)
        self.n = self.board.n
        self.cells = self.board.cells
        self.starve_limit = self.config.resolved_starve_steps()
        self.rng = random.Random(self.config.seed if seed is None else seed)
        self.body: deque[int] = deque()
        self.occ_mask = 0
        self.dir = 1
        self.score = 0
        self.steps_since_food = 0
        self.total_steps = 0
        self.food = -1
        self.done = True

    # ------------------------------------------------------------------ API
    def seed(self, seed: int) -> None:
        self.rng.seed(seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.seed(seed)
        mid = self.n // 2
        self.body = deque((mid * self.n + mid, mid * self.n + mid - 1, mid * self.n + mid - 2))
        self.occ_mask = 0
        for cell in self.body:
            self.occ_mask |= self.board.bit[cell]
        self.dir = 1  # right
        self.score = 0
        self.steps_since_food = 0
        self.total_steps = 0
        self.done = False
        self._place_food()
        return self.features()

    def step(self, action: int) -> Tuple[float, bool]:
        if self.done:
            raise RuntimeError("Episode has ended; call reset() before stepping")
        if action not in (0, 1, 2):
            raise ValueError(f"invalid action {action}")
        self.total_steps += 1
        self.dir = (self.dir + TURN[action]) % 4
        head = self.body[0]
        new_head = self.board.next[head][self.dir]

        if new_head < 0:
            self.done = True
            return self._terminal_reward(), True

        ate = new_head == self.food
        tail = self.body[-1]
        if (self.occ_mask & self.board.bit[new_head]) and (ate or new_head != tail):
            self.done = True
            return self._terminal_reward(), True

        distance_before = self._manhattan(head) if self.config.reward_mode == "legacy" else 0

        self.body.appendleft(new_head)
        occ = self.occ_mask | self.board.bit[new_head]
        if ate:
            self.score += 1
            self.steps_since_food = 0
            self.occ_mask = occ
            self._place_food()
            if self.food < 0:  # board full: perfect game
                self.done = True
                return 5.0, True
            return 1.0, False

        old_tail = self.body.pop()
        if old_tail != new_head:
            occ &= ~self.board.bit[old_tail]
        self.occ_mask = occ
        self.steps_since_food += 1
        if self.steps_since_food > self.starve_limit:
            self.done = True
            return self._terminal_reward(), True

        if self.config.reward_mode == "legacy":
            distance_after = self._manhattan(new_head)
            return (0.02 if distance_after < distance_before else -0.02), False
        return 0.0, False

    def features(self) -> np.ndarray:
        body = self.body
        length = len(body)
        head, tail = body[0], body[-1]
        board = self.board

        # The tail cell becomes free on a non-growth move.
        occ_mask = self.occ_mask & ~board.bit[tail]
        free_mask = board.full_mask ^ occ_mask
        food_bit = board.bit[self.food]

        candidates = []
        candidate_bits = []
        for action in range(N_ACTIONS):
            cell = board.next[head][(self.dir + TURN[action]) % 4]
            if cell < 0 or (occ_mask & board.bit[cell]):
                candidates.append(-1)
                candidate_bits.append(0)
            else:
                candidates.append(cell)
                candidate_bits.append(board.bit[cell])

        distance_map = board.distances_to_targets(self.food, free_mask, candidate_bits)

        components: List[int] = []
        info = []
        distances = []
        for action in range(N_ACTIONS):
            cell = candidates[action]
            if cell < 0:
                info.append(None)
                distances.append(99999)
                continue
            bit = candidate_bits[action]
            component = 0
            for existing in components:
                if existing & bit:
                    component = existing
                    break
            if not component:
                component = board.flood(bit, free_mask)
                components.append(component)
            area = component.bit_count()
            tail_reachable = bool(component & board.bit[tail])
            food_distance = distance_map.get(bit, -1)
            info.append((area, tail_reachable, food_distance))
            distances.append(food_distance if food_distance >= 0 else 99999)

        best = min(distances)
        features: List[float] = []
        for action in range(N_ACTIONS):
            if info[action] is None:
                features += [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            else:
                area, tail_reachable, food_distance = info[action]
                features += [
                    0.0,
                    1.0 if tail_reachable else 0.0,
                    area / self.cells,
                    1.0 if area >= length else 0.0,
                    food_distance / self.cells if food_distance >= 0 else 1.0,
                    1.0 if (distances[action] == best and best < 99999) else 0.0,
                ]

        dx = self.food % self.n - head % self.n
        dy = self.food // self.n - head // self.n
        forward = dx * DX[self.dir] + dy * DY[self.dir]
        right = dx * DX[(self.dir + 1) % 4] + dy * DY[(self.dir + 1) % 4]
        features += [
            float(forward > 0),
            float(forward < 0),
            float(right > 0),
            float(right < 0),
            forward / self.n,
            right / self.n,
            length / self.cells,
        ]
        return np.asarray(features, dtype=np.float32)

    def render(self) -> str:
        grid = [["."] * self.n for _ in range(self.n)]
        for cell in self.body:
            grid[cell // self.n][cell % self.n] = "O"
        head = self.body[0]
        grid[head // self.n][head % self.n] = "@"
        if self.food >= 0:
            grid[self.food // self.n][self.food % self.n] = "*"
        return "Score %d\n%s" % (self.score, "\n".join(" ".join(row) for row in grid))

    def greedy_action(self) -> int:
        """Deterministic shortest-path action (used by tests and baselines)."""
        features = self.features()
        return int(np.argmax(features[5:18:6]))

    # ------------------------------------------------------------- internals
    def _place_food(self) -> None:
        occ = self.occ_mask
        free = [cell for cell in self.board.cell_ids if not (occ & self.board.bit[cell])]
        self.food = self.rng.choice(free) if free else -1

    def _terminal_reward(self) -> float:
        return -1.0

    def _manhattan(self, head: int) -> int:
        return abs(head % self.n - self.food % self.n) + abs(head // self.n - self.food // self.n)

    def potential(self, observation: np.ndarray) -> float:
        """Phi(s) = -shortest-path distance from head to food.

        Computed from the observation's per-action distance features, so it
        costs no additional BFS.  Phi depends only on the current state, which
        is the requirement for potential-based shaping to preserve the optimal
        policy (Ng, Harada & Russell, 1999).
        """
        if self.food < 0:
            return 0.0
        distances = observation[4:18:6]
        valid = distances[observation[0:18:6] < 0.5]
        if valid.size:
            return -float(valid.min() * self.cells)
        return -float(self._manhattan(self.body[0]) + self.n)


def evaluate_board_consistency(env: SnakeEnv) -> None:
    """Debug helper: verify bit occupancy matches the body exactly."""
    expected = 0
    for cell in env.body:
        expected |= env.board.bit[cell]
    assert env.occ_mask == expected, "occupancy bitboard out of sync with body"
