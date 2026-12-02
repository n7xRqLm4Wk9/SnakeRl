import random

import numpy as np
import pytest

from snakerl.config import EnvConfig
from snakerl.env import N_ACTIONS, N_FEATURES, SnakeEnv, evaluate_board_consistency


def make_env(mode="none", seed=0):
    return SnakeEnv(EnvConfig(reward_mode=mode), seed=seed)


def test_reset_dimensions_and_initial_state():
    env = make_env()
    obs = env.reset()
    assert obs.shape == (N_FEATURES,)
    assert obs.dtype == np.float32
    assert np.isfinite(obs).all()
    assert len(env.body) == 3
    assert env.food not in env.body
    assert env.dir == 1
    assert env.score == 0


def test_food_never_spawns_inside_snake():
    for seed in range(200):
        env = make_env(seed=seed)
        env.reset()
        for _ in range(100):
            assert env.food not in env.body
            _, done = env.step(env.rng.randrange(N_ACTIONS))
            evaluate_board_consistency(env)
            if done:
                break


def test_determinism_by_seed():
    a = make_env(seed=42)
    b = make_env(seed=42)
    sa, sb = a.reset(), b.reset()
    assert np.array_equal(sa, sb)
    for _ in range(200):
        action = a.rng.randrange(N_ACTIONS)
        ra, da = a.step(action)
        rb, db = b.step(action)
        assert (ra, da) == (rb, db)
        assert a.food == b.food
        assert list(a.body) == list(b.body)
        if da:
            break


def test_no_direct_reversal():
    env = make_env()
    env.reset()
    # Facing right, action 1 turns down; action 2 turns up. Neither reverses.
    env.step(1)
    assert env.dir == 2
    env.step(2)
    assert env.dir == 1  # left turn from down faces right, never left


def test_wall_collision_terminal():
    env = make_env(seed=1)
    env.reset()
    env.body.clear()
    env.body.extend([5, 4, 3])
    env.dir = 3  # left, towards wall
    env.occ_mask = 0
    for cell in env.body:
        env.occ_mask |= env.board.bit[cell]
    reward, done = env.step(0)
    assert done
    assert reward == -1.0


def test_self_collision_terminal():
    env = make_env(seed=1)
    env.reset()
    # U-shaped body where moving straight enters the neck.
    env.body.clear()
    env.body.extend([45, 44, 54, 55, 46])
    env.dir = 0
    env.occ_mask = 0
    for cell in env.body:
        env.occ_mask |= env.board.bit[cell]
    reward, done = env.step(2)  # turn into body
    assert done
    assert reward == -1.0


def test_tail_cell_is_safe_when_not_growing():
    env = make_env(seed=3)
    env.reset()
    env.body.clear()
    env.body.extend([55, 54, 44, 45])
    env.dir = 1  # right
    env.occ_mask = 0
    for cell in env.body:
        env.occ_mask |= env.board.bit[cell]
    # Turning left from right heads up to 45? no: action 2 -> up -> 45 (tail).
    reward, done = env.step(2)
    assert not done
    assert list(env.body) == [45, 55, 54, 44]
    evaluate_board_consistency(env)


def test_growth_increases_length_and_score():
    env = make_env(seed=0)
    env.reset()
    env.food = 56  # directly right of head 55
    length = len(env.body)
    reward, done = env.step(0)
    assert not done
    assert env.score == 1
    assert len(env.body) == length + 1
    assert env.food not in env.body


def test_starvation_terminal():
    env = make_env(seed=0)
    env.starve_limit = 3
    env.reset()
    # Walk in a safe loop without eating by moving straight then turning.
    done = False
    for action in [0, 1, 0, 1, 0, 1, 0, 1]:
        _, done = env.step(action)
        if done:
            break
    assert done


def test_observation_respects_collision_and_ranges():
    env = make_env(seed=11)
    obs = env.reset()
    assert np.all((obs >= -1.0) & (obs <= 1.0))
    # One-hot collision blocks are finite.
    for i in range(3):
        assert obs[i * 6] in (0.0, 1.0)


def test_potential_is_state_only_and_exact_distance():
    env = make_env(seed=4)
    obs = env.reset()
    for _ in range(100):
        head, tail = env.body[0], env.body[-1]
        occ = env.occ_mask & ~env.board.bit[tail]
        free = env.board.full_mask ^ occ
        distance = env.board.distances_to_targets(
            env.food, free, [env.board.bit[head]]
        ).get(env.board.bit[head], -1)
        if distance >= 0:
            assert env.potential(obs) == pytest.approx(-distance)
        action = env.rng.randrange(N_ACTIONS)
        _, done = env.step(action)
        obs = env.features()
        if done:
            break


def test_board_full_is_terminal():
    env = make_env(seed=2)
    env.reset()
    # Force the snake to occupy every cell except food.
    env.body.clear()
    env.body.extend(range(env.cells))
    env.occ_mask = env.board.full_mask
    env.food = 0
    env.dir = 1
    # Directly exercise food placement when no free cell exists.
    env._place_food()
    assert env.food == -1


def test_cannot_step_after_terminal_until_reset():
    env = make_env(seed=2)
    env.reset()
    while True:
        _, done = env.step(0)
        if done:
            break
    with pytest.raises(RuntimeError, match='reset'):
        env.step(0)
    env.reset()
    env.step(0)


def test_parallel_base_seed_controls_initial_games():
    from snakerl.vecenv import ParallelSnakeEnv
    cfg = EnvConfig(seed=0)
    first = ParallelSnakeEnv(4, cfg, base_seed=123)
    second = ParallelSnakeEnv(4, cfg, base_seed=123)
    third = ParallelSnakeEnv(4, cfg, base_seed=999)
    assert np.array_equal(first.reset(), second.reset())
    assert not np.array_equal(first.reset(), third.reset())
