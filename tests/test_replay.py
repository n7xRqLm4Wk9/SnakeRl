import numpy as np
import pytest

from snakerl.replay import NStepAccumulator, ReplayBuffer


def test_replay_add_and_sample_shapes():
    buffer = ReplayBuffer(16, n_features=4, seed=0)
    for i in range(10):
        buffer.add(np.full(4, i), i % 3, float(i), np.full(4, i + 1), False)
    assert len(buffer) == 10
    batch = buffer.sample(8)
    assert batch["states"].shape == (8, 4)
    assert batch["actions"].shape == (8,)
    assert batch["rewards"].dtype == np.float32
    assert batch["dones"].shape == (8,)


def test_replay_ring_wrap_and_capacity():
    buffer = ReplayBuffer(5, n_features=2)
    for i in range(12):
        buffer.add(np.array([i, i]), 0, i, np.array([i + 1, i + 1]), False)
    assert len(buffer) == 5
    assert buffer.index == 2
    assert set(buffer.states[:, 0].tolist()) == {7, 8, 9, 10, 11}


def test_replay_batch_wrap_matches_individual_add():
    a = ReplayBuffer(8, n_features=2, seed=1)
    b = ReplayBuffer(8, n_features=2, seed=1)
    states = np.arange(30, dtype=np.float32).reshape(15, 2)
    for i in range(15):
        a.add(states[i], i % 3, i, states[i], False)
    b.add_batch(states, np.arange(15) % 3, np.arange(15, dtype=np.float32),
                states, np.zeros(15, dtype=np.float32))
    assert np.array_equal(a.states, b.states)
    assert np.array_equal(a.actions, b.actions)
    assert a.index == b.index and a.size == b.size


def test_replay_save_and_restore():
    a = ReplayBuffer(20, n_features=3, seed=2)
    for i in range(15):
        a.add(np.full(3, i), i % 3, i, np.full(3, i + 1), i % 7 == 0)
    state = a.state_dict()
    b = ReplayBuffer(20, n_features=3, seed=99)
    b.load_state_dict(state)
    assert b.index == a.index and b.size == a.size
    assert np.array_equal(a.states, b.states)
    assert np.array_equal(a.next_states, b.next_states)
    # Restored RNG continues the same sequence.
    assert np.array_equal(a.sample(32)["actions"], b.sample(32)["actions"])


def test_replay_cannot_restore_larger_buffer():
    a = ReplayBuffer(10, n_features=2)
    for i in range(10):
        a.add(np.zeros(2), 0, 0, np.zeros(2), False)
    b = ReplayBuffer(5, n_features=2)
    with pytest.raises(ValueError):
        b.load_state_dict(a.state_dict())


def test_nstep_no_cross_episode_leakage():
    acc = NStepAccumulator(num_envs=1, n_step=3, gamma=0.9)
    s = np.zeros(2, dtype=np.float32)
    assert acc.add(0, s, 0, 1.0, s, False) == []
    assert acc.add(0, s, 1, 1.0, s, False) == []
    ready = acc.add(0, s, 2, 1.0, s, True)
    assert len(ready) == 3
    # First transition: 1 + .9*1 + .9^2*1, done=True, terminal next state.
    state, action, reward, next_state, done = ready[0]
    assert action == 0
    assert reward == pytest.approx(1 + 0.9 + 0.81)
    assert done is True
    # No pending transitions after terminal flush.
    assert acc.add(0, s, 0, 1.0, s, False) == []
    assert len(acc.buffers[0]) == 1


def test_nstep_regular_stride():
    acc = NStepAccumulator(num_envs=2, n_step=3, gamma=0.5)
    s = np.zeros(2, dtype=np.float32)
    out = []
    for t in range(6):
        out.extend(acc.add(0, s, t, 1.0, s, False))
    assert len(out) == 4
    assert out[0][1] == 0
    assert out[0][2] == pytest.approx(1 + 0.5 + 0.25)
    assert out[-1][1] == 3


def test_nstep_reset_env_discards_pending():
    acc = NStepAccumulator(num_envs=1, n_step=3, gamma=0.9)
    s = np.zeros(2, dtype=np.float32)
    acc.add(0, s, 0, 1.0, s, False)
    acc.reset_env(0)
    assert len(acc.buffers[0]) == 0
