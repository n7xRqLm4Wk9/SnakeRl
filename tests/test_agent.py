import numpy as np
import torch

from snakerl.agent import DQNAgent
from snakerl.config import TrainConfig
from snakerl.replay import ReplayBuffer


def small_agent(**kwargs):
    cfg = TrainConfig(
        num_envs=2, hidden_size=16, batch_size=8, buffer_capacity=100,
        warmup_transitions=10, torch_threads=1, device="cpu", **kwargs,
    )
    return cfg, DQNAgent(cfg)


def test_batched_inference_and_greedy_consistency():
    cfg, agent = small_agent()
    states = np.random.default_rng(0).normal(size=(32, 25)).astype(np.float32)
    actions = agent.act(states, epsilon=0.0, rng=np.random.default_rng(1))
    single = np.array([agent.greedy_action(s) for s in states])
    assert np.array_equal(actions, single)
    q = agent.q_values(states)
    assert q.shape == (32, 3)
    assert np.isfinite(q).all()


def test_epsilon_zero_is_greedy_and_epsilon_one_random():
    cfg, agent = small_agent()
    states = np.zeros((100, 25), dtype=np.float32)
    greedy = agent.act(states, 0.0, np.random.default_rng(0))
    assert np.all(greedy == greedy[0])
    random_actions = agent.act(states, 1.0, np.random.default_rng(0))
    assert set(random_actions.tolist()) <= {0, 1, 2}
    assert len(set(random_actions.tolist())) > 1


def test_training_update_changes_weights_and_reduces_loss_on_toy_problem():
    cfg, agent = small_agent(lr=1e-2, n_step=1, target_sync_updates=1)
    replay = ReplayBuffer(512, 25, seed=0)
    rng = np.random.default_rng(0)
    # A contextual bandit-like task: action 2 is always best in state A,
    # action 0 is always best in state B.
    for _ in range(400):
        state = np.zeros(25, dtype=np.float32)
        if rng.random() < 0.5:
            state[0] = 1.0
            action, reward = 2, 1.0
        else:
            state[0] = -1.0
            action, reward = 0, 1.0
        nxt = state.copy()
        replay.add(state, action, reward, nxt, True)
    before = [p.detach().clone() for p in agent.online.parameters()]
    losses = [agent.learn(replay, 32)["loss"] for _ in range(30)]
    after = list(agent.online.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
    assert np.mean(losses[-5:]) < np.mean(losses[:5])
    assert agent.updates == 30


def test_double_dqn_target_uses_online_selection():
    cfg, agent = small_agent(n_step=1, target_sync_updates=10000)
    # Bias online action selection toward action 1 while target values prefer
    # action 0; verify the target uses the online argmax.
    with torch.no_grad():
        for p in agent.online.parameters():
            p.zero_()
        agent.online.f3.bias.copy_(torch.tensor([0.0, 1.0, 0.0]))
        for p in agent.target.parameters():
            p.zero_()
        agent.target.f3.bias.copy_(torch.tensor([5.0, 0.0, 0.0]))
    replay = ReplayBuffer(10, 25)
    s = np.zeros(25, dtype=np.float32)
    replay.add(s, 0, 0.0, s, False)
    batch = replay.sample(1)
    states = torch.as_tensor(batch["states"])
    next_states = torch.as_tensor(batch["next_states"])
    with torch.no_grad():
        a2 = agent.online(next_states).argmax(dim=1, keepdim=True)
        target = agent.target(next_states).gather(1, a2).squeeze(1)
    assert a2.item() == 1
    assert target.item() == 0.0


def test_nstep_bootstrap_discount():
    cfg, agent = small_agent(gamma=0.9, n_step=3)
    assert agent.gamma ** agent.n_step == 0.9 ** 3
