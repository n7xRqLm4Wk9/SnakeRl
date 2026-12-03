import numpy as np
import pytest
import torch
from collections import deque
from snakerl.board_observation import encode_board, fatal_mask, observation_size
from snakerl.config import EnvConfig, TrainConfig
from snakerl.env import SnakeEnv
from snakerl.agent import DQNAgent
from snakerl.numpy_conv import NumpyConv, export_numpy
from snakerl.trainer import Trainer


def test_board_shapes_and_rotation():
    env=SnakeEnv(EnvConfig(board_size=10)); env.reset(seed=23)
    original=encode_board(env)
    assert original.shape == (observation_size(10),)
    # Rotate the whole board clockwise and its direction; egocentric encoding stays identical.
    rotate=lambda c:(c%10)*10+(9-c//10)
    env.body=deque(map(rotate,env.body)); env.food=rotate(env.food); env.dir=(env.dir+1)%4
    rotated=encode_board(env)
    np.testing.assert_allclose(original,rotated)


def test_reflection_consistency():
    env=SnakeEnv(EnvConfig(board_size=10)); env.reset(seed=23)
    original=encode_board(env); n=env.n; s=2*n+1
    # Mirror across the snake's forward axis in world coordinates.
    # Starting direction is right, so reflect vertically.
    mirror=lambda c:(n-1-c//n)*n+c%n
    env.body=deque(map(mirror,env.body)); env.food=mirror(env.food)
    reflected=encode_board(env)
    a=original[:9*s*s].reshape(9,s,s); b=reflected[:9*s*s].reshape(9,s,s)
    np.testing.assert_allclose(a[:,:,::-1], b)
    np.testing.assert_allclose(original[-3:],reflected[-3:])


def test_mask_wall_and_tail():
    e=SnakeEnv(EnvConfig(board_size=4)); e.reset(seed=3)
    e.body=deque([1,5,4,0]); e.dir=0; e.food=15
    e.occ_mask=sum(e.board.bit[c] for c in e.body)
    mask=fatal_mask(encode_board(e)[None],4)[0]
    # Forward is wall, right is free, left is vacating tail.
    assert mask.tolist() == [False,True,True]


def test_conv_torch_numpy_parity_and_sizes(tmp_path):
    for n in (4,10,12):
        cfg=TrainConfig(model_type='conv',env=EnvConfig(board_size=n),device='cpu')
        agent=DQNAgent(cfg); env=SnakeEnv(cfg.env); env.reset(seed=8)
        obs=encode_board(env); path=tmp_path/f'{n}.npz'; export_numpy(agent.online,path)
        np.testing.assert_allclose(agent.q_values(obs[None]),NumpyConv(path,n).q_values(obs),atol=1e-5)
        assert agent.q_values(obs[None]).shape == (1,3)


def test_init_weights_for_both_and_training_smoke(tmp_path):
    for kind in ('mlp','conv'):
        cfg=TrainConfig(model_type=kind, num_envs=4, total_env_steps=48, batch_size=4,
                        buffer_capacity=64,warmup_transitions=4,train_every_transitions=8,
                        checkpoint_dir=str(tmp_path/kind),eval_games=1,device='cpu')
        base=DQNAgent(cfg); path=tmp_path/f'{kind}.pt'; torch.save(base.online.state_dict(),path)
        tr=Trainer(cfg,init_weights=str(path),verbose=False)
        for a,b in zip(base.online.parameters(),tr.agent.online.parameters()): assert torch.equal(a,b)
        tr.train(); assert tr.agent.updates > 0
        assert (tmp_path/kind/'best.pt').exists()
        with pytest.raises(ValueError): Trainer(cfg,resume=True,init_weights=str(path))


def test_context_head_allows_global_scalar_to_change_action_preference():
    """Nonlinearity makes shared context interact with different local inputs."""
    from snakerl.model import ConvContextQNetwork
    import torch.nn.functional as F
    model = ConvContextQNetwork(board_size=4, channels=2)
    with torch.no_grad():
        model.head_hidden.weight.zero_(); model.head_hidden.bias.zero_()
        model.head.weight.zero_(); model.head.bias.zero_()
        model.head_hidden.weight[0, 0, 0, 0] = 1.0  # local feature
        model.head_hidden.weight[0, 4, 0, 0] = 1.0  # common scalar
        model.head_hidden.bias[0] = -1.0
        model.head.weight[0, 0, 0, 0] = 1.0
        x = torch.zeros(1, 7, 1, 2)
        x[0, 0, 0, 1] = 1.0
        q0 = model.head(F.relu(model.head_hidden(x)))[0, 0, 0]
        x[:, 4] = 1.0
        q1 = model.head(F.relu(model.head_hidden(x)))[0, 0, 0]
        assert (q0[1] - q0[0]).item() == 0
        assert (q1[1] - q1[0]).item() == 1


def test_context_numpy_parity_training_and_old_checkpoint_rejected(tmp_path):
    cfg = TrainConfig(model_type='conv_context', num_envs=4, total_env_steps=48,
                      batch_size=4, buffer_capacity=64, warmup_transitions=4,
                      train_every_transitions=8, checkpoint_dir=str(tmp_path),
                      eval_games=1, device='cpu')
    trainer = Trainer(cfg, verbose=False)
    trainer.train()
    env = SnakeEnv(cfg.env); env.reset(seed=10)
    obs = encode_board(env); path = tmp_path / 'context.npz'
    export_numpy(trainer.agent.online, path)
    np.testing.assert_allclose(trainer.agent.q_values(obs[None]), NumpyConv(path).q_values(obs), atol=1e-5)
    from snakerl import load_pretrained
    policy = load_pretrained(tmp_path / 'best.pt', model_type='conv_context', device='cpu')
    assert policy.act(env) in (0, 1, 2)
    old = DQNAgent(TrainConfig(model_type='conv', device='cpu'))
    with pytest.raises(RuntimeError):
        trainer.agent.load_weights(old.online.state_dict())


def test_conv_transfer_matches_raw_q_masked_actions_and_numpy(tmp_path):
    from snakerl.model import ConvQNetwork, ConvContextQNetwork
    from snakerl.transfer import convert_conv_weights
    torch.manual_seed(7)
    old = ConvQNetwork()
    new = ConvContextQNetwork()
    new.load_state_dict(convert_conv_weights(old.state_dict()))
    env = SnakeEnv(seed=91)
    observations = []
    env.reset(seed=91)
    for _ in range(100):
        observations.append(encode_board(env))
        if env.step(env.rng.randrange(3))[1]: env.reset()
    x = torch.tensor(np.stack(observations))
    with torch.no_grad():
        before, after = old(x).numpy(), new(x).numpy()
    np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-6)
    mask = fatal_mask(x.numpy(), 10)
    mask[~mask.any(axis=1)] = True
    assert np.array_equal(np.where(mask, before, -1e9).argmax(1),
                          np.where(mask, after, -1e9).argmax(1))
    path = tmp_path/'transfer.npz'
    export_numpy(new,path)
    np.testing.assert_allclose(NumpyConv(path).q_values(x.numpy()),
                               np.where(mask, after, -1e9), rtol=1e-5, atol=1e-6)
