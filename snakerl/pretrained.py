"""Simple pretrained policy loading; weights-only checkpoints only."""
from importlib.resources import files
import torch
from .agent import DQNAgent
from .config import TrainConfig, EnvConfig
from .board_observation import encode_board

class Policy:
    def __init__(self, agent): self.agent=agent
    def act(self, env):
        observation = encode_board(env) if self.agent.config.model_type in ('conv', 'conv_context') else env.features()
        return self.agent.greedy_action(observation)

def load_pretrained(path=None, model_type='mlp', board_size=10, device='auto'):
    if model_type == 'mlp' and board_size != 10:
        raise ValueError('The bundled MLP is supported only for 10x10')
    if path is None:
        if model_type != 'mlp': raise ValueError('No trained conv weights are bundled; supply path')
        path=files('snakerl').joinpath('data/snake_final.pt')
    config=TrainConfig(model_type=model_type,device=device,env=EnvConfig(board_size=board_size))
    agent=DQNAgent(config)
    agent.load_weights(torch.load(path,map_location='cpu',weights_only=True))
    return Policy(agent)
