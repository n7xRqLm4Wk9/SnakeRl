import pytest
from snakerl.config import TrainConfig
from snakerl.trainer import Trainer


def test_update_credit_respects_non_multiple_interval(tmp_path):
    cfg = TrainConfig(num_envs=8, total_env_steps=120, warmup_transitions=1,
                      batch_size=1, buffer_capacity=200, train_every_transitions=12,
                      checkpoint_dir=str(tmp_path), eval_games=1, device='cpu',
                      eval_every_env_steps=999999, save_replay=False)
    trainer = Trainer(cfg, verbose=False)
    trainer.train()
    # With 3-step replay, the first batch of transitions is ready at step 24.
    assert trainer.agent.updates == 104 // 12
    assert trainer.update_credit == 104 % 12


def test_bad_update_interval_rejected(tmp_path):
    trainer = Trainer(TrainConfig(train_every_transitions=0, checkpoint_dir=str(tmp_path)), verbose=False)
    with pytest.raises(ValueError, match='positive'):
        trainer.train()
