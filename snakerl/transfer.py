"""Transfer the original linear conv policy into the nonlinear context head."""
import torch
from .model import ConvQNetwork, ConvContextQNetwork


def convert_conv_weights(old_weights, board_size=10, channels=32):
    """Return context-model weights with the same initial Q function.

    A ReLU pair implements z = relu(z) - relu(-z), exactly in real
    arithmetic. Trunk weights and old output bias are copied. The remaining
    hidden units have zero output weights. Floating point and tie-breaking can differ.
    """
    if channels < 2:
        raise ValueError('At least two hidden channels are required')
    old = ConvQNetwork(board_size, channels)
    old.load_state_dict(old_weights, strict=True)
    new = ConvContextQNetwork(board_size, channels)
    with torch.no_grad():
        new.stem.load_state_dict(old.stem.state_dict())
        new.block.load_state_dict(old.block.state_dict())
        new.head_hidden.bias[:2].zero_()
        new.head.weight.zero_()
        new.head.bias.copy_(old.head.bias)
        new.head_hidden.weight[0].copy_(old.head.weight[0])
        new.head_hidden.weight[1].copy_(-old.head.weight[0])
        new.head.weight[0, 0, 0, 0] = 1
        new.head.weight[0, 1, 0, 0] = -1
    return new.state_dict()
