"""SnakeRL training and policy interfaces."""
def load_pretrained(*args, **kwargs):
    from .pretrained import load_pretrained as load
    return load(*args, **kwargs)
