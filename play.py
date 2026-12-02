"""Play a 10x10 game with dependency-free Android MLP JSON weights."""
import argparse
from pathlib import Path
from android.snake_runner import Runner, play

def main():
    p=argparse.ArgumentParser()
    p.add_argument('weights', nargs='?', default=str(Path(__file__).parent/'artifacts'/'snake_final.json'))
    p.add_argument('--seed', type=int, default=0)
    args=p.parse_args()
    print('score:', play(Runner.from_json(args.weights), seed=args.seed))
if __name__ == '__main__': main()
