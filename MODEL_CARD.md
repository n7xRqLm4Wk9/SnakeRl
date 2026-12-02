# SnakeRL model card

## Released MLP

The included MLP uses 25 handcrafted board summaries and a 25→128→128→3 ReLU network with relative straight/right/left actions. It does **not** have full board awareness. The released weights are for plain 10×10 only. The weights are the final checkpoint from the best of three training seeds, selected on tuning games, and are not exactly reproducible by the current trainer because the seed-handling code was later corrected. Training used 3,000,064 aggregate transitions, Double DQN, three-step replay, target sync 250 updates, epsilon decay 500,000 transitions, 128 environments and potential-inspired reward shaping. The included checkpoint records the complete original configuration.

On 1,000 held-out fixed food/game seeds, 20,000,000 through 20,000,999, mean 80.271, median 85, standard deviation 15.905, completion rate (score 97) 6.0%, p10 57.9, under 50: 92 games, minimum 20, maximum 97, mean survival 1596.813. Training seeds: 3; this result is for the selected one, not their average. Full data: `experiments/final_holdout.json`. No performance claim is made for new board sizes, obstacles, or other game variants.

## Conv model

The experimental conv model receives a head-centred, facing-up board with nine channels: head, segment age, tail, food, walls/padding, free cells, reachability and normalized BFS distances to food and tail. Three scalars describe length/free, reachability and starvation progress. A residual fully-convolutional network combines local features at the three action-adjacent cells with a global pooling branch. Legal immediate moves are masked. Board-size-independent weights do not imply generalization: no conv model is released or evaluated yet. Current environment supports plain square boards, not obstacles. MLP is the only dependency-free Android model; conv NumPy inference is experimental.
