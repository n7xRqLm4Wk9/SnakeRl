# Mahoraga vs Sukuna — environment and phone prototype

Personal project, no anime/game assets. This first milestone contains a deterministic integer-frame fight simulator, wheel, Sukuna domain, scripted opponents and a playable browser prototype. **Mahoraga is scripted: no RL model has been trained.** PPO/GRU, feedforward baseline, league self-play, promotion, imitation, formal evaluation, model export and Colab notebook are **not implemented**. No claims about learned adaptation or game strength are made.

## Run and test
From repository root, Python 3.10+ and Node are sufficient:

```sh
python -m unittest discover -s mahoraga_fight/tests -v
python -m mahoraga_fight render --style domain_heavy
python -m mahoraga_fight play
python -m http.server 8000 --directory mahoraga_fight/docs
```
Open `http://localhost:8000/` on the computer running the server. Training/evaluation CLI commands explicitly report that RL is not implemented. On the phone, use an HTTPS deployed site (see below). The deterministic episode has no stochastic dynamics yet; seed is recorded but currently does not change gameplay. `FightEnv` offers Gymnasium-like reset/step signatures, not a registered Gymnasium environment or RL-ready observation vector.

## Rules
Actions are wait, left, right, jump, light/slash, heavy/cleave, ranged, block, dodge, grab, domain. Both fighters can grab; only Sukuna can cast domain. Attacks are immediate on action frame, then cooldown; blocked non-grabs do 25% damage, dodge avoids normal hits. Wheel counters increase on actual hits; resistance starts on the **next** hit once threshold reached. Domain has a separate, higher threshold. Optional decay reduces counters. Domain wind-up is interruptible, burst ignores blocking and dodge, but only hits within range; cast uses full energy and has cooldown and recovery. The arena uses integer coordinates and 30 fixed simulation frames per second.

Seven training-designated scripted styles and two held-out styles exist, but they have **not** been used for training. Parity tests replay one seeded action sequence in Python and JS and compare each state; this is not proof of equivalence in every possible situation. Config values are adjustable in Python and in the JS engine API; the UI uses defaults.

## Publish and install
GitHub Pages can only publish a repository root `/docs` folder or an Actions artifact, not this nested folder directly. To keep this project separate, set up a **GitHub Actions Pages deploy** whose build uploads `mahoraga_fight/docs` as the Pages artifact, and enable Pages → Build and deployment → Source: GitHub Actions. Such a workflow must be placed in the repository's root `.github/workflows` and is intentionally not created here because this milestone must remain in the separate folder. Deploy the desired branch explicitly. The resulting site is public to anyone with its link. `noindex` and `robots.txt` discourage indexing but do not provide privacy.

1. Visit the HTTPS Pages URL on your phone after deploying.
2. iOS: Safari → Share → Add to Home Screen. Android: Chrome menu → Install app/Add to Home Screen.
3. Rotate to landscape. Controls are Sukuna; pause/reset are at the top. Export logs downloads JSON. Logs are stored locally on the device, not sent to a server; private browsing or storage clearing can erase them. Active matches autosave approximately every second. Browser storage limits may prevent logging and are reported where possible.

Offline shell uses a versioned service worker and placeholder weights JSON. No trained weights or JS neural-network inference exist yet. iOS/Android install and offline behavior have not been tested on real devices.
