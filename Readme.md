<!-- Pseudo-Code -->
<!-- initialize Q-network and target network
replay_buffer = []
for episode in episodes:
    state = env.reset(random_position_by_curriculum)
    done = False
    while not done:
        legal = env.legal_mask(state)
        if random() < epsilon:
            action = random_legal()
        else:
            q_values = Q(state)
            action = argmax(q_values with mask)
        next_state, reward, done, info = env.step(action)
        store transition in replay_buffer
        sample minibatch and update Q-network
        periodically update target network
    anneal epsilon -->


# KRK-RL — Simplified README (College Submission)

**Project:** KRK-RL — King & Rook vs King Reinforcement Learning
**Author:** SARVAN SRI SAI (replace with your name)
**Course:** (add course name) — (add semester/year)
**Supervisor:** (add name)

---

## 1. Project Summary (short)

This project builds a Reinforcement Learning agent that learns to checkmate a lone king in the classical chess endgame **King + Rook vs King (KRK)**. The environment is a focused 8×8 chess simulator with only three pieces. The agent learns using a DQN baseline (policy-gradient / AlphaZero skeletons are included for extension). The aim is to demonstrate core RL ideas (state/action design, masking illegal moves, self-play, curriculum) in a compact, verifiable setup.

---

## 2. Learning Objectives

* Implement a correct, minimal chess environment for the KRK endgame.
* Train an RL agent (DQN) that achieves consistent checkmates.
* Measure and report learning curves (win-rate, average moves to mate).
* Observe emergent tactics (rook cutting, king opposition, corner mate).
* Provide reproducible code and instructions suitable for evaluation.

---

## 3. Environment & Rules (concise)

* Board: standard 8×8.
* Pieces: White — King (WK) and Rook (WR). Black — King (BK).
* Legal rules enforced:

  * King adjacency restriction (kings cannot be adjacent).
  * Rook moves along ranks/files, cannot jump.
  * No castling, promotions, en-passant (not applicable).
  * Checkmate, stalemate, threefold repetition (simple detection), and move limit handled.
* Turn-based play (White moves first by default).
* Action encoding: 64×64 fixed action space (from-square × to-square = 4096). Illegal moves are masked.

---

## 4. Reward Design

* **+100** for checkmate (White wins).
* **-1** per move to encourage fast mates.
* **-100** for stalemate, repetition, illegal moves, or exceeding move limit.

---

## 5. Implementation (files included)

Top-level structure:

```
krk_rl/
├── env/        # KRK environment + utilities
├── agents/     # DQN (implemented), PPO/AlphaZero (skeletons)
├── train/      # Training scripts (train_dqn.py, train_ppo.py)
├── eval/       # Evaluation tools
├── viz/        # Rendering & plotting
├── models/     # saved checkpoints (created by training)
├── requirements.txt
└── README.md   # this file
```

Key files to inspect:

* `env/krk_env.py` — environment API: `reset()`, `step(action)`, `legal_actions()`, `render()`.
* `agents/dqn_agent.py` — DQN network, replay buffer, training update.
* `train/train_dqn.py` — entry point to train a DQN agent.
* `viz/plots.py` & `viz/render.py` — plotting and board rendering utilities.

---

## 6. Setup & Run (minimal)

1. Create a Python environment (recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux / macOS
   venv\Scripts\activate      # Windows
   ```
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
3. Run training (example):

   ```bash
   python train/train_dqn.py
   ```

   * Training produces a saved model `models/dqn_net.pt` and `training_plots.png`.
4. Evaluate a saved model:

   ```python
   from eval.evaluator import evaluate
   import torch
   from agents.dqn_agent import DQNAgent

   agent = DQNAgent()
   agent.net.load_state_dict(torch.load("models/dqn_net.pt"))
   print(evaluate(agent.net, n_games=100))
   ```

---

## 7. Expected Outcomes (for assessment)

* The trained DQN agent should reliably deliver checkmate from a variety of legal start positions with a high win-rate (improves during training).
* Learning curves (reward/loss/success rate) are provided in `training_plots.png`.
* Qualitative demonstration: saved example games showing rook cutting and the use of king opposition.

---

## 8. Evaluation Criteria (suggested)

* **Correctness:** Environment enforces chess legality (king adjacency, checkmate/stalemate detection).
* **Learning:** Agent reaches > X% win-rate (tune X according to training budget; e.g., 60–80% over 100 evaluation games).
* **Efficiency:** Reasonable training time on CPU/GPU; sample complexity reported.
* **Reproducibility:** Clear instructions, saved checkpoints, and scripts to reproduce experiments.
* **Report/Presentation:** Brief write-up of findings and at least 3 example games demonstrating learned strategy.

---

## 9. Extensions (optional, for extra credit)

* Implement full AlphaZero loop: neural net + MCTS self-play.
* Add curriculum: start from easy mate positions and progress to random legal positions.
* Train a black adversary (symmetry) or use an archive of past policies to improve robustness.
* Improve repetition detection with Zobrist hashing.
* Provide a web UI to play against trained agent.

---

## 10. Academic Integrity / Acknowledgements

* This project builds on standard RL and chess endgame concepts (no external datasets required).
* Acknowledge any collaborators or code sources if added.

---

## 11. Contact

Author: SARVAN SRI SAI
Email: (add your email)
GitHub: (add your GitHub repo link)

---

## 12. License

MIT License — feel free to copy and adapt for coursework.

---

If you want, I can:

* Produce a 1-page PDF summary formatted for printing.
* Generate a short demo script that plays and saves 5 trained games as PGN-like move lists for submission.
  Tell me which next.
