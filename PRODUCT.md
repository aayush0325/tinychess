# TinyChess

An interactive research project for technical recruiters, ML engineers and chess
players. A visitor should be able to play a tiny chess transformer, see its
actual attention on the position, and check the experiments behind the claims.

## Platform

Web, including phone browsers. A downloadable report should stand on its own.

## Stack

Static HTML/CSS/JavaScript with in-browser inference, chosen for a low-friction
demo. Python/PyTorch for the research, Modal for training, Stockfish for reward
signals and evaluation. No cloud service required to play.

## Evidence

Compare matched 2D RoPE models with and without attack features and a separate
RL checkpoint. Keep the move decision search-free. Make legal masking clear,
distinguish attention from explanation, and qualify all strength estimates.
Show losses and uncertainty as well as successes. Provide replayable games.
