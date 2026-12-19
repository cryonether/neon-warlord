[![Build Status](https://img.shields.io/github/actions/workflow/status/cryonether/neon-warlord/rust.yml?branch=main)](https://github.com/cryonether/neon-warlord/actions)

# Neon-Warlord

Exploratory software project for reinforcement learning. Featuring a quadruped agent learning to walk through reward based training.

Demo: [https://cryonether.github.io/neon-warlord/](https://cryonether.github.io/neon-warlord/)

![neon-warlord/doc/demo.png](neon-warlord/doc/demo.png)

## Features

- **Various Reinforcement Learning Algorithms**  
  Implemented multiple reinforcement learning algorithms (PPO, DQN, Q-Learning, NEAT) without using external ML frameworks.

- **Neural Network**  
  Implemented of a neural network from scratch, SIMD optimized using the 'wide' crate. 

- **Multithreaded PPO Training**   
  Implemented Proximity Policy Optimization (PPO), an Actor-Critic based reinforcement algorithm with multithreaded experience collection and multithreaded PPO training.

- **Physics Engine**  
  Implemented a rigid body simulation using Extended Position Based Dynamics (XPBD) with iterative constraint solving.

- **Rendering Pipeline**  
  Implemented a modern graphics pipeline using WGPU. Runs native or in a web browser via WebAssembly.

## Building

### Native

```bash
cargo build --release
```

### WebAssembly

```bash
wasm-pack build neon-warlord --target web
```

