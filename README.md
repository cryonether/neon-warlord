[![Build Status](https://img.shields.io/github/actions/workflow/status/cryonether/neon-warlord/rust.yml?branch=main)](https://github.com/cryonether/neon-warlord/actions)

# Neon-Warlord

A performance-focused playground project demonstrating advanced systems programming in Rust, spanning machine learning, GPU rendering, physics simulation, and high-performance computing.

Demo: [https://cryonether.github.io/neon-warlord/](https://cryonether.github.io/neon-warlord/)

![neon-warlord/doc/demo.png](neon-warlord/doc/demo.png)

## Key Technical Achievements

- **Reinforcement Learning from Scratch**  
  Implemented multiple RL algorithms (PPO, DQN, Q-Learning, NEAT) without relying on external ML frameworks. Built a quadruped agent that learned to walk through reward-based training.  
  Implementation: [neon-warlord/src/reinforcement_learning/](neon-warlord/src/reinforcement_learning/)

- **SIMD-Optimized Neural Network Engine**  
  Custom neural network with SIMD intrinsics for matrix operations. Includes Adam/SGD optimizers, custom backpropagation, and safetensors export for ecosystem interoperability.  
    Implementation: [neon-warlord/src/reinforcement_learning/neural_network_simd.rs](neon-warlord/src/reinforcement_learning/neural_network_simd.rs) 

- **Multithreaded PPO Training Pipeline**  
  Parallelized reinforcement learning training using worker threads for experience collection and network updates.  
    Implementation: [neon-warlord/src/reinforcement_learning/ppo.rs](neon-warlord/src/reinforcement_learning/ppo.rs)

- **GPU Forward Rendering Pipeline (WGPU)**  
  Modern graphics pipeline with instanced rendering, depth buffering, and WGSL shaders. Runs on native hardware and in the browser via WebAssembly.  
    Implementation: [forward-renderer/src/forward_renderer.rs](forward-renderer/src/forward_renderer.rs) 

- **Physics Engine with XPBD Solver**  
  Rigid body simulation using Extended Position Based Dynamics with iterative constraint solving.  
  Implementation: [neon-warlord/src/physics/xpbd.rs](neon-warlord/src/physics/xpbd.rs)

## Technical Stack

- **Language**: Rust (native + WebAssembly)
- **Graphics**: WGPU
- **Performance**: SIMD intrinsics, multithreading, triple buffering
- **ML/AI**: Custom neural network implementations, reinforcement learning algorithms
- **Physics**: Numerical methods, iterative solvers
- **Build**: Cargo, wasm-pack, GitHub Actions CI

## Building

### Native

```bash
cargo build --release
```

### WebAssembly

```bash
wasm-pack build neon-warlord --target web
```

