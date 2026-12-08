[![Build Status](https://img.shields.io/github/actions/workflow/status/cryonether/neon-warlord/rust.yml?branch=main)](https://github.com/cryonether/neon-warlord/actions)

# Neon-Warlord

While the repository name is based on some game idea, this is actually mainly a playground
for trying out new technologies.

![neon-warlord/doc/demo.png](neon-warlord/doc/demo.png)

## Highlights

- **Quadruped Agent learned to walk with Reinforcement Learning**  
    Implementation: [neon-warlord/src/gym_simulation/gym/gym_dog.rs](neon-warlord/src/gym_simulation/gym/gym_dog.rs)  
    Demo: [https://cryonether.github.io/neon-warlord/](https://cryonether.github.io/neon-warlord/)  

- **Implementation of a SIMD Optimized Neural Network**  
    Math: [neon-warlord/doc/NeuralNetwork.jpg](neon-warlord/doc/NeuralNetwork.jpg)  
    Implementation: [neon-warlord/src/reinforcement_learning/neural_network_simd.rs](neon-warlord/src/reinforcement_learning/neural_network_simd.rs) 

- **Implementation of a Multithreaded Reinforcement Learning Algorithm using PPO (Proximity Policy Optimization)**
    Math: [neon-warlord/doc/Ppo_0.jpg](neon-warlord/doc/Ppo_0.jpg)  
    Implementation: [neon-warlord/src/reinforcement_learning/ppo.rs](neon-warlord/src/reinforcement_learning/ppo.rs)

- **Implementation of Rigid Body Simulation with Extended Position Based Dynamics (XPBD) Physics**  
    Math: [neon-warlord/doc/PBDBodies.pdf](neon-warlord/doc/PBDBodies.pdf)  
    Implementation: [neon-warlord/src/physics/xpbd.rs](neon-warlord/src/physics/xpbd.rs) 

- **Forward Rendering Pipeline using WGPU** (Runs local or in the browser using wasm-bindgen)  
    Implementation: [forward-renderer/src/forward_renderer.rs](forward-renderer/src/forward_renderer.rs) 

## Building

### Native

```bash
cargo build --release
```

### WebAssembly

```bash
wasm-pack build neon-warlord
```
