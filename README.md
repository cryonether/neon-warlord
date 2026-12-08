pipeline badge: https://github.com/cryonether/neon-warlord/actions

# Neon-Warlord

While the repository name is based on some game idea, this is actually mainly a playground
for trying out new technologies.

## Highlights

- **Quadruped Agent learned to walk with Reinforcement Learning**  
    Implementation: <filepath>  
    Demo: [https://cryonether.github.io/neon-warlord/](https://cryonether.github.io/neon-warlord/)  
- **Implementation of a SIMD Optimized Neural Network**  
    Maths: <filepath>  
    Implementation: <filepath>  
- **Implementation of a Multithreaded Reinforcement Learning Algorithm using PPO (Proximity Policy Optimization)**
    Maths: <filepath>  
    Implementation: <filepath>  
- **Implementation of Rigid Body Simulation with Extended Position Based Dynamics (XPBD) Physics**  
    Maths: <filepath>  
    Implementation: <filepath>  
- **Forward Rendering Pipeline using WGPU** (Runs local or in the browser using wasm-bindgen)  
    Implementation: <filepath>  

## Building

### Native

```bash
cargo build --release
```

### WebAssembly

```bash
wasm-pack build neon-warlord
```
