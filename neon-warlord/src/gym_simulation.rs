//! Uses Ppo to estimate a value function for different environments

pub mod graph_lines;
pub mod gym;
mod gym_worker;
pub mod neural_network_drawer;
pub mod verlet_physics_drawer;
pub mod worker_thread_2;
pub mod gait;

#[allow(unused)]
use std::{collections::VecDeque, iter::zip, path::Path};

use forward_renderer::to_rgb;
use wgpu_renderer::performance_monitor::{Fps, watch::Watch};

#[allow(unused)]
use crate::{
    gym_simulation::{
        graph_lines::{GraphLines, GraphLinesDrawer},
        gym::Gym,
        gym_worker::GymWorker,
        worker_thread_2::WorkerThread2,
    },
    physics_simulation_v3_drawer::DrawerObjects,
    print_color::{color::PrintColor, print_color},
    reinforcement_learning::{
        neural_network_simd::{
            activation_function::activation_tan_h::ActivationTanH,
            safetensors_exporter::{export_ppo, import_ppo_bytes},
        },
        ppo::Ppo,
    },
    triple_buffer, worker_thread,
};

pub const WATCH_POINTS_SIZE: usize = 10;
type Vec3 = cgmath::Vector3<f32>;

/// Uses Ppo to estimate a value function for different environments
#[allow(dead_code)]
pub struct GymSimulation<
    const INPUTS: usize,
    const OUTPUTS: usize,
    const NEURONS: usize,
    const LAYERS: usize,
    const RESIDUAL: bool,
    ENV: Gym<INPUTS, OUTPUTS>,
> where
    ENV: std::clone::Clone,
{
    // Physics
    ticks: u64,

    ppo: Ppo<INPUTS, OUTPUTS, NEURONS, LAYERS, RESIDUAL, ActivationTanH>,

    gym_worker: Vec<Option<Box<GymWorker<INPUTS, OUTPUTS, NEURONS, LAYERS, RESIDUAL, ENV>>>>,
    gym_worker_thread:
        Vec<WorkerThread2<GymWorker<INPUTS, OUTPUTS, NEURONS, LAYERS, RESIDUAL, ENV>>>,

    graph_actor_loss: GraphLines<1>,
    graph_critic_loss: GraphLines<1>,
    graph_actions: GraphLines<OUTPUTS>,
    graph_mean_actions: GraphLines<OUTPUTS>,
    graph_reward: GraphLines<1>,
    graph_inputs: GraphLines<INPUTS>,

    drawer_graph_actor_loss: GraphLinesDrawer<1>,
    drawer_graph_critic_loss: GraphLinesDrawer<1>,
    drawer_graph_actions: GraphLinesDrawer<OUTPUTS>,
    drawer_graph_mean_actions: GraphLinesDrawer<OUTPUTS>,
    drawer_graph_reward: GraphLinesDrawer<1>,
    drawer_graph_inputs: GraphLinesDrawer<INPUTS>,

    env: ENV,
    _steps: u64,
    episode: u64,

    reward_sum_long: f32,
    reward_sum_super_long: f32,

    // Debug
    ups: Fps,
    last_render_time: instant::Instant,
    watch_ups: Watch<WATCH_POINTS_SIZE>,
}

impl<
    const INPUTS: usize,
    const OUTPUTS: usize,
    const NEURONS: usize,
    const LAYERS: usize,
    const RESIDUAL: bool,
    ENV: Gym<INPUTS, OUTPUTS>,
> GymSimulation<INPUTS, OUTPUTS, NEURONS, LAYERS, RESIDUAL, ENV>
where
    ENV: std::clone::Clone + Send + 'static,
{
    pub fn new(mut env: ENV, bytes: &[u8]) -> Self {
        // agent 0
        let pos = Vec3::new(0.0, 0.0, 2.0);

        let nr_ppo_threads = 16;
        let nr_gym_threads = 16;

        let pos_graph_actor_loss = pos + Vec3::new(-7.2, 1.0, 2.2);
        let pos_graph_critic_loss = pos + Vec3::new(-7.2, 1.0, 0.0);
        let pos_graph_actions = pos + Vec3::new(-2.0, 1.0, 2.2);
        let pos_graph_mean_actions = pos + Vec3::new(-2.0, 1.0, 0.0);
        let pos_graph_quality = pos + Vec3::new(2.2, 1.0, 0.0);

        let pos_graph_inputs = pos + Vec3::new(2.2, 1.0, 2.2);

        // let pos_env = pos + Vec3::new(2.0, -0.5, 1.0);
        let pos_env = Vec3::new(2.0, -0.5, 0.0);

        let scale = 0.1;

        let mut ppo = Ppo::new(0, nr_ppo_threads);

        // load old model
        let mut episode: u64 = 0;
        if !bytes.is_empty() {
            let res = import_ppo_bytes(&mut ppo.actor, &mut ppo.critic, &mut episode, bytes);
            if let Err(err) = res {
                log::warn!("Failed to load ppo: {}", err)
            }
        }

        let mut gym_worker = Vec::new();
        let mut gym_worker_thread = Vec::new();

        let n = 1;
        let m = 1;
        for i in 0..nr_gym_threads {
            let x = 12.0;
            let y = m as f32 * 5.0;

            gym_worker.push(Some(Box::new(GymWorker::new(
                Ppo::new(0, 0),
                env.clone(),
                n,
                m,
                Vec3::new(0.0, 0.0, 0.0) + Vec3::new(x, y * i as f32 + 50.5, 0.0),
                400,
                episode,
                // 1,
            ))));

            gym_worker_thread.push(WorkerThread2::new(format!("Gym Worker {}", i)));
        }

        // Debug
        let ups = Fps::new();
        let watch_ups = Watch::new();

        // Graph
        let graph_x: VecDeque<f32> = (0..400).map(|i| i as f32 * 10.0 / 400.0).collect();
        let graph_y: VecDeque<f32> = (0..400).map(|_i| 0.0).collect();
        let graph_actor_loss = GraphLines {
            x: graph_x.clone(),
            y: [graph_y.clone()],
        };

        let graph_critic_loss = GraphLines {
            x: graph_x.clone(),
            y: [graph_y.clone()],
        };

        let graph_x: VecDeque<f32> = (0..100).map(|i| i as f32 * 0.1).collect();
        let graph_y: VecDeque<f32> = (0..100).map(|_i| 0.0).collect();

        let y: [VecDeque<f32>; OUTPUTS] = std::array::from_fn(|_| graph_y.clone());
        let graph_actions = GraphLines {
            x: graph_x.clone(),
            y,
        };

        let y: [VecDeque<f32>; OUTPUTS] = std::array::from_fn(|_| graph_y.clone());
        let graph_mean_actions = GraphLines {
            x: graph_x.clone(),
            y,
        };

        let graph_reward = GraphLines {
            x: graph_x.clone(),
            y: [graph_y.clone()],
        };

        let y: [VecDeque<f32>; INPUTS] = std::array::from_fn(|_| graph_y.clone());
        let graph_inputs = GraphLines {
            x: graph_x.clone(),
            y,
        };

        let drawer_graph_actor_loss = GraphLinesDrawer::new(scale, pos_graph_actor_loss)
            .colors([to_rgb("#00ff62").into()])
            .graph_length(40.0);

        let drawer_graph_critic_loss = GraphLinesDrawer::new(scale, pos_graph_critic_loss)
            .colors([to_rgb("#ffd000").into()])
            .graph_length(40.0);

        let colors: [Vec3; OUTPUTS] = PrintColor::Cool.into_vec();
        let drawer_graph_actions = GraphLinesDrawer::new(scale, pos_graph_actions).colors(colors);

        let colors: [Vec3; OUTPUTS] = PrintColor::BluePurpleRed.into_vec();
        let drawer_graph_mean_actions =
            GraphLinesDrawer::new(scale, pos_graph_mean_actions).colors(colors);

        let drawer_graph_reward =
            GraphLinesDrawer::new(scale, pos_graph_quality).colors([to_rgb("#00d9ae").into()]);

        let colors: [Vec3; INPUTS] = PrintColor::Rainbow.into_vec();
        let drawer_graph_inputs = GraphLinesDrawer::new(scale, pos_graph_inputs).colors(colors);

        // Pendulum
        env.set_drawer_position(&pos_env);
        env.set_drawer_radius(scale);

        // Dqn

        Self {
            ticks: 0,
            _steps: 0,
            episode,
            reward_sum_long: 0.0,
            reward_sum_super_long: 0.0,
            gym_worker,
            gym_worker_thread,

            ups,
            last_render_time: instant::Instant::now(),
            watch_ups,
            ppo,
            graph_actor_loss,
            graph_critic_loss,
            graph_actions,
            graph_mean_actions,
            graph_reward,
            graph_inputs,
            drawer_graph_actor_loss,
            drawer_graph_critic_loss,
            drawer_graph_actions,
            drawer_graph_mean_actions,
            drawer_graph_reward,
            drawer_graph_inputs,
            env,
        }
    }

    #[allow(dead_code)]
    fn run_workers(&mut self) {
        let mut reward = 0.0;

        self.watch_ups.start_index(0, "Gym");

        // send to workers
        for (gym_worker, gym_worker_thread) in
            zip(&mut self.gym_worker, &mut self.gym_worker_thread)
        {
            let mut gym_worker_ = gym_worker.take().unwrap();

            // copy policy
            gym_worker_.ppo.actor.copy_weights(&self.ppo.actor);
            gym_worker_.ppo.critic.copy_weights(&self.ppo.critic);
            gym_worker_.ppo.std_dev = self.ppo.std_dev;
            gym_worker_.episode = self.episode;

            gym_worker_thread.send(gym_worker_);
        }

        // receive from worker
        for (gym_worker, gym_worker_thread) in
            zip(&mut self.gym_worker, &mut self.gym_worker_thread)
        {
            let mut gym_worker_ = gym_worker_thread.receive();

            // append transitions
            self.ppo
                .transitions
                .append(&mut gym_worker_.ppo.transitions);

            // get reward
            reward += gym_worker_.reward;

            *gym_worker = Some(gym_worker_);
        }
        self.watch_ups.stop_index(0);

        // learn
        self.watch_ups.start_index(1, "Ppo");
        let (actor_loss, critic_loss) = self.ppo.learn();
        self.watch_ups.stop_index(1);

        // print
        self.reward_sum_long += reward;
        self.reward_sum_super_long += reward;

        self.print_reward(reward, actor_loss, critic_loss);
    }

    pub fn update_physics(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.run_workers();
        }

        let dt = 1.0 / 60.0;
        self.ticks += 1;
        self.episode += 1;

        self.watch_ups.start_index(2, "Sim");
        let state = self.env.get_state();

        let (action, mean_action, _log_probability) = self.ppo.get_action(&state);

        self.env.update(&mean_action, dt);
        let new_state = self.env.get_state();
        let (reward, done) = self.env.get_reward(self.episode);

        for (i, val) in new_state.iter().enumerate() {
            self.graph_inputs.y_push_pop(i, *val * 0.01); // input graph
        }

        for (i, val) in action.iter().enumerate() {
            self.graph_actions.y_push_pop(i, *val);
        }

        for (i, val) in mean_action.iter().enumerate() {
            self.graph_mean_actions.y_push_pop(i, *val);
        }

        self.graph_reward.y_push_pop(0, reward);

        if done {
            self.env.reset();
        }

        self.env.update_verlet_physics(dt);
        self.watch_ups.stop_index(2);

        if self.ticks.is_multiple_of(10_000) {
            self.env.reset();
        }

        if self.episode.is_multiple_of(10_000) {
            #[cfg(not(target_arch = "wasm32"))]
            {
                std::fs::create_dir_all("gym").expect("Failed to create gym directory");
                let _ = export_ppo(
                    &self.ppo.actor,
                    &self.ppo.critic,
                    Path::new(&format!("gym/episode_{}.safetensors", self.episode)),
                    self.episode,
                );
                let _ = export_ppo(
                    &self.ppo.actor,
                    &self.ppo.critic,
                    Path::new("gym/episode_latest.safetensors"),
                    self.episode,
                );
            }
        }

        // ups
        let now = instant::Instant::now();
        let dt = now - self.last_render_time;
        self.last_render_time = now;
        self.ups.update(dt);

        self.watch_ups.update();
    }

    fn print_reward(&mut self, reward: f32, actor_loss: f32, critic_loss: f32) {
        fn create_input<const INPUTS: usize>(i: usize, size: usize) -> [f32; INPUTS] {
            let x = i as f32 / (size - 1) as f32 * 2.0 - 1.0;
            let mut input: [f32; INPUTS] = [0.0; INPUTS];
            input[0] = x;
            input
        }

        print!("{}, ", self.episode);

        print!("reward: ");
        print_color(reward, 0.0, 2000.0, PrintColor::PurplePinkYellow);
        print!(", ");

        print!("actor: [ ");
        let size = 10;
        for i in 0..size {
            let input = create_input(i, size);
            let y_pred = self.ppo.actor.forward(&input);

            print_color(y_pred[0], -1.0, 1.0, PrintColor::GreenCyanBlue);
        }

        print!("], critic: [ ");
        let size = 10;
        for i in 0..size {
            let input = create_input(i, size);
            let y_pred = self.ppo.critic.forward(&input);

            print_color(y_pred[0], 0.0, 10.0, PrintColor::BluePurpleRed);
        }
        print!("], ");
        println!(
            "actor_loss: {:+.6}, critic_loss: {:+.6}",
            actor_loss, critic_loss
        );

        if self.ticks.is_multiple_of(100) {
            let reward = self.reward_sum_long / 100.0;
            self.graph_actor_loss.y_push_pop(0, reward / 2000.0);
            self.reward_sum_long = 0.0;
        }

        if self.ticks.is_multiple_of(1_000) {
            let reward = self.reward_sum_super_long / 1_000.0;
            self.graph_critic_loss.y_push_pop(0, reward / 2000.0);
            self.reward_sum_super_long = 0.0;
        }
    }

    pub fn update_drawer(&mut self, objects: &mut DrawerObjects) {
        let nodes = &mut objects.genome_nodes;
        let edges = &mut objects.genome_edges;

        self.watch_ups.start_index(3, "Draw Model");

        self.drawer_graph_actor_loss
            .update(&self.graph_actor_loss, edges);
        self.drawer_graph_critic_loss
            .update(&self.graph_critic_loss, edges);
        self.drawer_graph_actions.update(&self.graph_actions, edges);
        self.drawer_graph_mean_actions
            .update(&self.graph_mean_actions, edges);
        self.drawer_graph_reward.update(&self.graph_reward, edges);
        self.drawer_graph_inputs.update(&self.graph_inputs, edges);

        self.env.draw(nodes, edges);

        for gym_worker in self.gym_worker.iter().flatten() {
            for node in &gym_worker.nodes {
                nodes.push(*node);
            }
            for edge in &gym_worker.edges {
                edges.push(*edge);
            }
        }

        objects.current_position = self.env.get_current_position();

        self.watch_ups.stop_index(3);

        objects.ups = self.ups.get();
        // self.watch_ups.update();
        objects.watch_ups = self.watch_ups.get_viewer_data();
    }
}

pub trait GymSimulationInterface {
    fn update_physics(&mut self);
    fn update_drawer(&mut self, objects: &mut DrawerObjects);
}

impl<
    const INPUTS: usize,
    const OUTPUTS: usize,
    const NEURONS: usize,
    const LAYERS: usize,
    const RESIDUAL: bool,
    ENV: Gym<INPUTS, OUTPUTS>,
> GymSimulationInterface for GymSimulation<INPUTS, OUTPUTS, NEURONS, LAYERS, RESIDUAL, ENV>
where
    ENV: std::clone::Clone + Send + 'static,
{
    fn update_physics(&mut self) {
        GymSimulation::update_physics(self);
    }

    fn update_drawer(&mut self, objects: &mut DrawerObjects) {
        GymSimulation::update_drawer(self, objects);
    }
}

pub struct GymSimulationThread {
    pub sim: Box<dyn GymSimulationInterface>,
    pub producer: triple_buffer::Producer<DrawerObjects>,
}

impl worker_thread::Update for GymSimulationThread {
    fn update_physics(&mut self) {
        self.sim.update_physics();
    }

    fn update_drawer(&mut self) {
        let data = self.producer.buffer();
        data.clear();

        self.sim.update_drawer(data);

        self.producer.publish();
    }
}

unsafe impl Send for GymSimulationThread {}
