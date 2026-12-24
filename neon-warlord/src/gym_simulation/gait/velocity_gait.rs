// //! Generates gait movement, controlling the velocity of the feet

// use cgmath::Zero;

// type Vec3 = cgmath::Vector3<f32>;
// type Vec2 = cgmath::Vector2<f32>;

// #[derive(Clone)]
// pub struct VelocityGait {
//     /// Normalized gait phase [0.0, 1.0).
//     phase: f32,

//     /// Duration of one complete gait cycle in seconds.
//     duration: f32,

//     /// Phase offsets: LF, LH, RF, RH.
//     offsets: [f32; 4],

//     /// Fraction of the gait cycle spent in stance.
//     duty_factor: f32,

//     /// Positions of the feet relative to the center of mass
//     /// LF, LH, RF, RH.
//     foot_positions: [Vec2; 4],

//     /// Max height of a step
//     step_height: f32,
// }

// impl VelocityGait {
//     pub fn new(
//         gait_kind: GaitKind,
//         duration: f32,
//         foot_positions: [Vec2; 4],
//         step_height: f32,
//     ) -> Self {
//         assert!(duration.is_finite() && duration > 0.0);
//         assert!(step_height.is_finite() && step_height >= 0.0);

//         let (offsets, duty_factor) = match gait_kind {
//             GaitKind::Trot => (
//                 [
//                     0.0, // LF
//                     0.5, // LH
//                     0.5, // RF
//                     0.0  // RH
//                 ], 
//                 0.5
//             ),
//             GaitKind::Walk => (
//                 [
//                     0.0,  // LF
//                     0.5,  // LH
//                     0.75, // RF 
//                     0.25  // RH
//                 ], 
//                 0.75
//             ),
//         };

//         Self {
//             phase: 0.0,
//             duration,
//             offsets,
//             duty_factor,
//             foot_positions,
//             step_height,
//         }
//     }

//     pub fn update(&mut self, dt: f32) {
//         self.phase = (self.phase + dt / self.duration)
//             .rem_euclid(1.0);
//     }

//     /// Calculate desired foot velocities.
//     ///
//     /// Command velocities are expressed in the robot body frame.
//     /// Output velocities are relative to the robot body.
//     ///
//     /// Order: LF, LH, RF, RH.
//     pub fn get_current(
//         &self,
//         command: VelocityCommand,
//     ) -> [Vec3; 4] 
//     {
//         let mut res = [Vec3::zero(); 4];

//         for i in 0..4 {
//             let phase = (self.phase - self.offsets[i]).rem_euclid(1.0);
//             let pos = self.foot_positions[i];

//         }



//         std::array::from_fn(|leg| {
//             let phase =
//                 (self.phase - self.offsets[leg]).rem_euclid(1.0);

//             let [x, y] = self.foot_positions[leg];

//             // Body velocity at the foot position.
//             let body_vx = command.x - command.yaw * y;
//             let body_vy = command.y + command.yaw * x;

//             let stance = self.duty_factor;
//             let swing = 1.0 - stance;

//             if phase < stance {
//                 // Stance: compensate for body movement.
//                 FootVelocity {
//                     x: -body_vx,
//                     y: -body_vy,
//                     z: 0.0,
//                 }
//             } else {
//                 // Normalized swing phase [0, 1].
//                 let t = ((phase - stance) / swing)
//                     .clamp(0.0, 1.0);

//                 // Smooth horizontal trajectory.
//                 let horizontal_factor = 6.0 * t * (1.0 - t);

//                 // Derivative of sinusoidal swing height:
//                 // z(t) = step_height * sin(PI * t)^2
//                 let vertical_factor =
//                     std::f32::consts::PI
//                     * (2.0 * std::f32::consts::PI * t).sin();

//                 FootVelocity {
//                     x: body_vx * stance / swing
//                         * horizontal_factor,

//                     y: body_vy * stance / swing
//                         * horizontal_factor,

//                     // Vertical velocity (dz/dt).
//                     z: self.step_height * vertical_factor
//                         / (self.duration * swing),
//                 }
//             }
//         })
//     }
// }

// #[allow(unused)]
// #[derive(Clone, Copy)]
// pub enum GaitKind {
//     Trot,
//     Walk,
// }

// #[derive(Clone)]
// pub struct VelocityCommand {
//     pub x: f32,
//     pub y: f32,
//     pub yaw: f32,
// }

// #[test]
// fn print_movement() {
//     let mut gait = VelocityGait::new(
//         GaitKind::Trot,
//         0.6,
//         [
//             [ 0.20,  0.125], // LF
//             [-0.20,  0.125], // LH
//             [ 0.20, -0.125], // RF
//             [-0.20, -0.125], // RH
//         ],
//         0.08,
//     );

//     let commands = [
//         ("Forward", VelocityCommand {
//             x: 0.5, y: 0.0, yaw: 0.0,
//         }),
//         ("Sideways", VelocityCommand {
//             x: 0.0, y: 0.3, yaw: 0.0,
//         }),
//         ("Rotation", VelocityCommand {
//             x: 0.0, y: 0.0, yaw: 1.0,
//         }),
//         ("Forward + Rotation", VelocityCommand {
//             x: 0.5, y: 0.0, yaw: 0.5,
//         }),
//     ];

//     for (name, command) in commands {
//         println!("\n========== {} ==========", name);

//         println!(
//             "Command: x={:.2}, y={:.2}, yaw={:.2}",
//             command.x, command.y, command.yaw
//         );

//         println!(
//             "{:>6} | {:>18} | {:>18} | {:>18} | {:>18}",
//             "Phase", "LF (x,y,z)", "LH (x,y,z)",
//             "RF (x,y,z)", "RH (x,y,z)"
//         );

//         // Reset phase for each movement scenario.
//         gait.phase = 0.0;

//         for _ in 0..30 {
//             let velocities = gait.get_current(command);

//             print!("{:6.2} |", gait.phase);

//             for velocity in velocities {
//                 print!(
//                     " ({:5.2},{:5.2},{:5.2}) |",
//                     velocity.x,
//                     velocity.y,
//                     velocity.z
//                 );
//             }

//             println!();

//             gait.update(gait.duration / 30.0);
//         }
//     }
// }