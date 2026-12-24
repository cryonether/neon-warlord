//! Generates gait movement, controlling the velocity of the feet

use cgmath::Vector3;

type Vec3 = Vector3<f32>;
type Vec2 = [f32; 2];

#[allow(unused)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaitKind {
    Trot,
    Walk,
}

#[allow(unused)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VelocityCommand {
    pub x: f32,
    pub y: f32,
    pub yaw: f32,
}

#[allow(unused)]
#[derive(Clone, Debug)]
pub struct VelocityGait {
    /// Normalized gait phase [0.0, 1.0).
    pub phase: f32,

    /// Duration of one complete gait cycle in seconds.
    pub duration: f32,

    /// Phase offsets in order: LF, LH, RF, RH.
    offsets: [f32; 4],

    /// Fraction of the gait cycle spent in stance.
    duty_factor: f32,

    /// Foot positions relative to body/center of mass: LF, LH, RF, RH.
    foot_positions: [Vec2; 4],

    /// Maximum step height.
    step_height: f32,
}

#[allow(unused)]
impl VelocityGait {
    pub fn new(
        gait_kind: GaitKind,
        duration: f32,
        foot_positions: [Vec2; 4],
        step_height: f32,
    ) -> Self {
        assert!(
            duration.is_finite() && duration > 0.0,
            "duration must be finite and > 0"
        );
        assert!(
            step_height.is_finite() && step_height >= 0.0,
            "step_height must be finite and >= 0"
        );
        for [x, y] in foot_positions {
            assert!(
                x.is_finite() && y.is_finite(),
                "foot positions must be finite"
            );
        }

        let (offsets, duty_factor) = match gait_kind {
            GaitKind::Trot => ([0.0, 0.5, 0.5, 0.0], 0.5),
            GaitKind::Walk => ([0.0, 0.5, 0.75, 0.25], 0.75),
        };

        Self {
            phase: 0.0,
            duration,
            offsets,
            duty_factor,
            foot_positions,
            step_height,
        }
    }

    fn validate_duration(&self) {
        assert!(
            self.duration.is_finite() && self.duration > 0.0,
            "duration must be finite and > 0"
        );
    }

    /// Advance the gait by dt seconds.
    pub fn update(&mut self, dt: f32) {
        assert!(dt.is_finite() && dt >= 0.0, "dt must be finite and >= 0");
        self.validate_duration();
        assert!(self.phase.is_finite(), "phase must be finite");

        let next_phase = (self.phase + dt / self.duration).rem_euclid(1.0);
        assert!(
            next_phase.is_finite(),
            "phase must remain finite after update"
        );
        self.phase = next_phase;
    }

    /// Calculate desired foot velocities.
    ///
    /// Command velocities are expressed in the robot body frame.
    /// Output velocities are relative to the robot body.
    ///
    /// Order: LF, LH, RF, RH.
    pub fn get_current(&self, command: VelocityCommand) -> [Vec3; 4] {
        self.validate_duration();
        assert!(self.phase.is_finite(), "phase must be finite");
        assert!(
            command.x.is_finite() && command.y.is_finite() && command.yaw.is_finite(),
            "command velocities must be finite"
        );

        std::array::from_fn(|leg| {
            let local_phase = (self.phase - self.offsets[leg]).rem_euclid(1.0);

            let [x, y] = self.foot_positions[leg];

            // Body-frame velocity at the foot position.
            let body_vx = command.x - command.yaw * y;
            let body_vy = command.y + command.yaw * x;

            let stance = self.duty_factor;
            let swing = 1.0 - stance;

            if local_phase < stance {
                // Stance: compensate for body movement.
                Vec3::new(-body_vx, -body_vy, 0.0)
            } else {
                // Normalized swing phase [0, 1].
                let t = ((local_phase - stance) / swing).clamp(0.0, 1.0);

                // Smooth horizontal trajectory.
                let horizontal_factor = 6.0 * t * (1.0 - t);

                let vx = body_vx * stance / swing * horizontal_factor;
                let vy = body_vy * stance / swing * horizontal_factor;

                // Vertical swing velocity is the time derivative of the
                // swing height h(t) = step_height * sin^2(pi * t):
                // dh/dt = step_height * pi * sin(2 * pi * t).
                // This is positive on ascent, zero at the apex, and negative
                // on descent, returning the foot to the ground at touchdown.
                let vertical_factor =
                    std::f32::consts::PI * (2.0 * std::f32::consts::PI * t).sin();
                let vz = self.step_height * vertical_factor / (self.duration * swing);

                Vec3::new(vx, vy, vz)
            }
        })
    }
}