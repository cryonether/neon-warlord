
use super::velocity_gait::*;

fn create_gait() -> VelocityGait {
    VelocityGait::new(
        GaitKind::Trot,
        0.6,
        [
            [ 0.20,  0.125], // LF
            [-0.20,  0.125], // LH
            [ 0.20, -0.125], // RF
            [-0.20, -0.125], // RH
        ],
        0.08,
    )
}

fn close(a: f32, b: f32) {
    assert!(
        (a - b).abs() < 1e-5,
        "Expected {}, got {}",
        b,
        a
    );
}

#[test]
fn test_forward_movement() {
    let gait = create_gait();

    let command = VelocityCommand {
        x: 0.5,
        y: 0.0,
        yaw: 0.0,
    };

    let velocities = gait.get_current(command);

    // At phase 0, LF and RH are in stance.
    close(velocities[0].x, -0.5);
    close(velocities[3].x, -0.5);

    // LH and RF are in swing.
    close(velocities[1].x, 0.0);
    close(velocities[2].x, 0.0);
}

#[test]
fn test_sideways_movement() {
    let gait = create_gait();

    let command = VelocityCommand {
        x: 0.0,
        y: 0.3,
        yaw: 0.0,
    };

    let velocities = gait.get_current(command);

    // Stance feet compensate for lateral movement.
    close(velocities[0].y, -0.3);
    close(velocities[3].y, -0.3);
}

#[test]
fn test_rotation() {
    let gait = create_gait();

    let command = VelocityCommand {
        x: 0.0,
        y: 0.0,
        yaw: 1.0,
    };

    let velocities = gait.get_current(command);

    // LF: x = 0.20, y = 0.125
    // vx = -yaw * y = -0.125
    // vy =  yaw * x =  0.20

    close(velocities[0].x, 0.125);
    close(velocities[0].y, -0.20);

    // RH: x = -0.20, y = -0.125
    close(velocities[3].x, -0.125);
    close(velocities[3].y, 0.20);
}

#[test]
fn test_combined_movement() {
    let gait = create_gait();

    let command = VelocityCommand {
        x: 0.5,
        y: 0.0,
        yaw: 0.5,
    };

    let velocities = gait.get_current(command);

    // LF stance:
    // body_vx = 0.5 - 0.5 * 0.125 = 0.4375
    // body_vy = 0.5 * 0.20 = 0.1

    close(velocities[0].x, -0.4375);
    close(velocities[0].y, -0.1);
}

#[test]
fn test_zero_velocity_command() {
    let gait = create_gait();

    let command = VelocityCommand::default();

    let velocities = gait.get_current(command);

    // No horizontal movement should be requested.
    for velocity in velocities {
        close(velocity.x, 0.0);
        close(velocity.y, 0.0);
    }
}

#[test]
fn test_gait_phase_update() {
    let mut gait = create_gait();

    gait.update(0.15);

    // 0.15 / 0.6 = 0.25
    close(gait.phase, 0.25);

    gait.update(0.15);

    close(gait.phase, 0.5);
}

#[test]
fn test_gait_phase_wraparound() {
    let mut gait = create_gait();

    gait.update(0.9);

    // 0.9 / 0.6 = 1.5 cycles
    close(gait.phase, 0.5);
}

#[test]
fn test_trot_diagonal_pairs() {
    let gait = create_gait();

    let velocities = gait.get_current(VelocityCommand {
        x: 0.5,
        y: 0.0,
        yaw: 0.0,
    });

    // LF and RH have the same phase.
    close(velocities[0].x, velocities[3].x);
    close(velocities[0].z, velocities[3].z);

    // LH and RF have the same phase.
    close(velocities[1].x, velocities[2].x);
    close(velocities[1].z, velocities[2].z);
}


#[test]
fn test_swing_height_never_below_ground() {
    let mut gait = create_gait();

    let command = VelocityCommand::default();

    let dt = 0.001;
    let steps = (gait.duration / dt) as usize;

    let mut foot_height = [0.0f32; 4];

    for _ in 0..steps {
        let velocities = gait.get_current(command);

        for leg in 0..4 {
            foot_height[leg] += velocities[leg].z * dt;

            assert!(
                foot_height[leg] >= -1e-5,
                "Leg {} went below ground: height = {:.5}, phase = {:.3}",
                leg,
                foot_height[leg],
                gait.phase
            );
        }

        gait.update(dt);
    }
}



#[test]
fn test_swing_height_reaches_step_height() {
    let mut gait = create_gait();

    let command = VelocityCommand::default();

    let dt = 0.0001;
    let steps = (gait.duration / dt) as usize;

    let mut foot_height = [0.0f32; 4];
    let mut max_height = [0.0f32; 4];

    for _ in 0..steps {
        let velocities = gait.get_current(command);

        for leg in 0..4 {
            foot_height[leg] += velocities[leg].z * dt;

            max_height[leg] =
                max_height[leg].max(foot_height[leg]);
        }

        gait.update(dt);
    }

    for leg in 0..4 {
        close(max_height[leg], 0.08);
    }
}

#[test]
fn test_swing_height_never_below_ground2() {
    let mut gait = create_gait();

    let command = VelocityCommand {
        x: 0.5,
        y: 0.0,
        yaw: 0.0,
    };

    for i in 0..100 {
        gait.phase = i as f32 / 100.0;

        let velocities = gait.get_current(command);

        for (leg, velocity) in velocities.iter().enumerate() {
            // Swing feet must never go below ground.
            if velocity.z != 0.0 {
                assert!(
                    velocity.z >= -1e-5,
                    "Leg {} went below ground at phase {}: z = {}",
                    leg,
                    gait.phase,
                    velocity.z
                );
            }
        }
    }
}