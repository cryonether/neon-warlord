use super::velocity_gait::*;

const FOOT_POSITIONS: [[f32; 2]; 4] = [
    [0.20, 0.125],  // LF
    [-0.20, 0.125], // LH
    [0.20, -0.125], // RF
    [-0.20, -0.125], // RH
];

fn create_gait_for(gait_kind: GaitKind) -> VelocityGait {
    VelocityGait::new(gait_kind, 0.6, FOOT_POSITIONS, 0.08)
}

fn create_gait() -> VelocityGait {
    create_gait_for(GaitKind::Trot)
}

fn create_walk_gait() -> VelocityGait {
    create_gait_for(GaitKind::Walk)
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
    let command = VelocityCommand::default();

    let dt = 0.0001;
    let tol = 1e-3;

    for gait_kind in [GaitKind::Trot, GaitKind::Walk] {
        let mut gait = create_gait_for(gait_kind);
        let cycle_steps = (gait.duration / dt).round() as usize;
        let mut foot_height = [0.0f32; 4];

        for cycle in 0..3 {
            for _ in 0..cycle_steps {
                let velocities = gait.get_current(command);

                for leg in 0..4 {
                    foot_height[leg] += velocities[leg].z * dt;

                    assert!(
                        foot_height[leg] >= -tol,
                        "{:?} leg {} went below ground on cycle {}: height = {:.5}, phase = {:.3}",
                        gait_kind,
                        leg,
                        cycle,
                        foot_height[leg],
                        gait.phase
                    );
                    assert!(
                        foot_height[leg] <= 0.08 + tol,
                        "{:?} leg {} exceeded step height on cycle {}: height = {:.5}, phase = {:.3}",
                        gait_kind,
                        leg,
                        cycle,
                        foot_height[leg],
                        gait.phase
                    );
                }

                gait.update(dt);
            }

            for leg in 0..4 {
                assert!(
                    foot_height[leg].abs() < tol,
                    "{:?} leg {} did not return to ground after cycle {}: height = {:.5}",
                    gait_kind,
                    leg,
                    cycle,
                    foot_height[leg]
                );
            }
        }
    }
}

#[test]
fn test_swing_height_reaches_step_height() {
    for gait_kind in [GaitKind::Trot, GaitKind::Walk] {
        let mut gait = VelocityGait::new(gait_kind, 0.6, FOOT_POSITIONS, 0.08);

        let command = VelocityCommand::default();

        let dt = 0.0001;
        let steps = (gait.duration / dt).round() as usize;

        let mut foot_height = [0.0f32; 4];
        let mut max_height = [0.0f32; 4];

        for _ in 0..steps {
            let velocities = gait.get_current(command);

            for leg in 0..4 {
                foot_height[leg] += velocities[leg].z * dt;

                max_height[leg] = max_height[leg].max(foot_height[leg]);
            }

            gait.update(dt);
        }

        for leg in 0..4 {
            close(max_height[leg], 0.08);
        }
    }
}

#[test]
fn test_swing_height_integrated_over_sampled_phases() {
    let command = VelocityCommand {
        x: 0.5,
        y: 0.0,
        yaw: 0.0,
    };

    let dt = 0.0001;
    let tol = 1e-3;

    for gait_kind in [GaitKind::Trot, GaitKind::Walk] {
        let mut gait = create_gait_for(gait_kind);
        let cycle_steps = (gait.duration / dt).round() as usize;
        let mut foot_height = [0.0f32; 4];

        for _cycle in 0..2 {
            for _ in 0..cycle_steps {
                let velocities = gait.get_current(command);
                for leg in 0..4 {
                    foot_height[leg] += velocities[leg].z * dt;
                    assert!(
                        foot_height[leg] >= -tol,
                        "{:?} leg {} height below ground: {:.5} at phase {:.4}",
                        gait_kind,
                        leg,
                        foot_height[leg],
                        gait.phase
                    );
                    assert!(
                        foot_height[leg] <= 0.08 + tol,
                        "{:?} leg {} height above step height: {:.5} at phase {:.4}",
                        gait_kind,
                        leg,
                        foot_height[leg],
                        gait.phase
                    );
                }
                gait.update(dt);
            }
            for leg in 0..4 {
                assert!(
                    foot_height[leg].abs() < tol,
                    "{:?} leg {} did not return to height 0 after cycle: {:.5}",
                    gait_kind,
                    leg,
                    foot_height[leg]
                );
            }
        }
    }
}

#[test]
fn test_walk_has_one_swing_leg_and_three_stance_legs() {
    let mut gait = create_walk_gait();
    let command = VelocityCommand {
        x: 0.5,
        y: 0.0,
        yaw: 0.0,
    };

    // Non-boundary phases covering each leg in the walk cycle.
    // Offsets LF=0.0, LH=0.5, RF=0.75, RH=0.25 with duty 0.75:
    // swing windows are RH [0,0.25), LH [0.25,0.5),
    // RF [0.5,0.75), LF [0.75,1.0).
    // t = 0.4 is ascent, t = 0.6 is descent.
    let samples = [
        (0.1, 3usize, true),   // RH ascending
        (0.35, 1usize, true),  // LH ascending
        (0.6, 2usize, true),   // RF ascending
        (0.85, 0usize, true),  // LF ascending
        (0.15, 3usize, false), // RH descending
        (0.40, 1usize, false), // LH descending
        (0.65, 2usize, false), // RF descending
        (0.90, 0usize, false), // LF descending
    ];

    for (phase, expected_swing_leg, ascending) in samples {
        gait.phase = phase;
        let velocities = gait.get_current(command);

        let swing_legs: Vec<usize> = (0..4)
            .filter(|&leg| velocities[leg].z != 0.0)
            .collect();

        assert_eq!(
            swing_legs,
            vec![expected_swing_leg],
            "At phase {} expected only leg {} in swing, got {:?}",
            phase,
            expected_swing_leg,
            swing_legs
        );

        for leg in 0..4 {
            if leg == expected_swing_leg {
                if ascending {
                    assert!(
                        velocities[leg].z > 0.0,
                        "Expected swing leg {} to be ascending at phase {}, z = {}",
                        leg,
                        phase,
                        velocities[leg].z
                    );
                } else {
                    assert!(
                        velocities[leg].z < 0.0,
                        "Expected swing leg {} to be descending at phase {}, z = {}",
                        leg,
                        phase,
                        velocities[leg].z
                    );
                }
            } else {
                close(velocities[leg].z, 0.0);
                close(velocities[leg].x, -0.5);
            }
        }
    }
}

#[test]
fn test_horizontal_full_cycle_closure() {
    let command = VelocityCommand {
        x: 0.5,
        y: 0.3,
        yaw: 0.8,
    };

    let dt = 0.0001;
    let tol = 1e-3;

    for gait_kind in [GaitKind::Trot, GaitKind::Walk] {
        let mut gait = create_gait_for(gait_kind);
        let cycle_steps = (gait.duration / dt).round() as usize;
        let mut displacement = [[0.0f32; 2]; 4];

        for cycle in 0..3 {
            for _ in 0..cycle_steps {
                let velocities = gait.get_current(command);
                for leg in 0..4 {
                    displacement[leg][0] += velocities[leg].x * dt;
                    displacement[leg][1] += velocities[leg].y * dt;
                }
                gait.update(dt);
            }

            for leg in 0..4 {
                assert!(
                    displacement[leg][0].abs() < tol,
                    "{:?} leg {} x did not close after cycle {}: {:.5}",
                    gait_kind,
                    leg,
                    cycle,
                    displacement[leg][0]
                );
                assert!(
                    displacement[leg][1].abs() < tol,
                    "{:?} leg {} y did not close after cycle {}: {:.5}",
                    gait_kind,
                    leg,
                    cycle,
                    displacement[leg][1]
                );
            }
        }
    }
}

#[test]
#[should_panic(expected = "duration must be finite and > 0")]
fn test_zero_duration_panics() {
    let _ = VelocityGait::new(GaitKind::Trot, 0.0, FOOT_POSITIONS, 0.08);
}

#[test]
#[should_panic(expected = "duration must be finite and > 0")]
fn test_negative_duration_panics() {
    let _ = VelocityGait::new(GaitKind::Trot, -0.6, FOOT_POSITIONS, 0.08);
}

#[test]
#[should_panic(expected = "duration must be finite and > 0")]
fn test_nan_duration_panics() {
    let _ = VelocityGait::new(GaitKind::Trot, f32::NAN, FOOT_POSITIONS, 0.08);
}

#[test]
#[should_panic(expected = "step_height must be finite and >= 0")]
fn test_negative_step_height_panics() {
    let _ = VelocityGait::new(GaitKind::Trot, 0.6, FOOT_POSITIONS, -0.01);
}

#[test]
#[should_panic(expected = "step_height must be finite and >= 0")]
fn test_nan_step_height_panics() {
    let _ = VelocityGait::new(GaitKind::Trot, 0.6, FOOT_POSITIONS, f32::NAN);
}

#[test]
#[should_panic(expected = "foot positions must be finite")]
fn test_nan_foot_position_panics() {
    let mut foot_positions = FOOT_POSITIONS;
    foot_positions[2][0] = f32::NAN;
    let _ = VelocityGait::new(GaitKind::Trot, 0.6, foot_positions, 0.08);
}

#[test]
#[should_panic(expected = "foot positions must be finite")]
fn test_infinite_foot_position_panics() {
    let mut foot_positions = FOOT_POSITIONS;
    foot_positions[1][1] = f32::INFINITY;
    let _ = VelocityGait::new(GaitKind::Trot, 0.6, foot_positions, 0.08);
}

#[test]
#[should_panic(expected = "dt must be finite and >= 0")]
fn test_negative_dt_panics() {
    let mut gait = create_gait();
    gait.update(-0.001);
}

#[test]
#[should_panic(expected = "dt must be finite and >= 0")]
fn test_nan_dt_panics() {
    let mut gait = create_gait();
    gait.update(f32::NAN);
}

#[test]
#[should_panic(expected = "command velocities must be finite")]
fn test_nan_command_x_panics() {
    let gait = create_gait();
    let _ = gait.get_current(VelocityCommand {
        x: f32::NAN,
        y: 0.0,
        yaw: 0.0,
    });
}

#[test]
#[should_panic(expected = "command velocities must be finite")]
fn test_infinite_command_y_panics() {
    let gait = create_gait();
    let _ = gait.get_current(VelocityCommand {
        x: 0.0,
        y: f32::INFINITY,
        yaw: 0.0,
    });
}

#[test]
#[should_panic(expected = "command velocities must be finite")]
fn test_non_finite_command_yaw_panics() {
    let gait = create_gait();
    let _ = gait.get_current(VelocityCommand {
        x: 0.0,
        y: 0.0,
        yaw: f32::NEG_INFINITY,
    });
}

#[test]
#[should_panic(expected = "phase must be finite")]
fn test_non_finite_phase_get_current_panics() {
    let mut gait = create_gait();
    gait.phase = f32::NAN;
    let _ = gait.get_current(VelocityCommand::default());
}

#[test]
#[should_panic(expected = "duration must be finite and > 0")]
fn test_invalid_duration_update_panics() {
    let mut gait = create_gait();
    gait.duration = 0.0;
    gait.update(0.1);
}

#[test]
#[should_panic(expected = "duration must be finite and > 0")]
fn test_zero_duration_get_current_panics() {
    let mut gait = create_gait();
    gait.duration = 0.0;
    let _ = gait.get_current(VelocityCommand::default());
}

#[test]
#[should_panic(expected = "duration must be finite and > 0")]
fn test_negative_duration_get_current_panics() {
    let mut gait = create_gait();
    gait.duration = -0.6;
    let _ = gait.get_current(VelocityCommand::default());
}

#[test]
#[should_panic(expected = "duration must be finite and > 0")]
fn test_nan_duration_get_current_panics() {
    let mut gait = create_gait();
    gait.duration = f32::NAN;
    let _ = gait.get_current(VelocityCommand::default());
}
