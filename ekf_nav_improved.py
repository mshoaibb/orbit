#!/usr/bin/env python3
"""
Inference Script for Autonomous Navigation with EKF State Estimation.

IMPROVEMENTS FOR BETTER TARGET STOPPING:
1. Increased deadband radius for more stable stopping
2. Stronger position hold controller with better damping
3. More aggressive yaw damping in STABILIZING mode
4. Stricter velocity thresholds for "stopped" detection
5. Better integrator anti-windup
6. Enhanced goal-latch logic to prevent state switching
7. Added IMU bias calibration and health checks
8. Added encoder bias measurement and sanity checks
9. Added per-wheel position anchoring hold at goal to strongly oppose drift
"""

# ────────────────────────────────────────────────────────────────────
# Block 0: Core imports
# ────────────────────────────────────────────────────────────────────
import time
import math
import random
import traceback
import argparse
import os
from collections import deque

import numpy as np

import torch
import torch.nn as nn

# Hardware-specific imports
import odrive
from odrive.enums import (
    AXIS_STATE_FULL_CALIBRATION_SEQUENCE,
    CONTROL_MODE_TORQUE_CONTROL,
    AXIS_STATE_IDLE,
    AXIS_STATE_CLOSED_LOOP_CONTROL,
)

from IMU_witc2 import SMBusDevice
import pygame


# ────────────────────────────────────────────────────────────────────
# Block 1:  Controllers, EKF, and Network Helpers
# ────────────────────────────────────────────────────────────────────

class ExtendedKalmanFilter:
    """
    EKF to fuse wheel odometry and IMU data for robot state estimation.
    State: [x, y, theta] where x, y is position and theta is heading.
    """
    def __init__(self, initial_state, initial_covariance, process_noise):
        self.state = np.array(initial_state, dtype=float)
        self.P = np.array(initial_covariance, dtype=float)
        self.Q = np.array(process_noise, dtype=float)

    def predict(self, control_input, dt):
        v, omega = control_input
        theta = self.state[2]

        F = np.array([
            [1.0, 0.0, -v * math.sin(theta) * dt],
            [0.0, 1.0,  v * math.cos(theta) * dt],
            [0.0, 0.0,  1.0]
        ])

        self.state[0] += v * math.cos(theta) * dt
        self.state[1] += v * math.sin(theta) * dt
        self.state[2] += omega * dt
        self.state[2] = (self.state[2] + np.pi) % (2 * np.pi) - np.pi

        self.P = F @ self.P @ F.T + self.Q


class PI:
    def __init__(self, kp, ki, dt, sat):
        self.kp, self.ki, self.dt, self.sat = kp, ki, dt, sat
        self.int_err = 0.0
        self.last_u = 0.0

    def update(self, ref, meas):
        # Anti-windup via conditional integration
        err = ref - meas
        p = self.kp * err
        i_term = self.int_err + err * self.dt * self.ki
        u_unsat = p + i_term
        u = float(np.clip(u_unsat, -self.sat, self.sat))

        # Only integrate when not saturating in the direction of error
        if (u == u_unsat) or (np.sign(u_unsat - u) != np.sign(err)):
            self.int_err = i_term

        self.last_u = u
        return u

    def reset(self):
        self.int_err = 0.0
        self.last_u = 0.0


class StudentStandalonePolicy(nn.Module):
    def __init__(self, observation_dim, action_dim, max_action_value):
        super().__init__()
        self.max_action_value = max_action_value
        self.network = nn.Sequential(
            nn.Linear(observation_dim, 32), nn.ELU(),
            nn.Linear(32, 32), nn.ELU(),
            nn.Linear(32, action_dim), nn.Tanh(),
        )

    def forward(self, obs):
        return self.network(obs) * self.max_action_value


# ────────────────────────────────────────────────────────────────────
# Block 2:  Hardware Environment and Visualization
# ────────────────────────────────────────────────────────────────────

class BalancingRobotEnv:
    """Hardware environment wrapper with IMU/encoder calibration & health checks."""
    def __init__(self, control_freq=200, logger=print):
        self.log = logger
        self.log("🔎 Searching for ODrive...")
        try:
            self.odrv = odrive.find_any()
            if self.odrv is None:
                raise RuntimeError("No ODrive found. Check USB connection and power.")
            self.log(f"✓ ODrive found (S/N: {self.odrv.serial_number})")
        except Exception as e:
            self.log(f"🚨 ERROR: Could not connect to ODrive. {e}")
            raise

        self.log("🔎 Searching for IMU...")
        try:
            self.imu = SMBusDevice(logger_func=self.log)
            self.log("✓ IMU connection object created.")
        except Exception as e:
            self.log(f"🚨 ERROR: Could not connect to IMU. Check I2C wiring. {e}")
            raise

        self.control_dt = 1.0 / control_freq
        self.max_total_torque = 2.0
        self.roll_norm_factor = 1.6335
        self.wheel_vel_norm_factor = 20.0
        self.roll_speed_norm_factor = 4.2

        # Sensor bias/health
        self.imu_bias_roll_rate = 0.0
        self.imu_bias_yaw_rate = 0.0
        self.encoder_bias_left = 0.0
        self.encoder_bias_right = 0.0
        self.imu_health_ok = True
        self.encoder_health_ok = True

    def calibrate_motors(self):
        self.log("⚙️ Calibrating motors...")
        self.odrv.axis0.requested_state = AXIS_STATE_FULL_CALIBRATION_SEQUENCE
        self.odrv.axis1.requested_state = AXIS_STATE_FULL_CALIBRATION_SEQUENCE
        time.sleep(15)
        for ax in (self.odrv.axis0, self.odrv.axis1):
            ax.controller.config.control_mode = CONTROL_MODE_TORQUE_CONTROL
            ax.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
            ax.controller.input_torque = 0.0
        time.sleep(0.5)
        if not (self.odrv.axis0.current_state == AXIS_STATE_CLOSED_LOOP_CONTROL and self.odrv.axis1.current_state == AXIS_STATE_CLOSED_LOOP_CONTROL):
            raise ConnectionError("Motors did not enter closed-loop control.")
        self.log("✓ Calibration complete")

    def calibrate_imu_bias(self, duration_s=2.0):
        """
        Measure IMU rate biases while robot is held still. Only biases rates (not absolute angle).
        """
        self.log("🧭 Calibrating IMU biases (hold robot still)...")
        samples = []
        start = time.perf_counter()
        while time.perf_counter() - start < duration_s:
            try:
                roll_rad, roll_rate_rad, yaw_rate_rad = self.imu.read_data()
                samples.append((roll_rate_rad, yaw_rate_rad))
            except Exception as e:
                self.log(f"IMU read error during calibration: {e}")
                time.sleep(self.control_dt)
                continue
            time.sleep(self.control_dt)
        if len(samples) < 10:
            self.imu_health_ok = False
            raise RuntimeError("IMU calibration failed: not enough samples")
        arr = np.array(samples)
        rr = arr[:, 0]
        yr = arr[:, 1]
        self.imu_bias_roll_rate = float(np.clip(np.mean(rr), -1.0, 1.0))
        self.imu_bias_yaw_rate = float(np.clip(np.mean(yr), -1.0, 1.0))
        rr_std = float(np.std(rr))
        yr_std = float(np.std(yr))
        self.imu_health_ok = (rr_std < 0.5 and yr_std < 0.5)
        self.log(f"IMU bias roll_rate={self.imu_bias_roll_rate:.4f}, yaw_rate={self.imu_bias_yaw_rate:.4f}, health_ok={self.imu_health_ok}")

    def measure_encoder_biases(self, duration_s=1.0):
        """
        Measure encoder velocity biases with zero commanded torque. Robot should be static.
        """
        self.log("🎚 Measuring encoder biases (ensure robot wheels are static)...")
        for ax in (self.odrv.axis0, self.odrv.axis1):
            ax.controller.input_torque = 0.0
        time.sleep(0.2)
        left_vals = []
        right_vals = []
        start = time.perf_counter()
        while time.perf_counter() - start < duration_s:
            try:
                v_left_raw = -self.odrv.axis0.encoder.vel_estimate
                v_right_raw = self.odrv.axis1.encoder.vel_estimate
                left_vals.append(v_left_raw)
                right_vals.append(v_right_raw)
            except Exception as e:
                self.log(f"Encoder read error during bias measurement: {e}")
                time.sleep(self.control_dt)
                continue
            time.sleep(self.control_dt)
        if len(left_vals) < 10:
            self.encoder_health_ok = False
            raise RuntimeError("Encoder bias measurement failed: not enough samples")
        self.encoder_bias_left = float(np.mean(left_vals))
        self.encoder_bias_right = float(np.mean(right_vals))
        l_std = float(np.std(left_vals))
        r_std = float(np.std(right_vals))
        self.encoder_health_ok = (l_std < 1.0 and r_std < 1.0)
        self.log(f"Encoder bias L={self.encoder_bias_left:.4f}, R={self.encoder_bias_right:.4f}, health_ok={self.encoder_health_ok}")

    def validate_sensor_sample(self, roll_rad, roll_rate_rad, yaw_rate_rad, v_left, v_right):
        """Basic sanity checks for sensor readings."""
        if not (np.isfinite(roll_rad) and np.isfinite(roll_rate_rad) and np.isfinite(yaw_rate_rad)):
            return False
        if not (np.isfinite(v_left) and np.isfinite(v_right)):
            return False
        if abs(roll_rate_rad) > 50 or abs(yaw_rate_rad) > 50:
            return False
        if abs(v_left) > 200 or abs(v_right) > 200:
            return False
        return True

    def get_balancing_observation(self, roll_rad, roll_vel_rad, left_vel, right_vel, target_vel_left, target_vel_right, device):
        obs = np.zeros(6, dtype=np.float32)
        obs[0] = roll_rad / self.roll_norm_factor
        obs[1] = (right_vel - target_vel_right) / self.wheel_vel_norm_factor
        obs[2] = (left_vel - target_vel_left) / self.wheel_vel_norm_factor
        obs[3] = roll_vel_rad / self.roll_speed_norm_factor
        return torch.as_tensor(obs, device=device).unsqueeze(0)

    def apply_torques(self, torque_vec):
        left_t, right_t = np.clip(torque_vec, -self.max_total_torque, self.max_total_torque)
        self.odrv.axis0.controller.input_torque = -left_t
        self.odrv.axis1.controller.input_torque = -right_t

    def stop_motors(self):
        self.log("Stopping motors...")
        for ax in (self.odrv.axis0, self.odrv.axis1):
            ax.controller.input_torque = 0.0
            ax.requested_state = AXIS_STATE_IDLE
        time.sleep(0.2)


class RobotDashboard:
    # This class is unchanged
    def __init__(self):
        pygame.init()
        self.width, self.height = 800, 800
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Robot EKF Navigation Dashboard")
        self.WHITE, self.BLACK, self.BLUE, self.RED, self.GREEN, self.ORANGE, self.GRAY, self.PURPLE = (255, 255, 255), (0, 0, 0), (37, 99, 235), (220, 38, 38), (22, 163, 74), (249, 115, 22), (200, 200, 200), (128, 0, 128)
        self.font_small = pygame.font.SysFont(None, 32)
        self.font_tiny = pygame.font.SysFont(None, 28)
        self.pixels_per_meter = 300
        self.origin_x, self.origin_y = self.width // 2, self.height // 2

    def world_to_screen(self, x_m, y_m):
        return self.origin_x + int(x_m * self.pixels_per_meter), self.origin_y - int(y_m * self.pixels_per_meter)

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT: return "QUIT"
            if event.type == pygame.KEYDOWN and event.key == pygame.K_q: return "RESET"
        return "RUNNING"

    def draw(self, data):
        self.screen.fill(self.WHITE)
        robot_pos_px = self.world_to_screen(data['x_m'], data['y_m'])
        target_pos_px = self.world_to_screen(data['target_x_m'], data['target_y_m'])
        # Drawing logic is unchanged
        for i in range(-5, 6):
            pygame.draw.line(self.screen, self.GRAY, self.world_to_screen(i*0.5, -5), self.world_to_screen(i*0.5, 5), 1)
            pygame.draw.line(self.screen, self.GRAY, self.world_to_screen(-5, i*0.5), self.world_to_screen(5, i*0.5), 1)
        if 'rect_corners_m' in data:
            screen_corners = [self.world_to_screen(x, y) for x, y in data['rect_corners_m']]
            pygame.draw.lines(self.screen, self.BLUE, True, screen_corners, 2)
        pygame.draw.line(self.screen, self.BLACK, robot_pos_px, target_pos_px, 2)
        pygame.draw.circle(self.screen, self.GREEN, target_pos_px, 10)
        pygame.draw.circle(self.screen, self.GREEN, target_pos_px, int(data['reach_thresh_m'] * self.pixels_per_meter), 2)
        robot_color = self.RED
        if data['state'] == "ROTATING": robot_color = self.PURPLE
        if data['state'] == "STABILIZING": robot_color = self.BLUE
        pygame.draw.circle(self.screen, robot_color, robot_pos_px, 15)
        theta = data['theta_rad']
        line_len = 25
        end_x = robot_pos_px[0] + line_len * math.cos(theta)
        end_y = robot_pos_px[1] - line_len * math.sin(theta)
        pygame.draw.line(self.screen, self.BLACK, robot_pos_px, (end_x, end_y), 4)
        y_pos = 10
        def draw_text(text, color, font=self.font_small, y_offset=25):
            nonlocal y_pos
            self.screen.blit(font.render(text, True, color), (10, y_pos)); y_pos += y_offset
        state_colors = {"ROTATING": self.PURPLE, "FORWARD": self.GREEN, "STABILIZING": self.BLUE}
        draw_text(f"Mode: {data['state']} (Press 'Q' to Reset)", state_colors.get(data['state'], self.BLACK))
        y_pos += 5
        draw_text(f"Target: ({data['target_x_m']:.2f}, {data['target_y_m']:.2f}) m", self.GREEN)
        draw_text(f"Position: X={data['x_m']:.2f}, Y={data['y_m']:.2f}, θ={math.degrees(data['theta_rad']):.1f}°", self.BLACK)
        draw_text(f"Angle Error: {math.degrees(data.get('angle_error', 0)):.1f}°", self.PURPLE)
        draw_text(f"Distance to Target: {data['dist_to_target']:.2f} m", self.ORANGE)
        pygame.display.flip()

    def close(self): pygame.quit()


# ────────────────────────────────────────────────────────────────────
# Block 3:   Main Execution
# ────────────────────────────────────────────────────────────────────

def reset_run_state(pid_left, pid_right, rect_length_m, visual_width_m):
    """
    Resets the state for a new run.
    Uses the visual rectangle dimensions for placement.
    """
    print("\n🔄 Resetting run...")
    pid_left.reset()
    pid_right.reset()
    L = rect_length_m
    W_visual = visual_width_m

    # Robot starts anywhere along the bottom edge of the visual rectangle
    initial_x = random.uniform(-W_visual / 2, W_visual / 2)
    initial_y = -L / 2
    initial_theta = math.pi / 2  # Starts facing "up" towards the target area

    # Target is placed randomly within the visual rectangle's opposite half
    corner_margin = 0.15  # 15cm buffer from the L/R/Top edges

    max_x = W_visual / 2
    max_y = L / 2

    # Target from centerline to top
    target_x = random.uniform(-max_x + corner_margin, max_x - corner_margin)
    target_y = random.uniform(0, max_y - corner_margin)

    print(f"New Run: Start at ({initial_x:.2f}, {initial_y:.2f}), Target at ({target_x:.2f}, {target_y:.2f})")

    ekf = ExtendedKalmanFilter(
        initial_state=[initial_x, initial_y, initial_theta],
        initial_covariance=[[0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]],
        process_noise=[[0.005, 0, 0], [0, 0.005, 0], [0, 0, 0.001]]
    )
    return ekf, "ROTATING", target_x, target_y


def wrap_pi(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def slew_limit(current, target, max_rate, dt):
    """Limit rate of change of a command."""
    delta = target - current
    max_delta = max_rate * dt
    if delta >  max_delta: return current + max_delta
    if delta < -max_delta: return current - max_delta
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Run the robot with EKF-based navigation.")
    parser.add_argument("--model_path", default="student_standalone.pth", help="Path to base balancing policy.")
    parser.add_argument("--device", default="auto", help="'cpu', 'cuda' or 'auto'")
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    env, dashboard = None, None
    try:
        # --- IMPROVED Parameters for Better Stopping ---
        RECTANGLE_LENGTH_M = 1.8
        WHEEL_BASE_M = 0.22
        VISUAL_WIDTH_MULTIPLIER = 6

        MAX_LINEAR_VELOCITY = 2.0
        MAX_ANGULAR_VELOCITY = 3.5

        K_P_DISTANCE = 8.5
        K_P_ANGLE = 8.0
        K_D_ANGLE = 0.6

        TARGET_REACHED_THRESHOLD = 0.12
        ANGLE_THRESHOLD_BASE = math.radians(6)
        ANGLE_THRESHOLD_NEAR = math.radians(10)
        ANGLE_DEADBAND = math.radians(1.0)
        HEADING_SETTLE_TIME = 0.12

        VEL_KP, VEL_KI = 2.5, 2.8

        # Stall detection
        STALL_VELOCITY_THRESHOLD = 0.05
        STALL_DURATION_THRESHOLD = 0.25
        PROGRESS_CHECK_PERIOD = 0.40
        MIN_PROGRESS_PER_PERIOD = 0.03
        VEL_EMA_ALPHA = 0.25

        # Slew limits
        SLEW_RATE_LIN = 3.0
        SLEW_RATE_ANG = 8.0

        # Near-goal slowdown
        SLOW_ZONE_M = 0.35
        MIN_FORWARD_WHEN_ALIGNED = 0.0

        # IMPROVED Goal-stop parameters for better stability
        A_BRAKE = 1.0                                 # m/s^2, shapes v(d)
        R_DONE  = 0.08                                # m, LARGER deadband for "at goal"
        KP_HOLD, KI_HOLD, KD_HOLD = 0.8, 0.15, 0.5   # STRONGER position hold gains
        V_HOLD_MAX = 0.15                             # m/s cap for hold
        V_EPS = 0.015                                 # m/s, "stopped" threshold

        # IMPROVED Stabilization latch with stricter conditions
        LATCH_RADIUS = 0.18                           # m; wider capture radius
        LATCH_HYST   = 0.003                          # m; smaller hysteresis
        KD_YAW_STOP  = 2.0                            # MORE aggressive yaw damping in STABILIZING

        # NEW: Stability monitoring to prevent oscillation
        STABLE_TIME_REQUIRED = 0.5                    # seconds robot must be stable
        STABLE_VEL_THRESH = 0.01                      # m/s threshold for "stable"
        STABLE_DIST_THRESH = 0.06                     # m distance threshold for "stable"

        # NEW: Per-wheel position anchoring gains (units consistent with encoders)
        WHEEL_HOLD_KP = 12.0
        WHEEL_HOLD_KD = 1.2
        WHEEL_HOLD_MAX_VEL = 0.5
        WHEEL_HOLD_RAMP_TIME = 0.4

        # Optional small drift damper at goal (linear)
        V_DAMP_GOAL = 0.05

        # --- Initialization ---
        dashboard = RobotDashboard()
        env = BalancingRobotEnv()
        base_policy = StudentStandalonePolicy(6, 2, env.max_total_torque).to(device)
        base_policy.load_state_dict(torch.load(args.model_path, map_location=device)); base_policy.eval()
        print(f"✓ Loaded base policy from {args.model_path}")

        env.calibrate_motors()
        input("Calibration done. Place robot, click Pygame window, and press <Enter> to start bias calibration...")

        # Sensor calibrations & sanity checks
        env.calibrate_imu_bias(duration_s=2.0)
        env.measure_encoder_biases(duration_s=1.0)

        input("Sensor calibration complete. Press <Enter> to begin run...")

        pid_left = PI(VEL_KP, VEL_KI, env.control_dt, sat=env.max_total_torque / 2)
        pid_right = PI(VEL_KP, VEL_KI, env.control_dt, sat=env.max_total_torque / 2)

        # visual_width is the source of truth for placement
        visual_width = WHEEL_BASE_M * VISUAL_WIDTH_MULTIPLIER
        rect_corners_m = [
            (-visual_width/2, -RECTANGLE_LENGTH_M/2), (visual_width/2, -RECTANGLE_LENGTH_M/2),
            (visual_width/2,  RECTANGLE_LENGTH_M/2), (-visual_width/2,  RECTANGLE_LENGTH_M/2)
        ]

        # Pass visual_width to the reset function
        ekf, robot_state, TARGET_X_M, TARGET_Y_M = reset_run_state(pid_left, pid_right, RECTANGLE_LENGTH_M, visual_width)

        # --- Runtime helpers/state ---
        stall_timer_start = None
        progress_timer_start = time.perf_counter()
        last_dist_checkpoint = None

        v_left_ema = 0.0
        v_right_ema = 0.0

        # Command memory for slew limiting
        lin_cmd_prev = 0.0
        ang_cmd_prev = 0.0

        # Heading settle dwell
        heading_settle_start = None

        # Goal-stop: small integrator for position-hold with IMPROVED anti-windup
        pos_i = 0.0
        pos_i_max = 0.3  # Limit integrator windup

        # IMPROVED Stabilization latch + crossing detection
        goal_latched = False
        min_dist_seen = float('inf')

        # NEW: Stability monitoring
        stability_start_time = None
        is_truly_stable = False

        # NEW: Per-wheel anchoring state
        wheel_anchor_L = None
        wheel_anchor_R = None
        hold_engage_time = None

        running = True
        print(f"🚀 Running... Target: ({TARGET_X_M:.2f}, {TARGET_Y_M:.2f}). Press 'Q' to reset.")
        while running:
            loop_start_time = time.perf_counter()

            event_status = dashboard.handle_events()
            if event_status == "QUIT":
                running = False
                continue
            elif event_status == "RESET":
                ekf, robot_state, TARGET_X_M, TARGET_Y_M = reset_run_state(pid_left, pid_right, RECTANGLE_LENGTH_M, visual_width)
                stall_timer_start = None
                progress_timer_start = time.perf_counter()
                last_dist_checkpoint = None
                v_left_ema, v_right_ema = 0.0, 0.0
                lin_cmd_prev, ang_cmd_prev = 0.0, 0.0
                heading_settle_start = None
                pos_i = 0.0
                goal_latched = False
                min_dist_seen = float('inf')
                stability_start_time = None
                is_truly_stable = False
                wheel_anchor_L = None
                wheel_anchor_R = None
                hold_engage_time = None
                print(f"Key 'Q' pressed. Run reset.")
                continue

            # Sensor Reads
            try:
                pos_left_raw = -env.odrv.axis0.encoder.pos_estimate
                pos_right_raw = env.odrv.axis1.encoder.pos_estimate
                actual_vel_left_raw = -env.odrv.axis0.encoder.vel_estimate - env.encoder_bias_left
                actual_vel_right_raw = env.odrv.axis1.encoder.vel_estimate - env.encoder_bias_right
                roll_rad, roll_rate_rad_raw, yaw_rate_rad_raw = env.imu.read_data()
                # Apply IMU rate biases
                roll_rate_rad = roll_rate_rad_raw - env.imu_bias_roll_rate
                yaw_rate_rad = yaw_rate_rad_raw - env.imu_bias_yaw_rate
            except Exception as e:
                print(f"\n🚨 Sensor read error: {e}")
                break

            # Sanity check
            if not env.validate_sensor_sample(roll_rad, roll_rate_rad, yaw_rate_rad, actual_vel_left_raw, actual_vel_right_raw):
                print("\n🚨 Sensor sample failed validation. Stopping motors.")
                break

            # EMA smoothing of wheel velocities
            v_left_ema  = (1 - VEL_EMA_ALPHA) * v_left_ema  + VEL_EMA_ALPHA * actual_vel_left_raw
            v_right_ema = (1 - VEL_EMA_ALPHA) * v_right_ema + VEL_EMA_ALPHA * actual_vel_right_raw
            actual_vel_left = v_left_ema
            actual_vel_right = v_right_ema

            # EKF Update
            v_avg = (actual_vel_left + actual_vel_right) / 2.0
            ekf.predict([v_avg, yaw_rate_rad], env.control_dt)
            x_est, y_est, theta_est = ekf.state

            # Navigation Calculations
            dx, dy = (TARGET_X_M - x_est), (TARGET_Y_M - y_est)
            dist_to_target = math.hypot(dx, dy)
            angle_to_target = math.atan2(dy, dx)
            angle_error = wrap_pi(angle_to_target - theta_est)

            # Track closest approach for crossing detection
            if dist_to_target < min_dist_seen:
                min_dist_seen = dist_to_target

            # IMPROVED Stabilization latch conditions with better logic
            if not goal_latched:
                # Condition 1: Direct threshold crossing
                direct_reach = dist_to_target < TARGET_REACHED_THRESHOLD

                # Condition 2: Passed closest point within latch radius and moving away
                crossed = (min_dist_seen <= LATCH_RADIUS) and (dist_to_target > min_dist_seen + LATCH_HYST)

                if direct_reach or crossed:
                    goal_latched = True
                    robot_state = "STABILIZING"
                    # Reset ALL controllers to prevent any windup/bias
                    pid_left.reset()
                    pid_right.reset()
                    pos_i = 0.0
                    heading_settle_start = None
                    stall_timer_start = None
                    stability_start_time = None
                    is_truly_stable = False
                    # Set wheel anchors
                    wheel_anchor_L = pos_left_raw
                    wheel_anchor_R = pos_right_raw
                    hold_engage_time = time.perf_counter()
                    print(f"\n🎯 GOAL LATCHED! Entering stabilization mode. Anchors set.")

            # If latched, FORCE STABILIZING regardless of anything else (no escaping!)
            if goal_latched:
                robot_state = "STABILIZING"

            # NEW: Monitor stability in STABILIZING mode
            if robot_state == "STABILIZING":
                currently_stable = (abs(v_avg) < STABLE_VEL_THRESH and 
                                  dist_to_target < STABLE_DIST_THRESH)

                if currently_stable:
                    if stability_start_time is None:
                        stability_start_time = time.perf_counter()
                    elif (time.perf_counter() - stability_start_time) > STABLE_TIME_REQUIRED:
                        if not is_truly_stable:
                            print(f"\n✅ Robot is now TRULY STABLE at target!")
                            is_truly_stable = True
                else:
                    stability_start_time = None
                    is_truly_stable = False

            # Adaptive heading threshold
            ANGLE_THRESHOLD = ANGLE_THRESHOLD_BASE if dist_to_target < SLOW_ZONE_M else ANGLE_THRESHOLD_NEAR

            # --- State Machine Logic ---
            target_linear_vel, target_angular_vel = 0.0, 0.0

            if robot_state == "ROTATING" and not goal_latched:
                stall_timer_start = None

                # Start/maintain a small dwell once inside threshold
                if abs(angle_error) < ANGLE_THRESHOLD:
                    if heading_settle_start is None:
                        heading_settle_start = time.perf_counter()
                    settled = (time.perf_counter() - heading_settle_start) >= HEADING_SETTLE_TIME
                    if settled:
                        robot_state = "FORWARD"
                        heading_settle_start = None
                else:
                    heading_settle_start = None

                # PD heading control with deadband
                err_for_ctrl = 0.0 if abs(angle_error) < ANGLE_DEADBAND else angle_error
                omega_cmd = K_P_ANGLE * err_for_ctrl - K_D_ANGLE * yaw_rate_rad
                target_angular_vel = float(np.clip(omega_cmd, -MAX_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY))
                target_linear_vel = 0.0

            elif robot_state == "FORWARD" and not goal_latched:
                # If heading drifts too much, re-enter ROTATING
                if abs(angle_error) > ANGLE_THRESHOLD * 1.5:
                    robot_state = "ROTATING"
                    stall_timer_start = None
                    heading_settle_start = None
                    # Immediate heading correction
                    err_for_ctrl = 0.0 if abs(angle_error) < ANGLE_DEADBAND else angle_error
                    target_angular_vel = float(np.clip(K_P_ANGLE * err_for_ctrl - K_D_ANGLE * yaw_rate_rad,
                                                 -MAX_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY))
                    target_linear_vel = 0.0
                else:
                    # Base forward speed
                    base_v = min(K_P_DISTANCE * dist_to_target, MAX_LINEAR_VELOCITY)

                    # Braking profile
                    v_brake = math.sqrt(max(0.0, 2.0 * A_BRAKE * max(dist_to_target - R_DONE, 0.0)))

                    # Alignment gating
                    cos_gate = max(0.0, math.cos(angle_error))
                    cos_gate = cos_gate ** 1.5

                    # Final forward speed
                    target_linear_vel = min(base_v, v_brake) * cos_gate

                    # Heading PD while moving
                    err_for_ctrl = 0.0 if abs(angle_error) < ANGLE_DEADBAND else angle_error
                    target_angular_vel = float(np.clip(K_P_ANGLE * err_for_ctrl - K_D_ANGLE * yaw_rate_rad,
                                                 -MAX_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY))

                    # Stall detection (unchanged)
                    wheels_slow = (abs(actual_vel_left) < STALL_VELOCITY_THRESHOLD and
                                   abs(actual_vel_right) < STALL_VELOCITY_THRESHOLD)
                    intends_forward = target_linear_vel > 0.1

                    now = time.perf_counter()
                    if last_dist_checkpoint is None:
                        last_dist_checkpoint = dist_to_target
                        progress_timer_start = now

                    no_progress = False
                    if (now - progress_timer_start) >= PROGRESS_CHECK_PERIOD:
                        progress = last_dist_checkpoint - dist_to_target
                        no_progress = (progress < MIN_PROGRESS_PER_PERIOD)
                        last_dist_checkpoint = dist_to_target
                        progress_timer_start = now

                    is_stalled = intends_forward and (wheels_slow or no_progress)

                    if is_stalled:
                        if stall_timer_start is None:
                            stall_timer_start = time.perf_counter()
                        if time.perf_counter() - stall_timer_start > STALL_DURATION_THRESHOLD:
                            print("\n🚨 Stall detected! Switching to ROTATING.")
                            robot_state = "ROTATING"
                            stall_timer_start = None
                            heading_settle_start = None
                    else:
                        stall_timer_start = None

            elif robot_state == "STABILIZING":
                # IMPROVED stabilization with stronger control and better damping

                # Calculate position error along current heading
                pos_err_along_heading = dist_to_target * math.cos(angle_error)

                # LARGER deadband for more stable stopping
                if abs(pos_err_along_heading) <= R_DONE:
                    pos_err_eff = 0.0
                else:
                    pos_err_eff = pos_err_along_heading

                # IMPROVED PI controller with better anti-windup
                pos_i_term = pos_i + pos_err_eff * KI_HOLD * env.control_dt
                pos_i = float(np.clip(pos_i_term, -pos_i_max, pos_i_max))  # Limit integrator windup

                # Only update integrator if not saturated
                if abs(pos_i_term) <= pos_i_max:
                    pos_i = pos_i_term

                # STRONGER position hold control with better damping
                v_hold_raw = (KP_HOLD * pos_err_eff + 
                             pos_i - 
                             KD_HOLD * v_avg)

                target_linear_vel = float(np.clip(v_hold_raw, -V_HOLD_MAX, V_HOLD_MAX))

                # MUCH MORE aggressive yaw damping to prevent rotation
                target_angular_vel = float(np.clip(-KD_YAW_STOP * yaw_rate_rad,
                                             -MAX_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY))

                # Reset integrator if truly at rest and at goal
                if (dist_to_target < R_DONE and abs(v_avg) < V_EPS):
                    pos_i = 0.0

                # Additional stabilization: if we're truly stable, reduce commands even more
                if is_truly_stable:
                    target_linear_vel *= 0.5   # Reduce position correction
                    target_angular_vel *= 0.8  # Reduce yaw damping slightly

            # --- IMPROVED Slew-limit commands for even smoother operation ---
            # More conservative slew rates when stabilizing
            current_slew_lin = SLEW_RATE_LIN if robot_state != "STABILIZING" else SLEW_RATE_LIN * 0.5
            current_slew_ang = SLEW_RATE_ANG if robot_state != "STABILIZING" else SLEW_RATE_ANG * 0.3

            target_linear_vel  = slew_limit(lin_cmd_prev, target_linear_vel, current_slew_lin, env.control_dt)
            target_angular_vel = slew_limit(ang_cmd_prev, target_angular_vel, current_slew_ang, env.control_dt)
            lin_cmd_prev, ang_cmd_prev = target_linear_vel, target_angular_vel

            # --- Calculate wheel velocities (base) ---
            target_vel_R = target_linear_vel + (target_angular_vel * WHEEL_BASE_M) / 2.0
            target_vel_L = target_linear_vel - (target_angular_vel * WHEEL_BASE_M) / 2.0

            # NEW: Per-wheel anchoring hold injected at goal to strongly oppose drift
            if robot_state == "STABILIZING" and wheel_anchor_L is not None and wheel_anchor_R is not None:
                # Ramp in hold gains to avoid step transients
                ramp_scale = 1.0
                if hold_engage_time is not None:
                    ramp_scale = max(0.0, min(1.0, (time.perf_counter() - hold_engage_time) / WHEEL_HOLD_RAMP_TIME))

                pos_err_L = pos_left_raw - wheel_anchor_L
                pos_err_R = pos_right_raw - wheel_anchor_R

                v_hold_L = -WHEEL_HOLD_KP * pos_err_L - WHEEL_HOLD_KD * actual_vel_left
                v_hold_R = -WHEEL_HOLD_KP * pos_err_R - WHEEL_HOLD_KD * actual_vel_right

                v_hold_L = float(np.clip(v_hold_L, -WHEEL_HOLD_MAX_VEL, WHEEL_HOLD_MAX_VEL))
                v_hold_R = float(np.clip(v_hold_R, -WHEEL_HOLD_MAX_VEL, WHEEL_HOLD_MAX_VEL))

                # Add small linear damping to kill slow drift
                v_damp = float(np.clip(-V_DAMP_GOAL * v_avg, -0.1, 0.1))

                target_vel_L += ramp_scale * (v_hold_L + v_damp)
                target_vel_R += ramp_scale * (v_hold_R + v_damp)

            # --- PI wheel controllers & RL base torques ---
            pi_torque_L = pid_left.update(target_vel_L, actual_vel_left)
            pi_torque_R = pid_right.update(target_vel_R, actual_vel_right)

            base_obs = env.get_balancing_observation(roll_rad, roll_rate_rad,
                                                     actual_vel_left, actual_vel_right,
                                                     target_vel_L, target_vel_R, device)
            with torch.no_grad():
                base_torques = base_policy(base_obs).squeeze(0).cpu().numpy()

            torque_left  = base_torques[0] + pi_torque_L * 0.5
            torque_right = base_torques[1] - pi_torque_R * 0.5

            # Final Torque Application (control always on)
            env.apply_torques([torque_left, torque_right])

            # Enhanced Display with stability information
            display_data = {
                'x_m': x_est, 'y_m': y_est, 'theta_rad': theta_est, 'dist_to_target': dist_to_target,
                'target_x_m': TARGET_X_M, 'target_y_m': TARGET_Y_M, 'reach_thresh_m': TARGET_REACHED_THRESHOLD,
                'state': robot_state, 'angle_error': angle_error,
                'rect_corners_m': rect_corners_m
            }
            dashboard.draw(display_data)

            # Enhanced status display
            status_suffix = ""
            if robot_state == "STABILIZING":
                if is_truly_stable:
                    status_suffix = " [STABLE✅]"
                elif stability_start_time is not None:
                    stable_time = time.perf_counter() - stability_start_time
                    status_suffix = f" [Stabilizing {stable_time:.1f}s]"
                else:
                    status_suffix = " [Settling]"

            print(f"\rState: {robot_state:11s}{status_suffix}|Pos:({x_est:5.2f},{y_est:5.2f})|Dist:{dist_to_target:4.2f}|AngleErr:{math.degrees(angle_error):5.1f}°|Roll:{math.degrees(roll_rad):5.1f}°", end="")

            time.sleep(max(0, env.control_dt - (time.perf_counter() - loop_start_time)))

    except (KeyboardInterrupt, SystemExit):
        print("\n✋ Stopped by user.")
    except Exception as e:
        print(f"🚨 A critical error occurred: {e}")
        traceback.print_exc()
    finally:
        if env: env.stop_motors()
        if dashboard: dashboard.close()
        print("\nScript finished.")