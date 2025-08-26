#!/usr/bin/env python3
"""
IMPROVED Inference Script for Autonomous Navigation with Enhanced EKF State Estimation.

KEY IMPROVEMENTS FOR PERFECT TARGET STOPPING:
1. Enhanced EKF with better IMU-encoder fusion and bias correction
2. Individual wheel encoder validation and slip detection
3. Robust position hold controller with active resistance to movement
4. Better IMU filtering with gyro bias compensation
5. Multi-layer stopping validation with stability monitoring
6. Wheel-specific target tracking and error correction
7. Enhanced sensor health monitoring and validation
"""

# ────────────────────────────────────────────────────────────────────
# Block 0: Core imports
# ────────────────────────────────────────────────────────────────────
import odrive
from odrive.enums import (
    AXIS_STATE_FULL_CALIBRATION_SEQUENCE,
    CONTROL_MODE_TORQUE_CONTROL,
    AXIS_STATE_IDLE,
    AXIS_STATE_CLOSED_LOOP_CONTROL,
)
import time
import numpy as np
import torch
import torch.nn as nn
import argparse
import os
import traceback
import math
import random
from collections import deque
from IMU_witc2 import SMBusDevice
import pygame

# ────────────────────────────────────────────────────────────────────
# Block 1: Enhanced Controllers, EKF, and Network Helpers
# ────────────────────────────────────────────────────────────────────

class EnhancedExtendedKalmanFilter:
    """
    Enhanced EKF with better IMU-encoder fusion, bias estimation, and validation.
    State: [x, y, theta, gyro_bias_z, v_x, v_y] - expanded state for better tracking
    """
    def __init__(self, initial_state, initial_covariance, process_noise, measurement_noise):
        # Extended state: [x, y, theta, gyro_bias_z, v_x, v_y]
        self.state = np.array(initial_state + [0.0, 0.0, 0.0], dtype=float)  # Add bias and velocities
        self.P = np.block([[np.array(initial_covariance), np.zeros((3, 3))],
                           [np.zeros((3, 3)), np.eye(3) * 0.1]])  # 6x6 covariance
        self.Q = np.block([[np.array(process_noise), np.zeros((3, 3))],
                           [np.zeros((3, 3)), np.diag([0.001, 0.01, 0.01])]])  # Process noise for bias and velocities
        self.R_odo = measurement_noise.get('odometry', 0.1)
        self.R_imu = measurement_noise.get('imu', 0.05)
        
        # Sensor validation
        self.encoder_health = {'left': True, 'right': True}
        self.imu_health = True
        self.last_encoder_readings = {'left': 0.0, 'right': 0.0}
        self.encoder_jump_threshold = 5.0  # rad/s max reasonable change
        
        # IMU filtering
        self.gyro_history = deque(maxlen=20)
        self.gyro_bias_estimate = 0.0
        self.gyro_variance = 0.0

    def validate_encoder_data(self, vel_left, vel_right, dt):
        """Validate encoder readings for jumps and inconsistencies"""
        valid = {'left': True, 'right': True}
        
        # Check for unreasonable velocity jumps
        if abs(vel_left - self.last_encoder_readings['left']) / dt > self.encoder_jump_threshold:
            valid['left'] = False
            print(f"⚠️ Left encoder jump detected: {vel_left:.2f} -> {self.last_encoder_readings['left']:.2f}")
            
        if abs(vel_right - self.last_encoder_readings['right']) / dt > self.encoder_jump_threshold:
            valid['right'] = False
            print(f"⚠️ Right encoder jump detected: {vel_right:.2f} -> {self.last_encoder_readings['right']:.2f}")
        
        # Update health status
        self.encoder_health['left'] = valid['left']
        self.encoder_health['right'] = valid['right']
        
        # Use previous values if current reading is invalid
        if not valid['left']:
            vel_left = self.last_encoder_readings['left']
        if not valid['right']:
            vel_right = self.last_encoder_readings['right']
            
        self.last_encoder_readings = {'left': vel_left, 'right': vel_right}
        return vel_left, vel_right

    def filter_imu_data(self, gyro_z):
        """Apply filtering and bias correction to IMU data"""
        # Add to history for bias estimation
        self.gyro_history.append(gyro_z)
        
        if len(self.gyro_history) >= 10:
            # Simple bias estimation when robot should be stationary
            recent_gyro = np.array(list(self.gyro_history)[-10:])
            self.gyro_variance = np.var(recent_gyro)
            
            # If variance is low, estimate bias
            if self.gyro_variance < 0.01:  # Low movement
                self.gyro_bias_estimate = np.mean(recent_gyro)
        
        # Apply bias correction
        corrected_gyro = gyro_z - self.gyro_bias_estimate
        
        # Update state-based bias estimate
        self.state[3] = 0.9 * self.state[3] + 0.1 * self.gyro_bias_estimate
        
        return corrected_gyro

    def predict(self, control_input, dt):
        """Enhanced prediction with better modeling"""
        v, omega = control_input
        x, y, theta, bias, vx, vy = self.state
        
        # Corrected angular velocity
        omega_corrected = omega - bias
        
        # State transition with velocity states
        new_x = x + vx * dt
        new_y = y + vy * dt
        new_theta = theta + omega_corrected * dt
        
        # Update velocity estimates (simple integration)
        new_vx = v * math.cos(theta)
        new_vy = v * math.sin(theta)
        
        # Normalize angle
        new_theta = (new_theta + np.pi) % (2 * np.pi) - np.pi
        
        self.state = np.array([new_x, new_y, new_theta, bias, new_vx, new_vy])
        
        # Enhanced Jacobian
        F = np.array([
            [1, 0, -vx * dt * math.sin(theta), 0, dt, 0],
            [0, 1,  vx * dt * math.cos(theta), 0, 0, dt],
            [0, 0,  1, -dt, 0, 0],
            [0, 0,  0, 0.99, 0, 0],  # Bias decays slowly
            [0, 0, -v * math.sin(theta), 0, 0.95, 0],  # Velocity decay
            [0, 0,  v * math.cos(theta), 0, 0, 0.95]
        ])
        
        self.P = F @ self.P @ F.T + self.Q

    def update_odometry(self, measured_velocity, wheel_base):
        """Update with wheel odometry measurement"""
        if not (self.encoder_health['left'] and self.encoder_health['right']):
            return  # Skip update if encoders are unhealthy
            
        # Measurement model for velocity
        H = np.array([[0, 0, 0, 0, 1, 0]])  # Observe linear velocity
        
        # Innovation
        z = np.array([measured_velocity])
        h = H @ self.state
        y = z - h
        
        # Innovation covariance
        S = H @ self.P @ H.T + np.array([[self.R_odo]])
        
        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # Update
        self.state = self.state + K.flatten() * y[0]
        self.P = (np.eye(6) - K @ H) @ self.P

    def update_imu(self, measured_gyro):
        """Update with IMU gyroscope measurement"""
        if not self.imu_health:
            return
            
        # Measurement model for angular velocity
        H = np.array([[0, 0, 0, 1, 0, 0]])  # Observe gyro bias
        
        # Innovation (compare measured vs expected based on bias)
        expected_gyro = self.state[3]  # Current bias estimate
        y = np.array([measured_gyro - expected_gyro])
        
        # Innovation covariance
        S = H @ self.P @ H.T + np.array([[self.R_imu]])
        
        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # Update
        self.state = self.state + K.flatten() * y[0]
        self.P = (np.eye(6) - K @ H) @ self.P

class RobustPI:
    """Enhanced PI controller with better anti-windup and validation"""
    def __init__(self, kp, ki, dt, sat):
        self.kp, self.ki, self.dt, self.sat = kp, ki, dt, sat
        self.int_err = 0.0
        self.last_u = 0.0
        self.error_history = deque(maxlen=10)
        
    def update(self, ref, meas, override_antiwindup=False):
        """Enhanced PI with better anti-windup and error validation"""
        err = ref - meas
        self.error_history.append(err)
        
        # Detect oscillations or sensor issues
        if len(self.error_history) >= 5:
            recent_errors = np.array(list(self.error_history)[-5:])
            if np.std(recent_errors) > 5 * abs(np.mean(recent_errors)) and not override_antiwindup:
                # High oscillation detected, reduce integration
                integration_factor = 0.5
            else:
                integration_factor = 1.0
        else:
            integration_factor = 1.0
        
        # Proportional term
        p = self.kp * err
        
        # Integral term with conditional integration
        potential_i = self.int_err + err * self.dt * self.ki * integration_factor
        u_unsat = p + potential_i
        u = np.clip(u_unsat, -self.sat, self.sat)
        
        # Advanced anti-windup: only integrate when not saturating in direction of error
        if (u == u_unsat) or (np.sign(u_unsat - u) != np.sign(err)):
            self.int_err = potential_i
        
        # Additional anti-windup: limit integrator magnitude
        self.int_err = np.clip(self.int_err, -self.sat * 0.8, self.sat * 0.8)
        
        self.last_u = u
        return u

    def reset(self):
        self.int_err = 0.0
        self.last_u = 0.0
        self.error_history.clear()

class StudentStandalonePolicy(nn.Module):
    def __init__(self, observation_dim, action_dim, max_action_value):
        super().__init__()
        self.max_action_value = max_action_value
        self.network = nn.Sequential(
            nn.Linear(observation_dim, 32), nn.ELU(),
            nn.Linear(32, 32), nn.ELU(),
            nn.Linear(32, action_dim), nn.Tanh(),
        )
    def forward(self, obs): return self.network(obs) * self.max_action_value

# ────────────────────────────────────────────────────────────────────
# Block 2: Enhanced Hardware Environment with Validation
# ────────────────────────────────────────────────────────────────────

class EnhancedBalancingRobotEnv:
    """Enhanced environment with better sensor validation and health monitoring"""
    def __init__(self, control_freq=200):
        print("🔎 Searching for ODrive...")
        try:
            self.odrv = odrive.find_any()
            if self.odrv is None:
                raise RuntimeError("No ODrive found. Check USB connection and power.")
            print(f"✓ ODrive found (S/N: {self.odrv.serial_number})")
        except Exception as e:
            print(f"🚨 ERROR: Could not connect to ODrive. {e}")
            raise

        print("🔎 Searching for IMU...")
        try:
            self.imu = SMBusDevice(logger_func=print)
            print("✓ IMU connection object created.")
        except Exception as e:
            print(f"🚨 ERROR: Could not connect to IMU. Check I2C wiring. {e}")
            raise

        self.control_dt = 1.0 / control_freq
        self.max_total_torque = 2.0
        self.roll_norm_factor = 1.6335
        self.wheel_vel_norm_factor = 20.0
        self.roll_speed_norm_factor = 4.2
        
        # Enhanced monitoring
        self.encoder_error_count = {'left': 0, 'right': 0}
        self.imu_error_count = 0
        self.last_encoder_check = time.time()
        self.encoder_check_interval = 1.0  # Check every second

    def validate_encoders(self):
        """Perform encoder health checks"""
        try:
            # Check if encoders are responding and have reasonable values
            left_pos = self.odrv.axis0.encoder.pos_estimate
            right_pos = self.odrv.axis1.encoder.pos_estimate
            left_vel = self.odrv.axis0.encoder.vel_estimate
            right_vel = self.odrv.axis1.encoder.vel_estimate
            
            # Check for NaN or extremely large values
            if (not np.isfinite(left_pos) or not np.isfinite(right_pos) or 
                not np.isfinite(left_vel) or not np.isfinite(right_vel) or
                abs(left_vel) > 100 or abs(right_vel) > 100):
                raise ValueError("Encoder readings invalid")
                
            # Check encoder error flags
            if (self.odrv.axis0.encoder.error != 0 or self.odrv.axis1.encoder.error != 0):
                raise ValueError(f"Encoder errors: L={self.odrv.axis0.encoder.error}, R={self.odrv.axis1.encoder.error}")
                
            return True
            
        except Exception as e:
            print(f"⚠️ Encoder validation failed: {e}")
            return False

    def get_safe_encoder_readings(self):
        """Get encoder readings with validation and fallback"""
        try:
            if time.time() - self.last_encoder_check > self.encoder_check_interval:
                encoder_health = self.validate_encoders()
                self.last_encoder_check = time.time()
                if not encoder_health:
                    self.encoder_error_count['left'] += 1
                    self.encoder_error_count['right'] += 1
            
            left_vel = -self.odrv.axis0.encoder.vel_estimate
            right_vel = self.odrv.axis1.encoder.vel_estimate
            
            # Additional validation
            if not (np.isfinite(left_vel) and np.isfinite(right_vel)):
                raise ValueError("Non-finite encoder values")
                
            return left_vel, right_vel, True
            
        except Exception as e:
            print(f"⚠️ Encoder read error: {e}")
            return 0.0, 0.0, False

    def get_safe_imu_readings(self):
        """Get IMU readings with validation and filtering"""
        try:
            roll_rad, roll_rate_rad, yaw_rate_rad = self.imu.read_data()
            
            # Validate readings
            if not (np.isfinite(roll_rad) and np.isfinite(roll_rate_rad) and np.isfinite(yaw_rate_rad)):
                raise ValueError("Non-finite IMU values")
            
            # Check for reasonable ranges
            if (abs(roll_rad) > np.pi or abs(roll_rate_rad) > 50 or abs(yaw_rate_rad) > 50):
                raise ValueError("IMU values out of reasonable range")
                
            return roll_rad, roll_rate_rad, yaw_rate_rad, True
            
        except Exception as e:
            print(f"⚠️ IMU read error: {e}")
            self.imu_error_count += 1
            return 0.0, 0.0, 0.0, False

    def calibrate(self):
        print("⚙️ Calibrating motors...")
        self.odrv.axis0.requested_state = AXIS_STATE_FULL_CALIBRATION_SEQUENCE
        self.odrv.axis1.requested_state = AXIS_STATE_FULL_CALIBRATION_SEQUENCE
        time.sleep(15)
        
        for ax in (self.odrv.axis0, self.odrv.axis1):
            ax.controller.config.control_mode = CONTROL_MODE_TORQUE_CONTROL
            ax.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
        time.sleep(0.5)
        
        if not (self.odrv.axis0.current_state == AXIS_STATE_CLOSED_LOOP_CONTROL and 
                self.odrv.axis1.current_state == AXIS_STATE_CLOSED_LOOP_CONTROL):
            raise ConnectionError("Motors did not enter closed-loop control.")
        
        # Post-calibration encoder validation
        if not self.validate_encoders():
            raise ConnectionError("Encoder validation failed after calibration.")
            
        print("✓ Calibration complete with encoder validation")

    def get_balancing_observation(self, roll_rad, roll_vel_rad, left_vel, right_vel, target_vel_left, target_vel_right, device):
        obs = np.zeros(6, dtype=np.float32)
        obs[0] = roll_rad / self.roll_norm_factor
        obs[1] = (right_vel - target_vel_right) / self.wheel_vel_norm_factor
        obs[2] = (left_vel - target_vel_left) / self.wheel_vel_norm_factor
        obs[3] = roll_vel_rad / self.roll_speed_norm_factor
        return torch.as_tensor(obs, device=device).unsqueeze(0)

    def apply_torques(self, torque_vec):
        left_t, right_t = np.clip(torque_vec, -self.max_total_torque, self.max_total_torque)
        try:
            self.odrv.axis0.controller.input_torque = -left_t
            self.odrv.axis1.controller.input_torque = -right_t
        except Exception as e:
            print(f"⚠️ Torque application error: {e}")

    def stop_motors(self):
        print("Stopping motors...")
        try:
            for ax in (self.odrv.axis0, self.odrv.axis1):
                ax.requested_state = AXIS_STATE_IDLE
            time.sleep(0.2)
        except Exception as e:
            print(f"⚠️ Motor stop error: {e}")

class RobotDashboard:
    # This class remains unchanged from the original
    def __init__(self):
        pygame.init()
        self.width, self.height = 800, 800
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Enhanced Robot EKF Navigation Dashboard")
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
        
        # Grid lines
        for i in range(-5, 6):
            pygame.draw.line(self.screen, self.GRAY, self.world_to_screen(i*0.5, -5), self.world_to_screen(i*0.5, 5), 1)
            pygame.draw.line(self.screen, self.GRAY, self.world_to_screen(-5, i*0.5), self.world_to_screen(5, i*0.5), 1)
        
        if 'rect_corners_m' in data:
            screen_corners = [self.world_to_screen(x, y) for x, y in data['rect_corners_m']]
            pygame.draw.lines(self.screen, self.BLUE, True, screen_corners, 2)
        
        # Target and robot visualization
        pygame.draw.line(self.screen, self.BLACK, robot_pos_px, target_pos_px, 2)
        pygame.draw.circle(self.screen, self.GREEN, target_pos_px, 10)
        pygame.draw.circle(self.screen, self.GREEN, target_pos_px, int(data['reach_thresh_m'] * self.pixels_per_meter), 2)
        
        robot_color = self.RED
        if data['state'] == "ROTATING": robot_color = self.PURPLE
        if data['state'] == "STABILIZING": robot_color = self.BLUE
        pygame.draw.circle(self.screen, robot_color, robot_pos_px, 15)
        
        # Robot heading indicator
        theta = data['theta_rad']
        line_len = 25
        end_x = robot_pos_px[0] + line_len * math.cos(theta)
        end_y = robot_pos_px[1] - line_len * math.sin(theta)
        pygame.draw.line(self.screen, self.BLACK, robot_pos_px, (end_x, end_y), 4)
        
        # Status text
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
        
        # Enhanced status information
        if 'encoder_health' in data:
            health_color = self.GREEN if all(data['encoder_health'].values()) else self.RED
            draw_text(f"Encoders: L={data['encoder_health']['left']}, R={data['encoder_health']['right']}", health_color)
        
        if 'gyro_bias' in data:
            draw_text(f"Gyro Bias: {data['gyro_bias']:.3f} rad/s", self.BLACK)
        
        pygame.display.flip()

    def close(self): pygame.quit()

# ────────────────────────────────────────────────────────────────────
# Block 3: Enhanced Main Execution with Robust Stopping
# ────────────────────────────────────────────────────────────────────

def reset_run_state(pid_left, pid_right, rect_length_m, visual_width_m):
    """Enhanced reset with better initial state estimation"""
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
    
    # Enhanced EKF with measurement noise parameters
    ekf = EnhancedExtendedKalmanFilter(
        initial_state=[initial_x, initial_y, initial_theta],
        initial_covariance=[[0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]],
        process_noise=[[0.005, 0, 0], [0, 0.005, 0], [0, 0, 0.001]],
        measurement_noise={'odometry': 0.1, 'imu': 0.05}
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

class WheelTargetTracker:
    """Individual wheel target tracking for precise stopping"""
    def __init__(self, wheel_name, kp=1.0, ki=0.2, kd=0.1, dt=0.005):
        self.name = wheel_name
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self.target_position = 0.0
        self.integral = 0.0
        self.last_error = 0.0
        self.position_locked = False
        self.lock_position = 0.0
        
    def set_target_position(self, target_pos):
        """Set absolute target position for wheel"""
        self.target_position = target_pos
        
    def lock_at_current_position(self, current_pos):
        """Lock wheel at current position for holding"""
        self.position_locked = True
        self.lock_position = current_pos
        self.integral = 0.0  # Reset integrator
        print(f"🔒 {self.name} wheel locked at position {current_pos:.3f}")
        
    def unlock_position(self):
        """Unlock wheel position"""
        self.position_locked = False
        self.integral = 0.0
        
    def get_hold_torque(self, current_pos, current_vel):
        """Calculate torque to hold position"""
        if not self.position_locked:
            return 0.0
            
        # PID control to hold position
        error = self.lock_position - current_pos
        self.integral += error * self.dt
        self.integral = np.clip(self.integral, -1.0, 1.0)  # Anti-windup
        
        derivative = (error - self.last_error) / self.dt
        self.last_error = error
        
        # Strong position hold + velocity damping
        torque = (self.kp * error + 
                 self.ki * self.integral + 
                 self.kd * derivative - 
                 0.5 * current_vel)  # Velocity damping
        
        return np.clip(torque, -0.5, 0.5)  # Limit hold torque

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Run the enhanced robot with improved EKF-based navigation.")
    parser.add_argument("--model_path", default="student_standalone.pth", help="Path to base balancing policy.")
    parser.add_argument("--device", default="auto", help="'cpu', 'cuda' or 'auto'")
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    env, dashboard = None, None
    try:
        # --- ENHANCED Parameters for Perfect Stopping ---
        RECTANGLE_LENGTH_M = 1.8
        WHEEL_BASE_M = 0.22
        VISUAL_WIDTH_MULTIPLIER = 6

        MAX_LINEAR_VELOCITY = 2.0
        MAX_ANGULAR_VELOCITY = 3.5

        K_P_DISTANCE = 8.5
        K_P_ANGLE = 8.0
        K_D_ANGLE = 0.6

        TARGET_REACHED_THRESHOLD = 0.08  # Tighter threshold
        ANGLE_THRESHOLD_BASE = math.radians(4)  # Tighter angle tolerance
        ANGLE_THRESHOLD_NEAR = math.radians(8)
        ANGLE_DEADBAND = math.radians(0.5)  # Smaller deadband
        HEADING_SETTLE_TIME = 0.15

        VEL_KP, VEL_KI = 3.0, 3.2  # Stronger velocity control

        # Enhanced stall detection
        STALL_VELOCITY_THRESHOLD = 0.03
        STALL_DURATION_THRESHOLD = 0.2
        PROGRESS_CHECK_PERIOD = 0.30
        MIN_PROGRESS_PER_PERIOD = 0.02
        VEL_EMA_ALPHA = 0.2

        # Slew limits
        SLEW_RATE_LIN = 4.0  # Faster response
        SLEW_RATE_ANG = 10.0

        # Near-goal slowdown
        SLOW_ZONE_M = 0.25
        MIN_FORWARD_WHEN_ALIGNED = 0.0

        # ENHANCED Goal-stop parameters for perfect stability
        A_BRAKE = 1.5                                  # m/s^2, stronger braking
        R_DONE  = 0.05                                 # m, TIGHT deadband for "at goal"
        KP_HOLD, KI_HOLD, KD_HOLD = 1.2, 0.25, 0.8   # MUCH STRONGER position hold gains
        V_HOLD_MAX = 0.10                              # m/s cap for hold
        V_EPS = 0.008                                  # m/s, very strict "stopped" threshold

        # ENHANCED Stabilization latch
        LATCH_RADIUS = 0.12                            # m; tighter capture radius
        LATCH_HYST   = 0.002                          # m; minimal hysteresis
        KD_YAW_STOP  = 3.0                            # Very aggressive yaw damping

        # ENHANCED Stability monitoring
        STABLE_TIME_REQUIRED = 0.3                    # seconds robot must be stable
        STABLE_VEL_THRESH = 0.005                     # m/s threshold for "stable"
        STABLE_DIST_THRESH = 0.04                     # m distance threshold for "stable"

        # NEW: Wheel-specific position locking
        WHEEL_LOCK_ENABLE = True
        WHEEL_LOCK_VELOCITY_THRESH = 0.01             # Lock wheels when this slow
        WHEEL_LOCK_DISTANCE_THRESH = 0.06             # Lock when this close to target

        # --- Initialization ---
        dashboard = RobotDashboard()
        env = EnhancedBalancingRobotEnv()
        base_policy = StudentStandalonePolicy(6, 2, env.max_total_torque).to(device)
        base_policy.load_state_dict(torch.load(args.model_path, map_location=device)); base_policy.eval()
        print(f"✓ Loaded base policy from {args.model_path}")

        env.calibrate()
        input("Enhanced calibration done. Place robot, click Pygame window, and press <Enter> to start...")

        # Enhanced PI controllers
        pid_left = RobustPI(VEL_KP, VEL_KI, env.control_dt, sat=env.max_total_torque / 2)
        pid_right = RobustPI(VEL_KP, VEL_KI, env.control_dt, sat=env.max_total_torque / 2)
        
        # Wheel position trackers
        wheel_left = WheelTargetTracker("LEFT", kp=1.5, ki=0.3, kd=0.2, dt=env.control_dt)
        wheel_right = WheelTargetTracker("RIGHT", kp=1.5, ki=0.3, kd=0.2, dt=env.control_dt)
        
        # visual_width is the source of truth for placement
        visual_width = WHEEL_BASE_M * VISUAL_WIDTH_MULTIPLIER
        rect_corners_m = [
            (-visual_width/2, -RECTANGLE_LENGTH_M/2), (visual_width/2, -RECTANGLE_LENGTH_M/2),
            (visual_width/2,  RECTANGLE_LENGTH_M/2), (-visual_width/2,  RECTANGLE_LENGTH_M/2)
        ]

        # Enhanced EKF initialization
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

        # Enhanced goal-stop state
        pos_i = 0.0
        pos_i_max = 0.2  # Tighter integrator limit

        # ENHANCED Stabilization latch + crossing detection
        goal_latched = False
        min_dist_seen = float('inf')
        
        # Enhanced stability monitoring
        stability_start_time = None
        is_truly_stable = False
        
        # NEW: Wheel locking state
        wheels_locked = False

        running = True
        print(f"🚀 Enhanced navigation running... Target: ({TARGET_X_M:.2f}, {TARGET_Y_M:.2f}). Press 'Q' to reset.")
        
        while running:
            loop_start_time = time.perf_counter()

            event_status = dashboard.handle_events()
            if event_status == "QUIT":
                running = False
                continue
            elif event_status == "RESET":
                ekf, robot_state, TARGET_X_M, TARGET_Y_M = reset_run_state(pid_left, pid_right, RECTANGLE_LENGTH_M, visual_width)
                # Reset all enhanced state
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
                wheels_locked = False
                wheel_left.unlock_position()
                wheel_right.unlock_position()
                print(f"Key 'Q' pressed. Enhanced run reset.")
                continue

            # ENHANCED Sensor Reads with validation
            vel_left_raw, vel_right_raw, encoders_valid = env.get_safe_encoder_readings()
            roll_rad, roll_rate_rad, yaw_rate_rad_raw, imu_valid = env.get_safe_imu_readings()
            
            # Enhanced IMU filtering and bias correction
            yaw_rate_rad = ekf.filter_imu_data(yaw_rate_rad_raw)
            
            # Enhanced encoder validation and filtering
            vel_left_raw, vel_right_raw = ekf.validate_encoder_data(vel_left_raw, vel_right_raw, env.control_dt)

            # EMA smoothing of wheel velocities
            v_left_ema  = (1 - VEL_EMA_ALPHA) * v_left_ema  + VEL_EMA_ALPHA * vel_left_raw
            v_right_ema = (1 - VEL_EMA_ALPHA) * v_right_ema + VEL_EMA_ALPHA * vel_right_raw
            actual_vel_left = v_left_ema
            actual_vel_right = v_right_ema

            # Enhanced EKF Update with sensor fusion
            v_avg = (actual_vel_left + actual_vel_right) / 2.0
            ekf.predict([v_avg, yaw_rate_rad], env.control_dt)
            
            # Update EKF with measurements
            if encoders_valid:
                ekf.update_odometry(v_avg, WHEEL_BASE_M)
            if imu_valid:
                ekf.update_imu(yaw_rate_rad_raw)
            
            x_est, y_est, theta_est = ekf.state[:3]

            # Navigation Calculations
            dx, dy = (TARGET_X_M - x_est), (TARGET_Y_M - y_est)
            dist_to_target = math.hypot(dx, dy)
            angle_to_target = math.atan2(dy, dx)
            angle_error = wrap_pi(angle_to_target - theta_est)

            # Track closest approach for crossing detection
            if dist_to_target < min_dist_seen:
                min_dist_seen = dist_to_target

            # ENHANCED Stabilization latch conditions
            if not goal_latched:
                direct_reach = dist_to_target < TARGET_REACHED_THRESHOLD
                crossed = (min_dist_seen <= LATCH_RADIUS) and (dist_to_target > min_dist_seen + LATCH_HYST)
                
                if direct_reach or crossed:
                    goal_latched = True
                    robot_state = "STABILIZING"
                    # Reset ALL controllers
                    pid_left.reset()
                    pid_right.reset()
                    pos_i = 0.0
                    heading_settle_start = None
                    stall_timer_start = None
                    stability_start_time = None
                    is_truly_stable = False
                    wheels_locked = False
                    wheel_left.unlock_position()
                    wheel_right.unlock_position()
                    print(f"\n🎯 ENHANCED GOAL LATCHED! Entering enhanced stabilization mode.")

            # Force STABILIZING if latched
            if goal_latched:
                robot_state = "STABILIZING"

            # ENHANCED Stability monitoring
            if robot_state == "STABILIZING":
                currently_stable = (abs(v_avg) < STABLE_VEL_THRESH and 
                                  dist_to_target < STABLE_DIST_THRESH)
                
                if currently_stable:
                    if stability_start_time is None:
                        stability_start_time = time.perf_counter()
                    elif (time.perf_counter() - stability_start_time) > STABLE_TIME_REQUIRED:
                        if not is_truly_stable:
                            print(f"\n✅ Robot is now TRULY STABLE at target with enhanced control!")
                            is_truly_stable = True
                else:
                    stability_start_time = None
                    is_truly_stable = False

            # NEW: Enhanced wheel locking logic
            if (WHEEL_LOCK_ENABLE and robot_state == "STABILIZING" and 
                not wheels_locked and dist_to_target < WHEEL_LOCK_DISTANCE_THRESH and
                abs(v_avg) < WHEEL_LOCK_VELOCITY_THRESH):
                
                # Lock wheels at current position
                try:
                    left_pos = env.odrv.axis0.encoder.pos_estimate
                    right_pos = env.odrv.axis1.encoder.pos_estimate
                    wheel_left.lock_at_current_position(left_pos)
                    wheel_right.lock_at_current_position(right_pos)
                    wheels_locked = True
                    print(f"\n🔒 WHEELS LOCKED for ultimate precision!")
                except Exception as e:
                    print(f"⚠️ Wheel locking failed: {e}")

            # Adaptive heading threshold
            ANGLE_THRESHOLD = ANGLE_THRESHOLD_BASE if dist_to_target < SLOW_ZONE_M else ANGLE_THRESHOLD_NEAR

            # --- ENHANCED State Machine Logic ---
            target_linear_vel, target_angular_vel = 0.0, 0.0

            if robot_state == "ROTATING" and not goal_latched:
                stall_timer_start = None

                if abs(angle_error) < ANGLE_THRESHOLD:
                    if heading_settle_start is None:
                        heading_settle_start = time.perf_counter()
                    settled = (time.perf_counter() - heading_settle_start) >= HEADING_SETTLE_TIME
                    if settled:
                        robot_state = "FORWARD"
                        heading_settle_start = None
                else:
                    heading_settle_start = None

                # Enhanced PD heading control
                err_for_ctrl = 0.0 if abs(angle_error) < ANGLE_DEADBAND else angle_error
                omega_cmd = K_P_ANGLE * err_for_ctrl - K_D_ANGLE * yaw_rate_rad
                target_angular_vel = np.clip(omega_cmd, -MAX_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY)
                target_linear_vel = 0.0

            elif robot_state == "FORWARD" and not goal_latched:
                if abs(angle_error) > ANGLE_THRESHOLD * 1.5:
                    robot_state = "ROTATING"
                    stall_timer_start = None
                    heading_settle_start = None
                    err_for_ctrl = 0.0 if abs(angle_error) < ANGLE_DEADBAND else angle_error
                    target_angular_vel = np.clip(K_P_ANGLE * err_for_ctrl - K_D_ANGLE * yaw_rate_rad,
                                                 -MAX_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY)
                    target_linear_vel = 0.0
                else:
                    # Enhanced forward control with better braking profile
                    base_v = min(K_P_DISTANCE * dist_to_target, MAX_LINEAR_VELOCITY)
                    v_brake = math.sqrt(max(0.0, 2.0 * A_BRAKE * max(dist_to_target - R_DONE, 0.0)))
                    cos_gate = max(0.0, math.cos(angle_error)) ** 2.0  # Stronger alignment requirement
                    
                    target_linear_vel = min(base_v, v_brake) * cos_gate

                    err_for_ctrl = 0.0 if abs(angle_error) < ANGLE_DEADBAND else angle_error
                    target_angular_vel = np.clip(K_P_ANGLE * err_for_ctrl - K_D_ANGLE * yaw_rate_rad,
                                                 -MAX_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY)

                    # Enhanced stall detection (unchanged logic but improved thresholds)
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
                            print("\n🚨 Enhanced stall detected! Switching to ROTATING.")
                            robot_state = "ROTATING"
                            stall_timer_start = None
                            heading_settle_start = None
                    else:
                        stall_timer_start = None

            elif robot_state == "STABILIZING":
                # ULTIMATE stabilization with wheel locking and enhanced control
                
                pos_err_along_heading = dist_to_target * math.cos(angle_error)
                
                if abs(pos_err_along_heading) <= R_DONE:
                    pos_err_eff = 0.0
                else:
                    pos_err_eff = pos_err_along_heading

                # Enhanced PI controller with stronger gains
                pos_i_term = pos_i + pos_err_eff * KI_HOLD * env.control_dt
                pos_i = np.clip(pos_i_term, -pos_i_max, pos_i_max)
                
                if abs(pos_i_term) <= pos_i_max:
                    pos_i = pos_i_term

                # ULTIMATE position hold control
                v_hold_raw = (KP_HOLD * pos_err_eff + 
                             pos_i - 
                             KD_HOLD * v_avg)
                
                target_linear_vel = float(np.clip(v_hold_raw, -V_HOLD_MAX, V_HOLD_MAX))

                # ULTIMATE yaw damping
                target_angular_vel = np.clip(-KD_YAW_STOP * yaw_rate_rad,
                                             -MAX_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY)

                # Reset integrator when at rest
                if (dist_to_target < R_DONE and abs(v_avg) < V_EPS):
                    pos_i = 0.0

                # Additional stabilization for truly stable state
                if is_truly_stable:
                    target_linear_vel *= 0.3   # Minimal position correction
                    target_angular_vel *= 0.5  # Reduced yaw damping

            # ENHANCED Slew-limit commands
            current_slew_lin = SLEW_RATE_LIN if robot_state != "STABILIZING" else SLEW_RATE_LIN * 0.3
            current_slew_ang = SLEW_RATE_ANG if robot_state != "STABILIZING" else SLEW_RATE_ANG * 0.2
            
            target_linear_vel  = slew_limit(lin_cmd_prev, target_linear_vel, current_slew_lin, env.control_dt)
            target_angular_vel = slew_limit(ang_cmd_prev, target_angular_vel, current_slew_ang, env.control_dt)
            lin_cmd_prev, ang_cmd_prev = target_linear_vel, target_angular_vel

            # --- Calculate wheel velocities and enhanced torques ---
            target_vel_R = target_linear_vel + (target_angular_vel * WHEEL_BASE_M) / 2.0
            target_vel_L = target_linear_vel - (target_angular_vel * WHEEL_BASE_M) / 2.0

            # Enhanced PI control with override for locked wheels
            override_windup = wheels_locked  # Allow stronger control when locked
            pi_torque_L = pid_left.update(target_vel_L, actual_vel_left, override_windup)
            pi_torque_R = pid_right.update(target_vel_R, actual_vel_right, override_windup)

            # Base balancing policy
            base_obs = env.get_balancing_observation(roll_rad, roll_rate_rad,
                                                     actual_vel_left, actual_vel_right,
                                                     target_vel_L, target_vel_R, device)
            with torch.no_grad():
                base_torques = base_policy(base_obs).squeeze(0).cpu().numpy()

            # ENHANCED torque combination with wheel locking
            torque_left  = base_torques[0] + pi_torque_L * 0.6  # Stronger PI influence
            torque_right = base_torques[1] - pi_torque_R * 0.6

            # NEW: Add wheel position hold torques when locked
            if wheels_locked:
                try:
                    left_pos = env.odrv.axis0.encoder.pos_estimate
                    right_pos = env.odrv.axis1.encoder.pos_estimate
                    
                    hold_torque_L = wheel_left.get_hold_torque(left_pos, actual_vel_left)
                    hold_torque_R = wheel_right.get_hold_torque(right_pos, actual_vel_right)
                    
                    torque_left += hold_torque_L
                    torque_right += hold_torque_R
                except Exception as e:
                    print(f"⚠️ Wheel hold torque error: {e}")

            # Final enhanced torque application
            env.apply_torques([torque_left, torque_right])

            # Enhanced display with sensor health
            display_data = {
                'x_m': x_est, 'y_m': y_est, 'theta_rad': theta_est, 'dist_to_target': dist_to_target,
                'target_x_m': TARGET_X_M, 'target_y_m': TARGET_Y_M, 'reach_thresh_m': TARGET_REACHED_THRESHOLD,
                'state': robot_state, 'angle_error': angle_error,
                'rect_corners_m': rect_corners_m,
                'encoder_health': ekf.encoder_health,
                'gyro_bias': ekf.state[3]
            }
            dashboard.draw(display_data)

            # Enhanced status display
            status_suffix = ""
            if robot_state == "STABILIZING":
                if wheels_locked:
                    status_suffix = " [LOCKED🔒]"
                elif is_truly_stable:
                    status_suffix = " [STABLE✅]"
                elif stability_start_time is not None:
                    stable_time = time.perf_counter() - stability_start_time
                    status_suffix = f" [Stabilizing {stable_time:.1f}s]"
                else:
                    status_suffix = " [Settling]"

            encoder_status = "✓" if all(ekf.encoder_health.values()) else "⚠"
            imu_status = "✓" if imu_valid else "⚠"
            
            print(f"\rState: {robot_state:11s}{status_suffix}|Pos:({x_est:5.2f},{y_est:5.2f})|Dist:{dist_to_target:4.2f}|AngleErr:{math.degrees(angle_error):5.1f}°|Roll:{math.degrees(roll_rad):5.1f}°|Enc:{encoder_status}|IMU:{imu_status}", end="")

            time.sleep(max(0, env.control_dt - (time.perf_counter() - loop_start_time)))

    except (KeyboardInterrupt, SystemExit):
        print("\n✋ Enhanced navigation stopped by user.")
    except Exception as e:
        print(f"🚨 A critical error occurred in enhanced navigation: {e}")
        traceback.print_exc()
    finally:
        if env: env.stop_motors()
        if dashboard: dashboard.close()
        print("\nEnhanced navigation script finished.")