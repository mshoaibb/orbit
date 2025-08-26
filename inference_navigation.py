#!/usr/bin/env python3
"""
Enhanced Inference Script for Autonomous Navigation with Advanced EKF State Estimation.

MAJOR IMPROVEMENTS FOR PRECISE TARGET STOPPING:
1. Enhanced EKF with sensor validation and outlier rejection
2. Individual wheel monitoring and control for uneven surfaces
3. Adaptive control parameters based on ground conditions
4. Comprehensive sensor diagnostics and calibration validation
5. Multi-layer stabilization with disturbance rejection
6. Real-time sensor health monitoring
7. Advanced position hold with predictive control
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
from IMU_witc2 import SMBusDevice
import pygame
from collections import deque
import warnings

# ────────────────────────────────────────────────────────────────────
# Block 1: Enhanced Controllers, EKF, and Network Helpers
# ────────────────────────────────────────────────────────────────────

class SensorValidator:
    """Validates sensor readings and detects outliers."""
    def __init__(self, window_size=10, outlier_threshold=3.0):
        self.window_size = window_size
        self.outlier_threshold = outlier_threshold
        self.history = {}
        
    def validate_reading(self, sensor_name, value, expected_range=None):
        """Validate a sensor reading and return filtered value."""
        if sensor_name not in self.history:
            self.history[sensor_name] = deque(maxlen=self.window_size)
        
        history = self.history[sensor_name]
        
        # Range check
        if expected_range and not (expected_range[0] <= value <= expected_range[1]):
            if len(history) > 0:
                return history[-1]  # Return last valid value
            return 0.0
        
        # Outlier detection using moving statistics
        if len(history) >= 3:
            recent_mean = np.mean(list(history)[-3:])
            recent_std = np.std(list(history)[-3:]) + 1e-6
            z_score = abs(value - recent_mean) / recent_std
            
            if z_score > self.outlier_threshold:
                # Outlier detected, return filtered value
                return recent_mean
        
        history.append(value)
        return value

class EnhancedExtendedKalmanFilter:
    """
    Enhanced EKF with sensor validation, adaptive noise, and health monitoring.
    State: [x, y, theta, x_dot, y_dot, theta_dot] - position, orientation, and velocities.
    """
    def __init__(self, initial_state, initial_covariance, base_process_noise, base_measurement_noise):
        self.state = np.array(initial_state, dtype=float)
        self.P = np.array(initial_covariance, dtype=float)
        self.Q_base = np.array(base_process_noise, dtype=float)
        self.R_base = np.array(base_measurement_noise, dtype=float)
        
        # Adaptive noise parameters
        self.innovation_history = deque(maxlen=20)
        self.sensor_validator = SensorValidator()
        
        # Sensor health monitoring
        self.imu_health = 1.0
        self.encoder_health = 1.0
        self.last_update_time = time.perf_counter()
        
    def predict(self, control_input, dt):
        """Enhanced prediction step with adaptive process noise."""
        v, omega = control_input
        x, y, theta, x_dot, y_dot, theta_dot = self.state
        
        # Validate control inputs
        v = self.sensor_validator.validate_reading("velocity", v, (-5.0, 5.0))
        omega = self.sensor_validator.validate_reading("angular_velocity", omega, (-10.0, 10.0))
        
        # State transition matrix (constant velocity model)
        F = np.eye(6)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        
        # Control input matrix
        B = np.zeros((6, 2))
        B[3, 0] = math.cos(theta)
        B[4, 0] = math.sin(theta)
        B[5, 1] = 1.0
        
        # Predict state
        u = np.array([v, omega])
        self.state = F @ self.state + B @ u * dt
        
        # Normalize angle
        self.state[2] = (self.state[2] + np.pi) % (2 * np.pi) - np.pi
        
        # Adaptive process noise based on motion
        motion_factor = 1.0 + 0.5 * (abs(v) + abs(omega))
        Q = self.Q_base * motion_factor
        
        # Predict covariance
        self.P = F @ self.P @ F.T + Q
        
    def update_with_wheel_odometry(self, left_vel, right_vel, wheel_base, dt):
        """Update with wheel encoder measurements."""
        # Validate encoder readings
        left_vel = self.sensor_validator.validate_reading("left_encoder", left_vel, (-10.0, 10.0))
        right_vel = self.sensor_validator.validate_reading("right_encoder", right_vel, (-10.0, 10.0))
        
        # Calculate expected measurements from current state
        v_est = self.state[3] * math.cos(self.state[2]) + self.state[4] * math.sin(self.state[2])
        omega_est = self.state[5]
        
        expected_left = v_est - (omega_est * wheel_base) / 2
        expected_right = v_est + (omega_est * wheel_base) / 2
        
        # Measurement vector and expected measurement
        z = np.array([left_vel, right_vel])
        h = np.array([expected_left, expected_right])
        
        # Measurement Jacobian
        H = np.zeros((2, 6))
        cos_theta = math.cos(self.state[2])
        sin_theta = math.sin(self.state[2])
        
        H[0, 3] = cos_theta
        H[0, 4] = sin_theta
        H[0, 5] = -wheel_base / 2
        H[1, 3] = cos_theta
        H[1, 4] = sin_theta
        H[1, 5] = wheel_base / 2
        
        # Adaptive measurement noise based on encoder health
        R = self.R_base[:2, :2] / self.encoder_health
        
        # Innovation and update
        self._kalman_update(z, h, H, R)
        
    def update_with_imu(self, yaw_rate, dt):
        """Update with IMU yaw rate measurement."""
        yaw_rate = self.sensor_validator.validate_reading("imu_yaw_rate", yaw_rate, (-15.0, 15.0))
        
        # Measurement
        z = np.array([yaw_rate])
        h = np.array([self.state[5]])  # Expected yaw rate
        
        # Measurement Jacobian
        H = np.zeros((1, 6))
        H[0, 5] = 1.0
        
        # Adaptive measurement noise based on IMU health
        R = np.array([[self.R_base[2, 2] / self.imu_health]])
        
        # Innovation and update
        self._kalman_update(z, h, H, R)
        
    def _kalman_update(self, z, h, H, R):
        """Perform Kalman update step."""
        # Innovation
        y = z - h
        self.innovation_history.append(np.linalg.norm(y))
        
        # Innovation covariance
        S = H @ self.P @ H.T + R
        
        # Kalman gain
        try:
            K = self.P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return  # Skip update if matrix is singular
        
        # Update state and covariance
        self.state = self.state + K @ y
        self.P = (np.eye(len(self.state)) - K @ H) @ self.P
        
        # Normalize angle
        self.state[2] = (self.state[2] + np.pi) % (2 * np.pi) - np.pi
        
    def get_sensor_health(self):
        """Estimate sensor health based on innovation consistency."""
        if len(self.innovation_history) < 5:
            return self.imu_health, self.encoder_health
        
        # Calculate innovation statistics
        innovations = list(self.innovation_history)
        mean_innovation = np.mean(innovations)
        std_innovation = np.std(innovations) + 1e-6
        
        # Update health metrics (exponential moving average)
        innovation_factor = np.clip(1.0 / (1.0 + mean_innovation), 0.1, 1.0)
        self.imu_health = 0.9 * self.imu_health + 0.1 * innovation_factor
        self.encoder_health = 0.9 * self.encoder_health + 0.1 * innovation_factor
        
        return self.imu_health, self.encoder_health

class AdaptivePI:
    """Enhanced PI controller with adaptive gains and anti-windup."""
    def __init__(self, kp, ki, dt, sat, adapt_rate=0.1):
        self.kp_base, self.ki_base = kp, ki
        self.kp, self.ki = kp, ki
        self.dt, self.sat = dt, sat
        self.adapt_rate = adapt_rate
        self.int_err = 0.0
        self.last_u = 0.0
        self.error_history = deque(maxlen=10)
        
    def update(self, ref, meas, surface_condition=1.0):
        """Update with adaptive gains based on surface condition."""
        err = ref - meas
        self.error_history.append(abs(err))
        
        # Adapt gains based on error consistency and surface condition
        if len(self.error_history) >= 5:
            error_variability = np.std(list(self.error_history))
            consistency_factor = np.clip(1.0 / (1.0 + error_variability), 0.5, 1.5)
            
            # Adjust gains
            target_kp = self.kp_base * consistency_factor * surface_condition
            target_ki = self.ki_base * consistency_factor * surface_condition
            
            self.kp += self.adapt_rate * (target_kp - self.kp)
            self.ki += self.adapt_rate * (target_ki - self.ki)
        
        # PI calculation with enhanced anti-windup
        p = self.kp * err
        i = self.int_err + err * self.dt * self.ki
        u_unsat = p + i
        u = np.clip(u_unsat, -self.sat, self.sat)
        
        # Conditional integration with back-calculation anti-windup
        if abs(u_unsat) <= self.sat:
            self.int_err = i
        else:
            # Back-calculation anti-windup
            kb = 0.5  # Back-calculation gain
            self.int_err += kb * (u - u_unsat) * self.dt
        
        self.last_u = u
        return u
        
    def reset(self):
        self.int_err = 0.0
        self.last_u = 0.0
        self.kp, self.ki = self.kp_base, self.ki_base
        self.error_history.clear()

class WheelController:
    """Individual wheel controller with diagnostics."""
    def __init__(self, name, kp, ki, dt, sat):
        self.name = name
        self.controller = AdaptivePI(kp, ki, dt, sat)
        self.encoder_health = 1.0
        self.velocity_history = deque(maxlen=20)
        self.last_encoder_reading = None
        self.encoder_drift = 0.0
        
    def update(self, target_vel, actual_vel, surface_condition=1.0):
        """Update wheel control with health monitoring."""
        self.velocity_history.append(actual_vel)
        
        # Monitor encoder health
        if len(self.velocity_history) >= 10:
            vel_variance = np.var(list(self.velocity_history)[-10:])
            self.encoder_health = np.clip(1.0 / (1.0 + vel_variance * 10), 0.1, 1.0)
        
        # Apply control
        torque = self.controller.update(target_vel, actual_vel, surface_condition * self.encoder_health)
        return torque
        
    def get_diagnostics(self):
        """Get wheel diagnostics."""
        return {
            'health': self.encoder_health,
            'avg_velocity': np.mean(list(self.velocity_history)) if self.velocity_history else 0.0,
            'velocity_variance': np.var(list(self.velocity_history)) if len(self.velocity_history) > 1 else 0.0
        }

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
# Block 2: Enhanced Hardware Environment and Visualization
# ────────────────────────────────────────────────────────────────────

class EnhancedBalancingRobotEnv:
    """Enhanced environment with comprehensive sensor monitoring."""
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
        
        # Enhanced sensor monitoring
        self.sensor_validator = SensorValidator()
        self.imu_failure_count = 0
        self.encoder_failure_count = 0
        self.last_imu_reading = (0.0, 0.0, 0.0)
        self.last_encoder_readings = (0.0, 0.0)

    def calibrate(self):
        """Enhanced calibration with validation."""
        print("⚙️ Calibrating motors...")
        self.odrv.axis0.requested_state = AXIS_STATE_FULL_CALIBRATION_SEQUENCE
        self.odrv.axis1.requested_state = AXIS_STATE_FULL_CALIBRATION_SEQUENCE
        
        # Wait for calibration with progress monitoring
        print("Waiting for calibration completion...")
        time.sleep(15)
        
        # Validate calibration
        for i, ax in enumerate([self.odrv.axis0, self.odrv.axis1]):
            if ax.error != 0:
                print(f"🚨 WARNING: Axis {i} has error code: {ax.error}")
            if ax.motor.error != 0:
                print(f"🚨 WARNING: Axis {i} motor error: {ax.motor.error}")
            if ax.encoder.error != 0:
                print(f"🚨 WARNING: Axis {i} encoder error: {ax.encoder.error}")
        
        for ax in (self.odrv.axis0, self.odrv.axis1):
            ax.controller.config.control_mode = CONTROL_MODE_TORQUE_CONTROL
            ax.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
        time.sleep(0.5)
        
        if not (self.odrv.axis0.current_state == AXIS_STATE_CLOSED_LOOP_CONTROL and 
                self.odrv.axis1.current_state == AXIS_STATE_CLOSED_LOOP_CONTROL):
            raise ConnectionError("Motors did not enter closed-loop control.")
        print("✓ Enhanced calibration complete with validation")

    def get_enhanced_sensor_readings(self):
        """Get validated sensor readings with health monitoring."""
        try:
            # IMU readings with validation
            roll_rad, roll_vel_rad, yaw_rate_rad = self.imu.read_data()
            
            # Validate IMU readings
            roll_rad = self.sensor_validator.validate_reading("roll", roll_rad, (-np.pi/2, np.pi/2))
            roll_vel_rad = self.sensor_validator.validate_reading("roll_rate", roll_vel_rad, (-20.0, 20.0))
            yaw_rate_rad = self.sensor_validator.validate_reading("yaw_rate", yaw_rate_rad, (-15.0, 15.0))
            
            self.last_imu_reading = (roll_rad, roll_vel_rad, yaw_rate_rad)
            self.imu_failure_count = 0
            
        except Exception as e:
            self.imu_failure_count += 1
            print(f"🚨 IMU read error ({self.imu_failure_count}): {e}")
            roll_rad, roll_vel_rad, yaw_rate_rad = self.last_imu_reading
        
        try:
            # Encoder readings with validation
            left_vel_raw = -self.odrv.axis0.encoder.vel_estimate
            right_vel_raw = self.odrv.axis1.encoder.vel_estimate
            
            # Validate encoder readings
            left_vel = self.sensor_validator.validate_reading("left_wheel", left_vel_raw, (-15.0, 15.0))
            right_vel = self.sensor_validator.validate_reading("right_wheel", right_vel_raw, (-15.0, 15.0))
            
            self.last_encoder_readings = (left_vel, right_vel)
            self.encoder_failure_count = 0
            
        except Exception as e:
            self.encoder_failure_count += 1
            print(f"🚨 Encoder read error ({self.encoder_failure_count}): {e}")
            left_vel, right_vel = self.last_encoder_readings
        
        return (roll_rad, roll_vel_rad, yaw_rate_rad), (left_vel, right_vel)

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
            print(f"🚨 Torque application error: {e}")

    def get_sensor_health_status(self):
        """Get comprehensive sensor health status."""
        return {
            'imu_failures': self.imu_failure_count,
            'encoder_failures': self.encoder_failure_count,
            'imu_connected': self.imu_failure_count < 10,
            'encoders_connected': self.encoder_failure_count < 10
        }

    def stop_motors(self):
        print("Stopping motors...")
        for ax in (self.odrv.axis0, self.odrv.axis1):
            ax.requested_state = AXIS_STATE_IDLE
        time.sleep(0.2)

class EnhancedRobotDashboard:
    """Enhanced dashboard with sensor health and diagnostics."""
    def __init__(self):
        pygame.init()
        self.width, self.height = 1000, 800  # Wider for more info
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Enhanced Robot EKF Navigation Dashboard")
        self.WHITE, self.BLACK, self.BLUE, self.RED, self.GREEN, self.ORANGE, self.GRAY, self.PURPLE = (255, 255, 255), (0, 0, 0), (37, 99, 235), (220, 38, 38), (22, 163, 74), (249, 115, 22), (200, 200, 200), (128, 0, 128)
        self.YELLOW = (255, 255, 0)
        self.font_small = pygame.font.SysFont(None, 28)
        self.font_tiny = pygame.font.SysFont(None, 24)
        self.pixels_per_meter = 300
        self.origin_x, self.origin_y = 400, self.height // 2  # Shift left for info panel

    def world_to_screen(self, x_m, y_m):
        return self.origin_x + int(x_m * self.pixels_per_meter), self.origin_y - int(y_m * self.pixels_per_meter)

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT: return "QUIT"
            if event.type == pygame.KEYDOWN and event.key == pygame.K_q: return "RESET"
        return "RUNNING"

    def draw(self, data):
        self.screen.fill(self.WHITE)
        
        # Draw main visualization (left side)
        robot_pos_px = self.world_to_screen(data['x_m'], data['y_m'])
        target_pos_px = self.world_to_screen(data['target_x_m'], data['target_y_m'])
        
        # Grid
        for i in range(-5, 6):
            pygame.draw.line(self.screen, self.GRAY, self.world_to_screen(i*0.5, -5), self.world_to_screen(i*0.5, 5), 1)
            pygame.draw.line(self.screen, self.GRAY, self.world_to_screen(-5, i*0.5), self.world_to_screen(5, i*0.5), 1)
        
        # Rectangle boundary
        if 'rect_corners_m' in data:
            screen_corners = [self.world_to_screen(x, y) for x, y in data['rect_corners_m']]
            pygame.draw.lines(self.screen, self.BLUE, True, screen_corners, 2)
        
        # Target and robot
        pygame.draw.line(self.screen, self.BLACK, robot_pos_px, target_pos_px, 2)
        pygame.draw.circle(self.screen, self.GREEN, target_pos_px, 10)
        pygame.draw.circle(self.screen, self.GREEN, target_pos_px, int(data['reach_thresh_m'] * self.pixels_per_meter), 2)
        
        # Robot with state color
        robot_color = self.RED
        if data['state'] == "ROTATING": robot_color = self.PURPLE
        if data['state'] == "STABILIZING": robot_color = self.BLUE
        if data.get('truly_stable', False): robot_color = self.GREEN
        
        pygame.draw.circle(self.screen, robot_color, robot_pos_px, 15)
        
        # Robot heading
        theta = data['theta_rad']
        line_len = 25
        end_x = robot_pos_px[0] + line_len * math.cos(theta)
        end_y = robot_pos_px[1] - line_len * math.sin(theta)
        pygame.draw.line(self.screen, self.BLACK, robot_pos_px, (end_x, end_y), 4)
        
        # Enhanced information panel (right side)
        self._draw_info_panel(data)
        
        pygame.display.flip()

    def _draw_info_panel(self, data):
        """Draw comprehensive information panel."""
        panel_x = 500  # Right side of screen
        y_pos = 10
        
        def draw_text(text, color, font=self.font_small, y_offset=25):
            nonlocal y_pos
            self.screen.blit(font.render(text, True, color), (panel_x, y_pos))
            y_pos += y_offset
        
        def draw_health_bar(label, value, max_val=1.0):
            nonlocal y_pos
            bar_width = 150
            bar_height = 15
            fill_width = int((value / max_val) * bar_width)
            
            # Background
            pygame.draw.rect(self.screen, self.GRAY, (panel_x, y_pos, bar_width, bar_height))
            # Fill
            color = self.GREEN if value > 0.7 else (self.YELLOW if value > 0.3 else self.RED)
            pygame.draw.rect(self.screen, color, (panel_x, y_pos, fill_width, bar_height))
            # Border
            pygame.draw.rect(self.screen, self.BLACK, (panel_x, y_pos, bar_width, bar_height), 2)
            
            # Label
            self.screen.blit(self.font_tiny.render(f"{label}: {value:.2f}", True, self.BLACK), (panel_x + bar_width + 5, y_pos))
            y_pos += 25
        
        # State and basic info
        state_colors = {"ROTATING": self.PURPLE, "FORWARD": self.GREEN, "STABILIZING": self.BLUE}
        state_text = data['state']
        if data.get('truly_stable', False):
            state_text += " [STABLE✅]"
        
        draw_text(f"Mode: {state_text}", state_colors.get(data['state'], self.BLACK))
        draw_text("Press 'Q' to Reset", self.BLACK, self.font_tiny, 15)
        
        y_pos += 10
        
        # Position and navigation
        draw_text("NAVIGATION:", self.BLACK, self.font_small, 20)
        draw_text(f"Target: ({data['target_x_m']:.2f}, {data['target_y_m']:.2f}) m", self.GREEN, self.font_tiny)
        draw_text(f"Position: ({data['x_m']:.2f}, {data['y_m']:.2f}) m", self.BLACK, self.font_tiny)
        draw_text(f"Heading: {math.degrees(data['theta_rad']):.1f}°", self.BLACK, self.font_tiny)
        draw_text(f"Distance: {data['dist_to_target']:.3f} m", self.ORANGE, self.font_tiny)
        draw_text(f"Angle Error: {math.degrees(data.get('angle_error', 0)):.1f}°", self.PURPLE, self.font_tiny)
        
        y_pos += 10
        
        # Sensor health
        draw_text("SENSOR HEALTH:", self.BLACK, self.font_small, 20)
        if 'sensor_health' in data:
            health = data['sensor_health']
            draw_health_bar("IMU Health", health.get('imu_health', 1.0))
            draw_health_bar("Encoder Health", health.get('encoder_health', 1.0))
            
            # Connection status
            imu_status = "✓ Connected" if health.get('imu_connected', True) else "✗ Disconnected"
            enc_status = "✓ Connected" if health.get('encoders_connected', True) else "✗ Disconnected"
            draw_text(f"IMU: {imu_status}", self.GREEN if health.get('imu_connected', True) else self.RED, self.font_tiny)
            draw_text(f"Encoders: {enc_status}", self.GREEN if health.get('encoders_connected', True) else self.RED, self.font_tiny)
        
        y_pos += 10
        
        # Wheel diagnostics
        draw_text("WHEEL DIAGNOSTICS:", self.BLACK, self.font_small, 20)
        if 'wheel_diagnostics' in data:
            diag = data['wheel_diagnostics']
            for wheel in ['left', 'right']:
                if wheel in diag:
                    wheel_data = diag[wheel]
                    draw_text(f"{wheel.upper()} Wheel:", self.BLACK, self.font_tiny, 15)
                    draw_health_bar(f"  Health", wheel_data.get('health', 1.0))
                    draw_text(f"  Velocity: {wheel_data.get('avg_velocity', 0.0):.2f} m/s", self.BLACK, self.font_tiny, 15)
                    draw_text(f"  Variance: {wheel_data.get('velocity_variance', 0.0):.3f}", self.BLACK, self.font_tiny, 15)
        
        y_pos += 10
        
        # Control info
        draw_text("CONTROL:", self.BLACK, self.font_small, 20)
        if 'surface_condition' in data:
            draw_health_bar("Surface Quality", data['surface_condition'])
        if 'stability_time' in data and data['stability_time'] > 0:
            draw_text(f"Stable for: {data['stability_time']:.1f}s", self.GREEN, self.font_tiny)

    def close(self): pygame.quit()

# ────────────────────────────────────────────────────────────────────
# Block 3: Enhanced Main Execution with Adaptive Control
# ────────────────────────────────────────────────────────────────────

class SurfaceConditionEstimator:
    """Estimates surface condition based on wheel slip and IMU variance."""
    def __init__(self):
        self.wheel_slip_history = deque(maxlen=50)
        self.imu_variance_history = deque(maxlen=50)
        self.condition_estimate = 1.0  # 1.0 = perfect, 0.0 = very poor
        
    def update(self, left_vel, right_vel, target_left, target_right, imu_variance):
        """Update surface condition estimate."""
        # Calculate wheel slip
        left_slip = abs(left_vel - target_left) if abs(target_left) > 0.1 else 0.0
        right_slip = abs(right_vel - target_right) if abs(target_right) > 0.1 else 0.0
        avg_slip = (left_slip + right_slip) / 2.0
        
        self.wheel_slip_history.append(avg_slip)
        self.imu_variance_history.append(imu_variance)
        
        if len(self.wheel_slip_history) >= 10:
            # Surface quality based on slip consistency and IMU stability
            slip_factor = 1.0 / (1.0 + np.mean(list(self.wheel_slip_history)[-10:]) * 5.0)
            imu_factor = 1.0 / (1.0 + np.mean(list(self.imu_variance_history)[-10:]) * 10.0)
            
            # Weighted combination
            new_estimate = 0.7 * slip_factor + 0.3 * imu_factor
            
            # Smooth update
            self.condition_estimate = 0.95 * self.condition_estimate + 0.05 * new_estimate
        
        return np.clip(self.condition_estimate, 0.1, 1.0)

def reset_run_state(wheel_controllers, rect_length_m, visual_width_m):
    """Enhanced reset with wheel controller initialization."""
    print("\n🔄 Resetting run...")
    for controller in wheel_controllers.values():
        controller.controller.reset()
    
    L = rect_length_m
    W_visual = visual_width_m
    
    # Robot starts anywhere along the bottom edge
    initial_x = random.uniform(-W_visual / 2, W_visual / 2)
    initial_y = -L / 2
    initial_theta = math.pi / 2  # Facing up

    # Target placement with margin
    corner_margin = 0.15
    max_x = W_visual / 2
    max_y = L / 2

    target_x = random.uniform(-max_x + corner_margin, max_x - corner_margin)
    target_y = random.uniform(0, max_y - corner_margin)
    
    print(f"Enhanced Reset: Start at ({initial_x:.2f}, {initial_y:.2f}), Target at ({target_x:.2f}, {target_y:.2f})")
    
    # Enhanced EKF with 6-state model
    initial_state = [initial_x, initial_y, initial_theta, 0.0, 0.0, 0.0]  # pos + vel
    initial_covariance = np.diag([0.01, 0.01, 0.01, 0.1, 0.1, 0.1])
    process_noise = np.diag([0.001, 0.001, 0.001, 0.01, 0.01, 0.005])
    measurement_noise = np.diag([0.1, 0.1, 0.05])  # encoders, IMU
    
    ekf = EnhancedExtendedKalmanFilter(initial_state, initial_covariance, process_noise, measurement_noise)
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
    parser = argparse.ArgumentParser("Enhanced robot navigation with adaptive control.")
    parser.add_argument("--model_path", default="student_standalone.pth", help="Path to base balancing policy.")
    parser.add_argument("--device", default="auto", help="'cpu', 'cuda' or 'auto'")
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    env, dashboard = None, None
    try:
        # Enhanced Parameters
        RECTANGLE_LENGTH_M = 1.8
        WHEEL_BASE_M = 0.22
        VISUAL_WIDTH_MULTIPLIER = 6

        MAX_LINEAR_VELOCITY = 2.0
        MAX_ANGULAR_VELOCITY = 3.5

        # Adaptive control gains (base values)
        K_P_DISTANCE_BASE = 8.5
        K_P_ANGLE_BASE = 8.0
        K_D_ANGLE_BASE = 0.6

        TARGET_REACHED_THRESHOLD = 0.10  # Slightly tighter
        ANGLE_THRESHOLD_BASE = math.radians(5)  # Tighter angle tolerance
        ANGLE_THRESHOLD_NEAR = math.radians(8)
        ANGLE_DEADBAND = math.radians(1.0)
        HEADING_SETTLE_TIME = 0.15

        VEL_KP, VEL_KI = 2.5, 2.8

        # Enhanced stabilization parameters
        A_BRAKE = 1.2
        R_DONE = 0.06  # Tighter deadband
        KP_HOLD, KI_HOLD, KD_HOLD = 1.0, 0.2, 0.6  # Stronger control
        V_HOLD_MAX = 0.12
        V_EPS = 0.01  # Tighter velocity threshold

        LATCH_RADIUS = 0.16
        LATCH_HYST = 0.002
        KD_YAW_STOP = 2.5  # More aggressive yaw damping

        # Enhanced stability requirements
        STABLE_TIME_REQUIRED = 0.3
        STABLE_VEL_THRESH = 0.008
        STABLE_DIST_THRESH = 0.05

        # Slew limits
        SLEW_RATE_LIN = 3.0
        SLEW_RATE_ANG = 8.0

        # --- Enhanced Initialization ---
        dashboard = EnhancedRobotDashboard()
        env = EnhancedBalancingRobotEnv()
        base_policy = StudentStandalonePolicy(6, 2, env.max_total_torque).to(device)
        base_policy.load_state_dict(torch.load(args.model_path, map_location=device))
        base_policy.eval()
        print(f"✓ Loaded enhanced base policy from {args.model_path}")

        env.calibrate()
        input("Enhanced calibration done. Place robot, click Pygame window, and press <Enter> to start...")

        # Enhanced wheel controllers
        wheel_controllers = {
            'left': WheelController('left', VEL_KP, VEL_KI, env.control_dt, env.max_total_torque / 2),
            'right': WheelController('right', VEL_KP, VEL_KI, env.control_dt, env.max_total_torque / 2)
        }
        
        visual_width = WHEEL_BASE_M * VISUAL_WIDTH_MULTIPLIER
        rect_corners_m = [
            (-visual_width/2, -RECTANGLE_LENGTH_M/2), (visual_width/2, -RECTANGLE_LENGTH_M/2),
            (visual_width/2,  RECTANGLE_LENGTH_M/2), (-visual_width/2,  RECTANGLE_LENGTH_M/2)
        ]

        ekf, robot_state, TARGET_X_M, TARGET_Y_M = reset_run_state(wheel_controllers, RECTANGLE_LENGTH_M, visual_width)

        # Enhanced runtime state
        surface_estimator = SurfaceConditionEstimator()
        
        # Command memory for slew limiting
        lin_cmd_prev = 0.0
        ang_cmd_prev = 0.0

        # Enhanced goal-stop control
        pos_i = 0.0
        pos_i_max = 0.25

        # Enhanced stabilization logic
        goal_latched = False
        min_dist_seen = float('inf')
        
        # Enhanced stability monitoring
        stability_start_time = None
        is_truly_stable = False

        running = True
        print(f"🚀 Enhanced navigation running... Target: ({TARGET_X_M:.2f}, {TARGET_Y_M:.2f}). Press 'Q' to reset.")
        
        while running:
            loop_start_time = time.perf_counter()

            event_status = dashboard.handle_events()
            if event_status == "QUIT":
                running = False
                continue
            elif event_status == "RESET":
                ekf, robot_state, TARGET_X_M, TARGET_Y_M = reset_run_state(wheel_controllers, RECTANGLE_LENGTH_M, visual_width)
                surface_estimator = SurfaceConditionEstimator()
                lin_cmd_prev, ang_cmd_prev = 0.0, 0.0
                pos_i = 0.0
                goal_latched = False
                min_dist_seen = float('inf')
                stability_start_time = None
                is_truly_stable = False
                print(f"Enhanced reset completed.")
                continue

            # Enhanced sensor readings
            (roll_rad, roll_rate_rad, yaw_rate_rad), (actual_vel_left, actual_vel_right) = env.get_enhanced_sensor_readings()

            # Enhanced EKF updates
            ekf.predict([0.0, yaw_rate_rad], env.control_dt)  # Predict with IMU
            ekf.update_with_wheel_odometry(actual_vel_left, actual_vel_right, WHEEL_BASE_M, env.control_dt)
            ekf.update_with_imu(yaw_rate_rad, env.control_dt)

            # Get enhanced state estimate
            x_est, y_est, theta_est = ekf.state[0], ekf.state[1], ekf.state[2]
            x_dot_est, y_dot_est = ekf.state[3], ekf.state[4]
            v_est = math.hypot(x_dot_est, y_dot_est)

            # Navigation calculations
            dx, dy = (TARGET_X_M - x_est), (TARGET_Y_M - y_est)
            dist_to_target = math.hypot(dx, dy)
            angle_to_target = math.atan2(dy, dx)
            angle_error = wrap_pi(angle_to_target - theta_est)

            # Track closest approach
            if dist_to_target < min_dist_seen:
                min_dist_seen = dist_to_target

            # Surface condition estimation
            target_vel_L_est = 0.0  # Will be updated below
            target_vel_R_est = 0.0
            imu_variance = np.trace(ekf.P[2:3, 2:3])  # Orientation uncertainty
            surface_condition = surface_estimator.update(actual_vel_left, actual_vel_right, 
                                                        target_vel_L_est, target_vel_R_est, imu_variance)

            # Adaptive control gains based on surface condition
            K_P_DISTANCE = K_P_DISTANCE_BASE * surface_condition
            K_P_ANGLE = K_P_ANGLE_BASE * surface_condition
            K_D_ANGLE = K_D_ANGLE_BASE * math.sqrt(surface_condition)

            # Enhanced goal latching
            if not goal_latched:
                direct_reach = dist_to_target < TARGET_REACHED_THRESHOLD
                crossed = (min_dist_seen <= LATCH_RADIUS) and (dist_to_target > min_dist_seen + LATCH_HYST)
                
                if direct_reach or crossed:
                    goal_latched = True
                    robot_state = "STABILIZING"
                    for controller in wheel_controllers.values():
                        controller.controller.reset()
                    pos_i = 0.0
                    stability_start_time = None
                    is_truly_stable = False
                    print(f"\n🎯 ENHANCED GOAL LATCHED! Surface condition: {surface_condition:.2f}")

            if goal_latched:
                robot_state = "STABILIZING"

            # Enhanced stability monitoring
            if robot_state == "STABILIZING":
                currently_stable = (v_est < STABLE_VEL_THRESH and 
                                  dist_to_target < STABLE_DIST_THRESH)
                
                if currently_stable:
                    if stability_start_time is None:
                        stability_start_time = time.perf_counter()
                    elif (time.perf_counter() - stability_start_time) > STABLE_TIME_REQUIRED:
                        if not is_truly_stable:
                            print(f"\n✅ Robot is TRULY STABLE! Surface: {surface_condition:.2f}")
                            is_truly_stable = True
                else:
                    stability_start_time = None
                    is_truly_stable = False

            # Enhanced state machine with adaptive parameters
            target_linear_vel, target_angular_vel = 0.0, 0.0
            ANGLE_THRESHOLD = ANGLE_THRESHOLD_BASE if dist_to_target < 0.3 else ANGLE_THRESHOLD_NEAR

            if robot_state == "ROTATING" and not goal_latched:
                if abs(angle_error) < ANGLE_THRESHOLD:
                    robot_state = "FORWARD"

                err_for_ctrl = 0.0 if abs(angle_error) < ANGLE_DEADBAND else angle_error
                omega_cmd = K_P_ANGLE * err_for_ctrl - K_D_ANGLE * yaw_rate_rad
                target_angular_vel = np.clip(omega_cmd, -MAX_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY)
                target_linear_vel = 0.0

            elif robot_state == "FORWARD" and not goal_latched:
                if abs(angle_error) > ANGLE_THRESHOLD * 1.5:
                    robot_state = "ROTATING"
                    err_for_ctrl = 0.0 if abs(angle_error) < ANGLE_DEADBAND else angle_error
                    target_angular_vel = np.clip(K_P_ANGLE * err_for_ctrl - K_D_ANGLE * yaw_rate_rad,
                                                 -MAX_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY)
                    target_linear_vel = 0.0
                else:
                    # Enhanced forward control with surface adaptation
                    base_v = min(K_P_DISTANCE * dist_to_target, MAX_LINEAR_VELOCITY * surface_condition)
                    v_brake = math.sqrt(max(0.0, 2.0 * A_BRAKE * max(dist_to_target - R_DONE, 0.0)))
                    cos_gate = max(0.0, math.cos(angle_error)) ** 1.5

                    target_linear_vel = min(base_v, v_brake) * cos_gate

                    err_for_ctrl = 0.0 if abs(angle_error) < ANGLE_DEADBAND else angle_error
                    target_angular_vel = np.clip(K_P_ANGLE * err_for_ctrl - K_D_ANGLE * yaw_rate_rad,
                                                 -MAX_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY)

            elif robot_state == "STABILIZING":
                # Enhanced stabilization with surface adaptation
                pos_err_along_heading = dist_to_target * math.cos(angle_error)
                pos_err_eff = 0.0 if abs(pos_err_along_heading) <= R_DONE else pos_err_along_heading

                # Enhanced PI with surface-adaptive gains
                kp_adaptive = KP_HOLD * surface_condition
                ki_adaptive = KI_HOLD * surface_condition

                pos_i_term = pos_i + pos_err_eff * ki_adaptive * env.control_dt
                pos_i = np.clip(pos_i_term, -pos_i_max, pos_i_max)

                if abs(pos_i_term) <= pos_i_max:
                    pos_i = pos_i_term

                v_hold_raw = (kp_adaptive * pos_err_eff + 
                             pos_i - 
                             KD_HOLD * v_est)
                
                target_linear_vel = float(np.clip(v_hold_raw, -V_HOLD_MAX, V_HOLD_MAX))
                target_angular_vel = np.clip(-KD_YAW_STOP * yaw_rate_rad * surface_condition,
                                             -MAX_ANGULAR_VELOCITY, MAX_ANGULAR_VELOCITY)

                if dist_to_target < R_DONE and v_est < V_EPS:
                    pos_i = 0.0

                if is_truly_stable:
                    target_linear_vel *= 0.3
                    target_angular_vel *= 0.6

            # Enhanced slew limiting
            current_slew_lin = SLEW_RATE_LIN * surface_condition if robot_state != "STABILIZING" else SLEW_RATE_LIN * 0.3
            current_slew_ang = SLEW_RATE_ANG * surface_condition if robot_state != "STABILIZING" else SLEW_RATE_ANG * 0.2
            
            target_linear_vel  = slew_limit(lin_cmd_prev, target_linear_vel, current_slew_lin, env.control_dt)
            target_angular_vel = slew_limit(ang_cmd_prev, target_angular_vel, current_slew_ang, env.control_dt)
            lin_cmd_prev, ang_cmd_prev = target_linear_vel, target_angular_vel

            # Enhanced wheel velocity calculation
            target_vel_R = target_linear_vel + (target_angular_vel * WHEEL_BASE_M) / 2.0
            target_vel_L = target_linear_vel - (target_angular_vel * WHEEL_BASE_M) / 2.0
            
            # Update for surface condition estimation
            target_vel_L_est, target_vel_R_est = target_vel_L, target_vel_R

            # Enhanced wheel control with adaptation
            pi_torque_L = wheel_controllers['left'].update(target_vel_L, actual_vel_left, surface_condition)
            pi_torque_R = wheel_controllers['right'].update(target_vel_R, actual_vel_right, surface_condition)

            # Enhanced balancing control
            base_obs = env.get_balancing_observation(roll_rad, roll_rate_rad,
                                                     actual_vel_left, actual_vel_right,
                                                     target_vel_L, target_vel_R, device)
            with torch.no_grad():
                base_torques = base_policy(base_obs).squeeze(0).cpu().numpy()

            # Surface-adaptive torque mixing
            mix_factor = 0.5 * surface_condition
            torque_left  = base_torques[0] + pi_torque_L * mix_factor
            torque_right = base_torques[1] - pi_torque_R * mix_factor

            # Apply enhanced torques
            env.apply_torques([torque_left, torque_right])

            # Enhanced display data
            sensor_health = env.get_sensor_health_status()
            imu_health, encoder_health = ekf.get_sensor_health()
            sensor_health.update({'imu_health': imu_health, 'encoder_health': encoder_health})
            
            wheel_diagnostics = {
                'left': wheel_controllers['left'].get_diagnostics(),
                'right': wheel_controllers['right'].get_diagnostics()
            }
            
            stability_time = 0.0
            if stability_start_time is not None:
                stability_time = time.perf_counter() - stability_start_time

            display_data = {
                'x_m': x_est, 'y_m': y_est, 'theta_rad': theta_est, 'dist_to_target': dist_to_target,
                'target_x_m': TARGET_X_M, 'target_y_m': TARGET_Y_M, 'reach_thresh_m': TARGET_REACHED_THRESHOLD,
                'state': robot_state, 'angle_error': angle_error, 'rect_corners_m': rect_corners_m,
                'sensor_health': sensor_health, 'wheel_diagnostics': wheel_diagnostics,
                'surface_condition': surface_condition, 'truly_stable': is_truly_stable,
                'stability_time': stability_time
            }
            dashboard.draw(display_data)

            # Enhanced status display
            status_suffix = f" [Surf:{surface_condition:.2f}]"
            if robot_state == "STABILIZING":
                if is_truly_stable:
                    status_suffix += " [STABLE✅]"
                elif stability_start_time is not None:
                    status_suffix += f" [Stab:{stability_time:.1f}s]"

            print(f"\rState: {robot_state:11s}{status_suffix}|Pos:({x_est:5.2f},{y_est:5.2f})|Dist:{dist_to_target:4.3f}|AngleErr:{math.degrees(angle_error):5.1f}°|Vel:{v_est:4.2f}", end="")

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