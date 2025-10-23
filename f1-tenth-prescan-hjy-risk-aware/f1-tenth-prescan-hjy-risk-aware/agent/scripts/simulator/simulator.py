#!/usr/bin/env python3

# System Imports
from __future__ import print_function
import os
import math
import sys; print(sys.version); sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# External Libraries
import rospy
import numpy as np
import cv2

from std_msgs.msg import Bool
from geometry_msgs.msg import PoseStamped, TwistStamped, Twist
from nav_msgs.msg import Odometry
from tf.transformations import quaternion_from_euler, euler_from_quaternion

# Local Imports
from config.ros import VERBOSE_LEVEL, WARN_FREQ, DEBUG_FREQ
from utils.rostools import set_subscribers

# conditional imports
sim_mode = rospy.get_param("sim_mode")
if sim_mode == 'RNN':
    import torch
    from rnn_net import PredictionNet

class Simulator():
    """
    The `Simulator` class simulates the kinematic behavior of a vehicle using either a PID-based kinematic model
    or a trained RNN model for velocity prediction.

    Class Attributes (loaded from ROS parameters):
        sim_mode (str): Simulation mode, either 'RNN' or 'PID' for velocity control.
        Kp (float): Proportional gain for the PID controller.
        Kd (float): Derivative gain for the PID controller.
        dt (float): Timestep interval for the simulator.
        wheel_base (float): The distance between the front and rear axles, affecting turning.
        max_speed (float): Maximum allowable speed for the simulated vehicle.
    
    Nested State Class:
        The `State` class represents the vehicle's state, including position, orientation, and velocity.
        It includes methods to update the vehicle state based on control inputs and calculate distance to points.

    Main Methods:
        _command_callback(msg): Callback to update desired speed and steering angle.
        _prescan_status_callback(msg): Callback to update system readiness from PreScan.
        _update_callback(event): Periodic callback to update and publish vehicle state.
        pd_control(measured, desired, dt): Proportional-Derivative control for velocity adjustment.
    """

    # Class-level parameters (loaded once for the simulator instance)
    sim_mode = rospy.get_param("sim_mode")

    Kp = rospy.get_param("Kp")
    Kd = rospy.get_param("Kd")
    dt = 1.0/rospy.get_param('max_fps')
    wheel_base = rospy.get_param("wheel_base")

    max_speed = rospy.get_param('sim_agent_speed')

    class State:
        """
        Represents the current state of the vehicle, including position, yaw (orientation), and velocity.
        This class also supports both PID and RNN-based velocity updates.
        
        Attributes:
            x (float): Current x-coordinate of the vehicle.
            y (float): Current y-coordinate of the vehicle.
            yaw (float): Current yaw orientation of the vehicle.
            v (float): Current velocity of the vehicle.
            rear_x (float): X-coordinate of the rear axle, used in kinematic calculations.
            rear_y (float): Y-coordinate of the rear axle, used in kinematic calculations.
        """
        def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0):
            self.x = x
            self.y = y
            self.yaw = yaw
            self.v = v
            self.rear_x = self.x - ((Simulator.wheel_base / 2) * math.cos(self.yaw))
            self.rear_y = self.y - ((Simulator.wheel_base / 2) * math.sin(self.yaw))
            # print('Vehicle state initialized at Initial Position: %f, %f, %f' %(self.x, self.y, self.yaw))

            # Load trained RNN model
            self.hist = np.zeros((1, 1, 50))
            
            if Simulator.sim_mode == 'RNN':
                self.net = PredictionNet(out_len=1, batch_size=30)
                cur_dir = os.path.dirname(os.path.abspath(__file__))
                net_state_dict = torch.load(cur_dir + "/net_state_dict.pth")
                self.net.load_state_dict(net_state_dict)

        def update(self, desired_steering_angle, speed_step, desired_vel):
            """
            Updates the vehicle's state based on a desired steering angle and velocity step. Uses a kinematic model
            for position updates and either PID or RNN-based velocity updates based on the simulation mode.

            Args:
                desired_steering_angle (float): Desired steering angle for the vehicle.
                speed_step (float): Speed adjustment step determined by the PD controller.
                desired_vel (float): Target velocity for the vehicle.
            """
            # Convention for the following equations:
            # Steering angle is increasing in the CW (in contrast to real VESC increasing IN CCW)
            desired_steering_angle = -desired_steering_angle

            # Velocity Update (RNN mode uses the trained network to estimate velocity)
            if Simulator.sim_mode == 'RNN':
                # Update the input history for the RNN and predict velocity
                self.hist[:, :, :-1] = self.hist[:, :, 1:]
                self.hist[:, :, -1] = desired_vel

                v_temp = self.net(torch.tensor(self.hist).float())[0, 0, 0].detach().numpy()
                if v_temp > 0.15:
                    self.v = v_temp
                else: 
                    self.v = 0
            elif Simulator.sim_mode == 'PID':
                # PID mode: Use the speed step determined by the PD controller
                self.v += speed_step * Simulator.dt
            elif Simulator.sim_mode == 'frenet':
                self.v = desired_vel
            self.v = min(Simulator.max_speed, max(self.v, 0))

            # update positional data with kinematic model
            if Simulator.sim_mode != 'frenet':
                self.x += self.v * math.cos(self.yaw) * Simulator.dt
                self.y += self.v * math.sin(self.yaw) * Simulator.dt
                self.yaw += (1 / Simulator.wheel_base) * self.v * math.tan(desired_steering_angle) * Simulator.dt
            else:
                # Update state using a kinematic bicycle model in Frenet frame
                kappa = 0
                x_dot = self.v * np.cos(self.yaw) / (1 - self.y * kappa)
                y_dot = self.v * np.sin(self.yaw)
                yaw_dot = self.v * (np.tan(desired_steering_angle) / Simulator.wheel_base - kappa * np.cos(self.yaw) / (1 - kappa * self.y))
                
                self.x += x_dot * Simulator.dt
                self.y += y_dot * Simulator.dt
                self.yaw += yaw_dot * Simulator.dt

            # Update rear axle position for accurate distance calculations
            self.rear_x = self.x - ((Simulator.wheel_base / 2) * math.cos(self.yaw))
            self.rear_y = self.y - ((Simulator.wheel_base / 2) * math.sin(self.yaw)) 

        def calc_distance(self, point_x, point_y):
            """ 
            Calculates the Euclidean distance from the rear axle of the vehicle to a given point.

            Args:
                point_x (float): X-coordinate of the target point.
                point_y (float): Y-coordinate of the target point.

            Returns:
                float: Distance from the rear axle to the target point.
            """
            dx = self.rear_x - point_x
            dy = self.rear_y - point_y
            return math.hypot(dx, dy)
        
    def __init__(self):
        """
        Initializes the Simulator instance, sets up ROS publishers/subscribers, initializes the vehicle state,
        and starts a timer for periodic updates.
        """
        # setup publishers
        car_id = str(rospy.get_param('car_id'))
        offline = rospy.get_param("offline")
        self.seq = 0

        # Publishers for pose and twist (velocity and orientation) updates
        pose_topic = rospy.get_param("vicon_car_" + car_id + "_pose_topic")
        twist_topic = rospy.get_param("vicon_car_" + car_id + "_twist_topic")
        self.pub_vicon_pose = rospy.Publisher(pose_topic, PoseStamped, queue_size=1000, latch=True, tcp_nodelay=True)
        self.pub_vicon_twist = rospy.Publisher(twist_topic, TwistStamped, queue_size=1000, latch=True, tcp_nodelay=True)

        init_odom = rospy.wait_for_message(rospy.get_param("odom_topic"), Odometry)
        init_pose = init_odom.pose

        self.prev_time = rospy.get_time()
        self.prev_error = 0
        self.prev_measured = 0

        # setup subscribers
        if offline:
            self.system_ready = True
        else:
            set_subscribers([
                        (rospy.get_param('prescan_status_topic'),   Bool,       self._prescan_status_callback,      True)
                    ], subscribe=True)
        self.system_ready = True
            
        set_subscribers([
            (rospy.get_param('drive_final_topic'), Twist, self._command_callback, False)
        ], subscribe=True)

        # extract initial position
        x0 = init_pose.pose.position.x
        y0 = init_pose.pose.position.y
        [_, _, yaw] = euler_from_quaternion([init_pose.pose.orientation.x, init_pose.pose.orientation.y, init_pose.pose.orientation.z, init_pose.pose.orientation.w])

        # initialize state
        self.current_state = Simulator.State(x=x0, y=y0, yaw=yaw)
        self.desired_velocity = 0.0
        self.desired_steering_angle = 0.0       

        # setup timer callback
        rospy.Timer(rospy.Duration(Simulator.dt), self._update_callback)

        rospy.loginfo("[%s]: Initialization complete!" % (self.__class__.__name__))

    def _command_callback(self, msg):
        """
        Callback for receiving drive commands from the agent, which sets the desired velocity and steering angle.

        Args:
            msg (Twist): Message containing the target linear velocity and angular steering angle.
        """
        self.desired_velocity = msg.linear.x
        self.desired_steering_angle = msg.angular.z

    def _prescan_status_callback(self, msg):
        """
        Callback to check if PreScan has indicated that the system is ready.

        Args:
            msg (Bool): Status message from PreScan.
        """
        self.system_ready = msg.data

    def _update_callback(self, event):
        """
        Periodic callback to update the vehicle's position, orientation, and publish updated pose and twist messages.

        Args:
            event (rospy.TimerEvent): Timer event triggering this update.
        """
        self.curr_time = rospy.get_time()

        # Speed control: Update speed based on PD control or RNN model output
        speed_step = 0
        if Simulator.sim_mode == 'PID':
            speed_step = self.pd_control(measured=self.current_state.v, 
                                          desired=self.desired_velocity,
                                          dt=Simulator.dt)
            
        self.prev_time = self.curr_time
        
        # Update vehicle state with the desired speed and steering angle
        self.current_state.update(self.desired_steering_angle, speed_step, self.desired_velocity)

        # create pose message
        pose_msg = PoseStamped()
        pose_msg.header.seq = self.seq
        pose_msg.header.stamp = rospy.Time.now()
        pose_msg.header.frame_id = "world"
        
        # broadcast pose transforms
        pose_msg.pose.position.x = self.current_state.x
        pose_msg.pose.position.y = self.current_state.y
        pose_msg.pose.position.z = 0.13  

        q = quaternion_from_euler(0, 0, self.current_state.yaw)
        pose_msg.pose.orientation.x = q[0]
        pose_msg.pose.orientation.y = q[1]
        pose_msg.pose.orientation.z = q[2]
        pose_msg.pose.orientation.w = q[3]

        # create twist message
        twist_msg = TwistStamped()
        twist_msg.header.seq = self.seq
        twist_msg.header.stamp = rospy.Time.now()
        twist_msg.header.frame_id = "world"
        twist_msg.twist = Twist()
        twist_msg.twist.linear.x = np.cos(self.current_state.yaw)*self.current_state.v
        twist_msg.twist.linear.y = np.sin(self.current_state.yaw)*self.current_state.v

        # publish messages
        self.pub_vicon_pose.publish(pose_msg)
        self.pub_vicon_twist.publish(twist_msg)

        self.seq += 1

    def pd_control(self, measured, desired, dt):
        """
        PD controller to adjust the vehicle's velocity toward the desired speed.

        Args:
            measured (float): The current velocity of the vehicle.
            desired (float): The target velocity for the vehicle.
            dt (float): The time delta for control.

        Returns:
            float: The adjustment step for velocity to achieve the desired speed.
        """
        error = desired - measured
        error_dot = -(measured - self.prev_measured)/dt       # avoid derivative kick: deriv on error = - deriv on measur (if desired = constant = 0)
        out = Simulator.Kp*error + Simulator.Kd*error_dot

        self.prev_error = error
        self.prev_measured = measured
        
        return out


if __name__ == "__main__":
    rospy.init_node('simulator', anonymous=True, log_level=VERBOSE_LEVEL)
    sim_bridge = Simulator()
    rospy.spin()
