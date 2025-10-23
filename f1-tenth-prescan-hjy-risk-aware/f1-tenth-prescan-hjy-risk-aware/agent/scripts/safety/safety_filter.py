#!/usr/bin/env python3
from __future__ import print_function

# System Libraries
import os
import re
import sys; print(sys.version); sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# External Libraries
import numpy as np
import rospy
from geometry_msgs.msg import Twist, Point, Vector3, PoseStamped, TwistStamped
from std_msgs.msg import Bool, String
from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion

# Local Imports
from env.pedestrian import Pedestrian
from env.traffic_light import TrafficLight
from env.driver import Driver
from state_machine import MooreStateMachine

from utils.rostools import set_subscribers
from utils import tools as tls
from config.ros import VERBOSE_LEVEL

class SafetyFilter(object):
    """
    The `SafetyFilter` class manages safety conditions for the autonomous agent by monitoring traffic lights,
    pedestrians, and other drivers. It applies emergency rules and adjusts the agent's speed to prevent
    collisions or unsafe interactions.

    Attributes:
        env (str): The environment type as specified in the ROS parameter.
        car_id (str): The ID of the car controlled by this filter.
        position (Point): The current position of the agent.
        yaw (float): The current orientation of the agent in radians.
        entities (dict): Stores detected traffic lights, pedestrians, and drivers for monitoring.
        emergency_callbacks (list): List of emergency check functions for each entity type.
        emergency_state (np.ndarray): Array of booleans indicating the emergency state for each callback.
        nearest_dists (np.ndarray): Array of distances to the nearest entity of each type.
        nearest_objects (np.ndarray): Array of the nearest entity objects of each type.
        pub_flag (rospy.Publisher): Publisher for the emergency flag topic.
        pub_drive (rospy.Publisher): Publisher for the modified driving command.
    """
    
    def __init__(self):
        """
        Initializes the SafetyFilter, sets up publishers, subscribers, and emergency callbacks,
        and prepares vectorized data for efficient safety checks.
        """
                
        # initialize parameters
        self.env = rospy.get_param('env')
        self.car_id = str(rospy.get_param('car_id'))
        self.position = Point(0., 0., 0.)
        self.yaw = 0.0
        self.entities = {}

        # Create state machine for emergency response
        cur_dir = os.path.dirname(os.path.abspath(__file__))
        self.sm = MooreStateMachine(cur_dir + '/sm_tables.json')
        
        # Emergency check callbacks
        self.emergency_callbacks = [
            self._check_tl_emergency,
            self._check_pd_emergency,
            self._check_driver_emergency,
        ]

        # Vectorized data for emergency checks
        self.emergency_state = np.zeros(shape=(len(self.emergency_callbacks),), dtype=bool)
        self.nearest_dists = np.zeros(shape=(len(self.emergency_callbacks),), dtype=float)
        self.nearest_objects = np.zeros(shape=(len(self.emergency_callbacks),), dtype=object)

        # Setup publishers for emergency flag and driving commands
        self.pub_flag = rospy.Publisher(rospy.get_param("emergency_flag_topic"), Bool, queue_size=1, latch=True)
        self.pub_drive = rospy.Publisher(rospy.get_param("drive_final_topic"), Twist, queue_size=1, latch=True)

        # Setup subscribers for sensory data (position, drive commands, traffic lights, air sensors)
        set_subscribers([
            (rospy.get_param('odom_topic'), Odometry, self._odom_callback, True),
            (rospy.get_param('drive_raw_topic'), Twist, self._filter_callback, True),
            (rospy.get_param('traffic_lights_topic'), String, self._traffic_lights_callback, False),
            (rospy.get_param('air_sensor_topic'), String, self._pedestrians_callback, False)
        ], subscribe=True)

        # Discover other drivers using VICON topic pattern
        pattern = r"\/vrpn_client_node\/Car_(\d)_Tracking\/(\w+)"  # Regex pattern to match VICON topics related to cars

        # Retrieve a list of all published ROS topics
        topic_list = rospy.get_published_topics()
        driver_topics = {}  # Dictionary to store each driver's topics by car ID

        # Loop through each topic in the list of published topics
        for topic in topic_list:
            topic_name = topic[0]  # Extract the name of the topic (ignoring message type)
            
            try:
                # Try to match the topic name to the pattern for VICON car topics
                match = re.match(pattern, topic_name)
                
                # If a match is found and it's not for the current car
                if match and match.group(1) != self.car_id:
                    # Extract car ID from the first capturing group in the regex pattern
                    car_id = match.group(1)
                    
                    # Initialize a new dictionary entry for this car ID if it doesn't already exist
                    if car_id not in driver_topics:
                        driver_topics[car_id] = {}
                    
                    # Store the topic under the type ('pose' or 'twist') from the second capturing group
                    driver_topics[car_id][match.group(2)] = topic_name

            # Skip this topic if there's an issue with matching or accessing groups
            except:
                continue

        # For each car ID and its topics stored in driver_topics
        for id, topics in driver_topics.items():
            # Subscribe to the 'pose' topic for the driver, passing driver ID to the callback
            rospy.Subscriber(topics['pose'], PoseStamped, self._drivers_pose_callback, callback_args=id)
            
            # Subscribe to the 'twist' topic for the driver, also passing driver ID to the callback
            rospy.Subscriber(topics['twist'], TwistStamped, self._drivers_twist_callback, callback_args=id)

        # Initialize dictionaries to store the latest pose and twist messages for each car
        self.latest_pose = {}  # Stores latest PoseStamped message for each car
        self.latest_twist = {}  # Stores latest TwistStamped message for each car

        
        # Timer for periodic pedestrian timeout checks
        rospy.Timer(rospy.Duration(0.1), self._check_pedestrian_timeout)


    # Subscriber Callbacks
    def _odom_callback(self, msg):
        """
        Updates the position and yaw (orientation) of the agent based on odometry data.

        Args:
            msg (Odometry): The incoming odometry message.
        """

        self.position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation
        _, _, self.yaw = euler_from_quaternion([orientation.x, orientation.y, orientation.z, orientation.w])

    def _traffic_lights_callback(self, msg):
        """
        Updates traffic light status based on the received message. Creates or updates
        traffic light entities.

        Args:
            msg (String): Incoming message containing traffic light data.
        """

        # extract traffic light information (remove all \0 from ros message)
        tl_info = eval(msg.data.split('\0', 1)[0])
        tl_id = tl_info['id']
        tl_position = tl_info['position']
        tl_color = tl_info['status']

        # create/update traffic light information
        if tl_id in self.entities:
            self.entities[tl_id].update(color=tl_color)
        else:
            self.entities[tl_id] = TrafficLight(id=tl_id, 
                                                position=tl_position, 
                                                color=tl_color)

    def _pedestrians_callback(self, msg):
        """
        Updates pedestrian information based on the received message. Creates or updates
        pedestrian entities in `self.entities`.

        Args:
            msg (String): Incoming message containing pedestrian data.
        """

        # extract pedestrians information (remove all \0 from ros message)
        pd_info = eval(msg.data.split('\0', 1)[0])
        pd_id = pd_info['id']
        pd_distance = pd_info['range']
        pd_velocity = pd_info['vel']
        pd_heading = np.deg2rad(pd_info['theta'])
        pd_azimuth = np.deg2rad(pd_info['heading'])

        # if this message does not involve a pedestrian, ignore it
        if not pd_id.startswith('pd'):
            return

        # create/update pedestrian information
        if pd_id in self.entities:
            self.entities[pd_id].update(velocity=pd_velocity, 
                                        distance=pd_distance, 
                                        azimuth=pd_azimuth, 
                                        heading=pd_heading)
        else:
            self.entities[pd_id] = Pedestrian(id=pd_id, 
                                              velocity=pd_velocity, 
                                              distance=pd_distance, 
                                              azimuth=pd_azimuth,
                                              heading=pd_heading)

    def _drivers_pose_callback(self, msg, car_id):
        """
        Updates the latest position of another driver based on pose data and triggers a check
        if velocity data is also available.

        Args:
            msg (PoseStamped): Pose message for the driver.
            car_id (str): ID of the other driver.
        """
                
        # Store the latest pose message
        self.latest_pose[car_id] = msg

        # Update the entity if the latest twist message is available
        if car_id in self.latest_twist:
            self._drivers_callback(car_id)
        
    def _drivers_twist_callback(self, msg, car_id):
        """
        Updates the latest velocity of another driver based on twist data and triggers a check
        if position data is also available.

        Args:
            msg (TwistStamped): Twist message for the driver.
            car_id (str): ID of the other driver.
        """
        # Store the latest twist message
        self.latest_twist[car_id] = msg

        # Update the entity if the latest pose message is available
        if car_id in self.latest_pose:
            self._drivers_callback(car_id)

    def _drivers_callback(self, car_id):
        """
        Combines the latest position and velocity data of another driver, calculates
        the relative distance and azimuth, and updates or creates a Driver entity.

        Args:
            car_id (str): ID of the other driver.
        """
        # Extract information from the latest messages
        pose_msg = self.latest_pose[car_id]
        twist_msg = self.latest_twist[car_id]

        pos = [pose_msg.pose.position.x, pose_msg.pose.position.y]
        rot = pose_msg.pose.orientation
        _, _, heading = euler_from_quaternion([rot.x, rot.y, rot.z, rot.w])
        speed = twist_msg.twist.linear.x

        car_entity_id = 'car_' + car_id


        # calculate distance, azimuth from source position and heading
        distance = tls.dist(source_pos=[self.position.x, self.position.y],
                        target_pos=pos)
        azimuth = tls.azimuth(source_pos=[self.position.x, self.position.y],
                              target_pos=pos,
                              source_heading=self.yaw)

        # Create or update the driver entity
        if car_entity_id in self.entities:
            self.entities[car_entity_id].update(velocity=speed,
                                                distance=distance,
                                                azimuth=azimuth,
                                                heading=heading)
        else:
            self.entities[car_entity_id] = Driver(id=car_entity_id,
                                                  velocity=speed,
                                                  distance=distance,
                                                  azimuth=azimuth,
                                                  heading=heading)


    def _filter_callback(self, msg):
        """
        Receives the intended driving command from the agent and checks for any emergency
        conditions. Adjusts the command if necessary to avoid unsafe actions.

        Args:
            msg (Twist): Incoming driving command (speed and steering angle).
        """

        # Inspect normal action
        speed = msg.linear.x
        steering_angle = msg.angular.z
        deceleration = 0
        
        # Check for emergencies whenever you get a new action from agent
        for i in range(len(self.emergency_callbacks)):
            self.emergency_state[i], self.nearest_dists[i], self.nearest_objects[i] = self.emergency_callbacks[i]()

        # rospy.logdebug_throttle(1, 'Emergency States: %s, Nearest Distances: %s' % (self.emergency_state, self.nearest_dists))

        em_idx = np.where(self.emergency_state == True)[0]
        em_entities = self.nearest_dists[em_idx]
        em_objects = self.nearest_objects[em_idx]

        # if there are emergency entities, reduce speed
        if em_entities.size != 0:
            rospy.logwarn_throttle(0.2, 'Emergency detected!')
            current_min_idx = np.argmin(em_entities)
            current_min_dist = em_entities[current_min_idx]
            current_closest_obj = em_objects[current_min_idx]

            # rospy.logwarn_throttle(0.5, 'Current min dist: %.2f, Stop dist: %.2f' % (current_min_dist, current_closest_obj.stop_dist))

            # Check if within stopping range
            if current_min_dist < current_closest_obj.min_stop_dist:
                # Take emergency stop
                self.sm.reaction(False, True)
            elif current_min_dist < current_closest_obj.stop_dist:
                # Decelerate, no emergency stop
                self.sm.reaction(True, False)
                # self.sm.reaction(False, True)
            else:
                # No need to decelerate nor stop
                self.sm.reaction(False, False)

            sm_out = self.sm.get_output()
            if sm_out == 'STOP':
                speed = 0.0
            elif sm_out == 'DECEL':
                # Calculate deceleration needed based on distance to the nearest entity and stopping distance
                deceleration = (speed ** 2) / (2 * (current_min_dist - current_closest_obj.min_stop_dist))

                # rospy.logwarn_throttle(0.5, 'Speed: %.2f, Deceleration Rate:%.2f' % (speed, deceleration))

                # Apply the deceleration
                speed -= deceleration
                # Ensure speed does not go below zero
                speed = max(speed, 0)

        # Create message and publish action
        filtered_drive_msg = Twist(Vector3(speed, 0., 0.), Vector3(0., 0., steering_angle))
        flag_msg = Bool(np.any(self.emergency_state))
        self.pub_drive.publish(filtered_drive_msg)
        self.pub_flag.publish(flag_msg)

    # Helper functions
    def _check_tl_emergency(self):
        """
        Checks if any traffic lights present an emergency condition (e.g., red light when the agent is approaching).

        Returns:
            tuple: A tuple containing:
                - bool: True if there's an emergency caused by traffic lights, otherwise False.
                - float: Distance to the nearest traffic light in an emergency state.
                - TrafficLight or None: The nearest traffic light object in an emergency state.
        """

        # Step 1: Vectorized collection of traffic light states

        # This matrix is a boolean array, where True indicates the traffic light is showing an "emergency" color.
        tl_emergency_color_matrix = np.array([tl.is_emergency_color() for tl in self.entities.values() if isinstance(tl, TrafficLight)])
        
        # Distance array showing distances from the agent to each traffic light.
        tl_dist_matrix = np.array([tl.get_distance(source_pos=[self.position.x, self.position.y]) for tl in self.entities.values() if isinstance(tl, TrafficLight)])

        # Boolean array where True indicates that the traffic light is close enough to consider for emergency checks.
        tl_near_matrix = np.array([tl.is_near(source_pos=[self.position.x, self.position.y]) for tl in self.entities.values() if isinstance(tl, TrafficLight)])

        # Boolean array where True indicates that the traffic light is in front of the agent (important for response).
        tl_in_front_matrix = np.array([tl.is_in_front(source_pos=[self.position.x, self.position.y], source_heading=self.yaw) for tl in self.entities.values() if isinstance(tl, TrafficLight)])

        # Array containing the IDs of all traffic lights.
        tl_id_matrix = np.array([tl.id for tl in self.entities.values() if isinstance(tl, TrafficLight)])

        if tl_id_matrix.size == 0:
            return False, np.Inf, None

        # Step 2: Vectorized combination of conditions to identify emergencies
        # This boolean array represents a logical "AND" across conditions: 
        # - True where the traffic light is an emergency color, near the agent, and in front.
        tl_emergency_matrix = tl_emergency_color_matrix & tl_near_matrix & tl_in_front_matrix
        
        # Step 3: Find the nearest traffic light in an emergency state        
        nearest_obj= self.entities[tl_id_matrix[np.argmin(tl_near_matrix)]]
        return np.any(tl_emergency_matrix), tl_dist_matrix.min(), nearest_obj

    def _check_pd_emergency(self):
        """
        Checks if any pedestrians present an emergency condition (e.g., nearby pedestrians that could be in the path).
        Facing direction is ignored here, since the AIR sensor has a specific field of view in front of the vehicle.

        Returns:
            tuple: A tuple containing:
                - bool: True if there's an emergency caused by a pedestrian, otherwise False.
                - float: Distance to the nearest pedestrian in an emergency state.
                - Pedestrian or None: The nearest pedestrian object in an emergency state.
        """

        # Distance array from the agent to each pedestrian.
        pd_dist_matrix = np.array([pd.get_distance() for pd in self.entities.values() if isinstance(pd, Pedestrian)])

        # Boolean array where True indicates that a pedestrian is close enough to be considered an emergency.
        pd_near_matrix = np.array([pd.is_near() for pd in self.entities.values() if isinstance(pd, Pedestrian)])
        
        # Array containing the IDs of all pedestrians.
        pd_id_matrix = np.array([pd.id for pd in self.entities.values() if isinstance(pd, Pedestrian)])

        if pd_id_matrix.size == 0:
            return False, np.Inf, None
        
        # Find the nearest pedestrian meeting emergency conditions
        nearest_obj = self.entities[pd_id_matrix[np.argmin(pd_dist_matrix)]]
        return np.any(pd_near_matrix), pd_dist_matrix.min(), nearest_obj

    def _check_driver_emergency(self):
        """
        Checks if any other drivers present an emergency condition (e.g., another driver directly in front and too close).

        Returns:
            tuple: A tuple containing:
                - bool: True if there's an emergency caused by another driver, otherwise False.
                - float: Distance to the nearest driver in an emergency state.
                - Driver or None: The nearest driver object in an emergency state.
        """

        # Step 1: Vectorized collection of driver states

        # Boolean array where True indicates that the other driver is moving in the same direction as the agent.
        dr_same_dir_matrix = np.array([dr.is_same_direction(self.yaw) for dr in self.entities.values() if isinstance(dr, Driver)])

        # Distance array from the agent to each driver.
        dr_dist_matrix = np.array([dr.get_distance() for dr in self.entities.values() if isinstance(dr, Driver)])

        # Boolean array indicating whether each driver is close enough to be a potential hazard.
        dr_near_matrix = np.array([dr.is_near() for dr in self.entities.values() if isinstance(dr, Driver)])

        # Boolean array where True indicates that the other driver is in front of the agent.
        dr_in_front_matrix = np.array([dr.is_in_front() for dr in self.entities.values() if isinstance(dr, Driver)])

        # Array containing the IDs of all drivers.
        dr_id_matrix = np.array([dr.id for dr in self.entities.values() if isinstance(dr, Driver)])

        if dr_id_matrix.size == 0:
            return False, np.Inf, None
        
        # Step 2: Vectorized combination of conditions to identify driver emergencies
        # This boolean array represents an emergency state where the conditions are:
        # - The other driver is in front, in the same direction, and close.
        dr_emergency_matrix = dr_same_dir_matrix & dr_near_matrix & dr_in_front_matrix

        # Step 3: Identify the nearest driver causing an emergency
        nearest_obj = self.entities[dr_id_matrix[np.argmin(dr_dist_matrix)]]
        return np.any(dr_emergency_matrix), dr_dist_matrix.min(), nearest_obj
        

    def _check_pedestrian_timeout(self, event):
        """
        Periodically checks for outdated pedestrian data and removes entities that have not been updated within a timeout period.

        Args:
            event (rospy.TimerEvent): Timer event triggering the check.
        """
        to_delete = [pid for pid, pd in self.entities.items() if isinstance(pd, Pedestrian) and pd.is_obsolete()]
        for pid in to_delete:
            del self.entities[pid]


if __name__ == "__main__":

    # Initialize safety node and class
    rospy.init_node('safety_node', anonymous=True, log_level=VERBOSE_LEVEL)

    # initialize safety node object
    safety_node = SafetyFilter()

    # wait until other nodes terminate
    rospy.spin()
