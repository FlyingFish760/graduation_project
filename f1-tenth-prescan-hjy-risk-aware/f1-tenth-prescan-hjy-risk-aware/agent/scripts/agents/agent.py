# System Imports
from __future__ import print_function
import time

# External Imports
import numpy as np
import rospy

# Local Imports
from config.ros import DEBUG_FREQ, WARN_FREQ

class Agent(object):
    """
    The `Agent` class represents a base agent that provides core functionality and attributes 
    for different types of agents controlling the F1Tenth vehicle, allowing for inheritance and 
    specialization (e.g., Pure Pursuit, RL-based agents).

    Attributes:
        bridge (AgentBridge): The agent bridge for communicating with the ROS environment.
        max_speed (float): The maximum speed allowed for the agent.
        min_steering_angle (float): The minimum steering angle allowed for the agent.
        max_steering_angle (float): The maximum steering angle allowed for the agent.
        agent_update_period (float): The update frequency of the agent's actions based on maximum FPS.
        time_start (float): The timestamp when the agent starts its operation.
        time_end (float): The timestamp when the agent ends its operation.
        emergency_activations (int): The count of emergency activations triggered by the safety filter.

    Methods:
        execute_loop():
            Runs the main loop of the agent, managing decision-making and executing actions.
        decide(observation):
            Determines the action to take based on the observation. Clips values to stay within bounds.
        _decide(observation):
            Placeholder method for determining actions based on observations. To be implemented by subclasses.
        _clip(action):
            Ensures the action values remain within specified speed and steering limits.
        _step(action):
            Executes an action by sending it to the agent bridge.
    """

    def __init__(self, bridge):
        """
        Initializes the `Agent` with a specified agent bridge for ROS communication.

        Args:
            bridge (AgentBridge): The bridge responsible for handling ROS interactions.
        """
        # Parameters
        self.bridge = bridge
        self.max_speed = self.bridge.max_speed
        self.min_steering_angle = self.bridge.min_steering_angle
        self.max_steering_angle = self.bridge.max_steering_angle
        self.agent_update_period = 1.0 / (self.bridge.max_fps + 1e-10)  # Set agent refresh rate

        # Statistics
        self.time_start = time.time()
        self.time_end = time.time()
        self.emergency_activations = 0

        rospy.loginfo(self.__class__.__name__ + ' selected!')

    def execute_loop(self):
        """
        Runs the main control loop for the agent, managing the decision-making process and execution of actions.
        This loop only exits when the mission is complete or an error condition arises.
        """
        # Ensure starting conditions are met
        self._satisfy_starting_conditions()

        # Countdown before starting the main control loop
        for i in range(self.bridge.init_delay):
            rospy.loginfo("[%s] Experiment starting in %d seconds!" % (self.__class__.__name__, self.bridge.init_delay - i))
            rospy.sleep(1.0)

        # Main control loop
        while not rospy.is_shutdown():
            # Check if mission is complete
            if self._check_mission_complete():
                self._step([0., 0.])
                self._print_stats()
                return
            
            # Check if mission has failed
            if self._check_mission_failed():
                self._step([0., 0.])
                self._print_stats()
                return

            # Obtain action based on current observation
            action, info = self.decide(self.bridge.observation)

            # Broadcast additional information if needed
            if info is not None:
                self._broadcast(info)

            # Apply the calculated action
            self._step(action)

            # Sleep for the remaining loop time
            rospy.sleep(min(0.005, self.agent_update_period))

    # Private Methods

    def _satisfy_starting_conditions(self):
        """
        Waits until the initial system conditions are satisfied before starting the main loop.
        This includes setting up publishers and ensuring the PreScan simulation or F1Tenth system is ready.
        """
        self._setup_custom_publishers()

        # Wait for system readiness signal from ROS
        while not self.bridge.system_ready:
            rospy.sleep(0.1)
            rospy.logwarn_throttle(WARN_FREQ, '[%s]: Waiting for PreScan!', self.__class__.__name__)

    def _setup_custom_publishers(self):
        """
        Sets up any custom publishers required by the agent. To be overridden by subclasses for specialized behaviors.
        """
        pass

    def _check_mission_complete(self):
        """
        Checks if the mission has been successfully completed.
        This is a placeholder to be overridden by subclasses with custom completion criteria.

        Returns:
            bool: True if the mission is complete, otherwise False.
        """
        pass

    def _check_mission_failed(self):
        """
        Checks if the mission has encountered a failure condition.
        This is a placeholder to be overridden by subclasses with custom failure conditions.

        Returns:
            bool: True if the mission has failed, otherwise False.
        """
        pass

    def _is_emergency(self):
        """
        Checks if an emergency condition has been triggered, e.g., by the safety filter.

        Returns:
            bool: True if an emergency is active, otherwise False.
        """
        return self.bridge.emergency_flag

    def _broadcast(self, info):
        """
        Publishes information to relevant ROS topics, such as telemetry or debugging data.

        Args:
            info (dict): Data to broadcast, typically telemetry or debug-related.
        """
        self.bridge.broadcast(info)

    def _decide(self, observation):
        """
        Abstract method for decision-making, to be implemented by subclasses.
        Uses current observation to determine action in the form of [speed, steering_angle].

        Args:
            observation (any): The agent's current state or environment observation.

        Returns:
            list: Action as [speed, steering_angle].
        """
        pass

    def _clip(self, action):
        """
        Clips the action values to keep them within the allowable speed and steering range.

        Args:
            action (list): Action in the form [speed, steering_angle].

        Returns:
            list: Clipped action values.
        """
        return np.clip(action,
                       a_min=np.array([0., self.min_steering_angle]),
                       a_max=np.array([self.max_speed, self.max_steering_angle])
                      ).tolist()

    def _step(self, action):
        """
        Sends the provided action to the agent bridge, which then executes it in ROS.

        Args:
            action (list): Action in the form [speed, steering_angle].
        """
        self.bridge.step(action)

    def _print_stats(self):
        """
        Outputs statistics related to the agent's performance. This can be extended by subclasses.
        """
        pass

    def _save_stats(self):
        """
        Saves performance metrics for analysis. This can be extended by subclasses.
        """
        pass


    # Public Methods

    def decide(self, observation):
        """
        Determines the appropriate action based on the observation, ensuring it is within valid bounds.

        Args:
            observation (any): The agent's current observation.

        Returns:
            list: Action as [speed, steering_angle].
            dict: Additional information about the action, if any.
        """
        action, info = self._decide(observation)  # Call the overridden _decide method in child classes
        return self._clip(action), info  # Clip the action and return
