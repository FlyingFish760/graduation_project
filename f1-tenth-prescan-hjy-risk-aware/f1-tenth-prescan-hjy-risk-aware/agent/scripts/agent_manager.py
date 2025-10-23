#!/usr/bin/env python3

"""
Agent Manager script for initializing and managing different agents in a ROS environment.

This script initializes the appropriate agent bridge and agent class based on ROS parameters,
and starts the agent's execution loop.

Classes:
    AgentManager: Manages the initialization of the agent bridge and the execution of different agents.

Main Functionality:
    Initializes the ROS node, creates an instance of the AgentManager, and starts the agent execution loop.

Agents Supported:
    - StraightAgent
    - PurePursuitAgent
    - PurePursuitACCAgent
    - IdleAgent
    - RandomAgent

Bridges Supported:
    - AgentBridgeSim: Used for simulation environments.
    - AgentBridgeReal: Used for real vehicle environments.
"""

# System Imports
from __future__ import print_function
import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# External Imports
import rospy

# Local Imports
from agent_bridge.real_agent_bridge import AgentBridgeReal
from agent_bridge.sim_agent_bridge import AgentBridgeSim
from agents.idle_agent.idle_agent import IdleAgent
from agents.random_agent.random_agent import RandomAgent
from agents.straight_agent.straight_agent import StraightAgent
from agents.pure_pursuit_agent.pure_pursuit_agent import PurePursuitAgent
from agents.pure_pursuit_agent.pure_pursuit_acc_agent import PurePursuitACCAgent
from agents.risk_aware_agent.risk_aware_agent import RiskAwareAgent
from config.ros import VERBOSE_LEVEL

class AgentManager():
    """
    Manages the initialization of the agent bridge and different types of agents.

    Depending on the environment (simulation or real car), it initializes the
    corresponding agent bridge. It also supports initializing different agents
    based on the parameters set in the ROS environment.

    Attributes:
        bridge (AgentBridgeSim | AgentBridgeReal): The bridge used for communication between
            ROS and the agent.
        agent (object): The instantiated agent object that handles the vehicle's behavior.
    """

    def __init__(self):
        """
        Initializes the AgentManager by setting up the environment and agent.

        Raises:
            ValueError: If the specified environment or agent type is not recognized.
        """
        # Initialize bridge environment
        env = rospy.get_param('env')
        if env == 'sim':
            self.bridge = AgentBridgeSim()
        elif env == 'real_car':
            self.bridge = AgentBridgeReal()
        else:
            raise ValueError('Unknown environment')

        # Initialize agent
        agent = rospy.get_param('agent')
        if agent == "straight":
            self.agent = StraightAgent(self.bridge)
        elif agent == "pure_pursuit":
            self.agent = PurePursuitAgent(
                self.bridge,
                min_lookahead_distance=rospy.get_param("min_lookahead_distance"),
                max_lookahead_distance=rospy.get_param("max_lookahead_distance"),
                wheelbase=1.0,
                max_reacquire=rospy.get_param("max_reacquire"),
                waypoint_complete_dist=rospy.get_param("waypoint_complete_dist")
            )
        elif agent == "pure_pursuit_acc":
            self.agent = PurePursuitACCAgent(
                self.bridge,
                min_lookahead_distance=rospy.get_param("min_lookahead_distance"),
                max_lookahead_distance=rospy.get_param("max_lookahead_distance"),
                wheelbase=1.0,
                max_reacquire=rospy.get_param("max_reacquire"),
                waypoint_complete_dist=rospy.get_param("waypoint_complete_dist"),
                min_headway_break=rospy.get_param("acc_min_dist"),
                min_headway_t=rospy.get_param("acc_min_headway_time"),
                max_angle=rospy.get_param("acc_max_angle"),
                acc_kp=rospy.get_param("acc_kp"),
                acc_ki=rospy.get_param("acc_ki"),
                acc_kd=rospy.get_param("acc_kd"),
                acc_ilimit=rospy.get_param("acc_ilimit"),
                dt=1./rospy.get_param("max_fps")
            )
        elif agent == "idle":
            self.agent = IdleAgent(self.bridge)
        elif agent == "random":
            self.agent = RandomAgent(self.bridge)
        elif agent == "risk_aware":
            self.agent = RiskAwareAgent(self.bridge)
        else:
            raise ValueError("Agent not valid")

    def initiate_loop(self):
        """
        Starts the execution loop of the initialized agent.
        """
        self.agent.execute_loop()

if __name__ == "__main__":
    # Initialize ROS node
    rospy.init_node('agent_manager', anonymous=True, log_level=VERBOSE_LEVEL)

    # Create an instance of AgentManager and start the agent's execution loop
    am = AgentManager()

    try:
        am.initiate_loop()
    except rospy.ROSInterruptException:  # Handle ROS shutdown
        rospy.logwarn('[%s] : Initiating shutdown sequence!', __file__)
        rospy.signal_shutdown('Shutting down')
