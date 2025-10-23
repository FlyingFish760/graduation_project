# System Imports
import rospy

# Local Imports
from .agent_bridge import AgentBridge

class AgentBridgeSim(AgentBridge):
    """
    Represents the agent bridge for the simulation environment. Inherits from AgentBridge 
    and adds specific functionality for controlling the simulated F1Tenth car.

    Attributes:
        max_speed (float): Maximum speed for the simulated car, retrieved from ROS parameters.
    """

    def __init__(self):
        """
        Initializes the AgentBridgeSim class by setting up simulation-specific parameters.
        """
        super(AgentBridgeSim, self).__init__()

        # Set the maximum speed based on the 'sim_agent_speed' parameter
        self.max_speed = rospy.get_param('sim_agent_speed')
            
    def step(self, action):
        """
        Executes a control step for the simulated vehicle by calling the step method from the base class.

        Args:
            action (tuple): A tuple containing the linear and angular velocity commands.
        """
        super(AgentBridgeSim, self).step(action)

    def reset(self):
        """
        Resets the state of the agent. Currently calls the reset method from the base class.
        """
        super(AgentBridgeSim, self).reset()
