# F1TENTH Agent

Welcome to the agent submodule of the PreScan F1Tenth project, which enables simulation and real-time operation of autonomous agents on F1TENTH-scale vehicles within a ROS environment. This module integrates core agent logic, ROS communication interfaces, and safety mechanisms to ensure modularity, flexibility, and enhanced safety during operation.

## Project Structure


The agent part of this project is organized into three main Python submodules: **agent**, **bridge**, and **safety**. This structure effectively separates core functions, allowing each module to manage specific tasks. 

- **Agent**: Contains pure agent logic, implementing vehicle control methods like Pure Pursuit. Each agent class can be swapped out, allowing flexibility in control strategy.
- **Bridge**: Manages communication between the agent and ROS, decoupling the agent’s core logic from ROS interfaces for improved efficiency and reusability.
- **Safety**: Implements safety protocols to override agent commands in emergency scenarios, such as obstacles and traffic control signals.

Each module follows an object-oriented design with a base abstract class and specific implementations, supporting modularity and extensibility.

### Information Pipeline

Below is a detailed visual of the system architecture showing how different modules interact:


![Information pipeline of this project](/docs/images/system-components-real-detailed.png)

During runtime, the following main nodes operate to manage agent execution, ensure safety, and process environmental data:

- **`agent_manager`**: The main node responsible for running agent logic within the ROS environment. It initializes both the agent and bridge interfaces to control the vehicle.
- **`safety_filter`**: A critical node that monitors the environment for emergency conditions (e.g., pedestrians, traffic lights) and overrides the agent’s normal control commands to apply emergency actions, such as speed reduction.
- **`vrpn_client_node`**: Captures ROS messages streamed from VICON tracking software, providing accurate position data for real-world localization.
- **`vicon_to_odom`**: Converts VICON tracking data into odometry messages required by the agent for path planning and navigation.
- **`cmd_vel_to_vesc`**: Translates velocity and steering commands into compatible inputs for the Vedder’s Electronic Speed Controller (VESC), which controls the F1TENTH vehicle’s motor.
- **`visualizer`**: A visualization node that renders positional data, environmental states (e.g., traffic lights, pedestrians), and path information in the ROS environment. This data is streamed as ROS Marker messages for easy debugging and monitoring.

## Key Features

- **Modular Design**: Agents can be interchanged easily without significant code modifications, simply by specifying a different agent name during launch.
- **Safety Protocols**: The safety filter overrides normal actions to reduce the risk of collisions, adjusting speed or applying emergency stops based on proximity to pedestrians or traffic lights.
- **Simulation Modes**: The agent can operate in different simulation modes, including PID-based kinematic control or RNN-based velocity prediction, for testing different control strategies.
- **Real and Simulated Operation**: The system seamlessly integrates with both real-world data (via VICON tracking) and simulated environments (via PreScan), allowing for versatile testing and deployment.

---
