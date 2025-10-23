# Risk-aware autonomous driving with percepetion

[Experiment demo](./experiment_result_offline.mp4)

**Autor: Jingyuan Han (j.han@student.tue.nl)**

This branch contains the code of the paper "Linear Temporal Logic-based risk-aware autonomous driving with perception in Prescan framework". A speed limit sign experiment built on Prescan is included in this branch.

This branch is an extension to the f1tenth-prescan project, which can be refered to the "main" branch. 

## Paper
The paper can be found in the "paper" folder.

Abstract: Temporal logic (TL) is a formal language for specify-
ing high-level robotic behaviors and is adopted in several studies
as a decision-making framework for autonomous driving. In [13],
a risk-aware motion planning method is proposed, which adopts
Markov Decision Process to express uncertainty in the decision-
making of autonomous driving, while specifying traffic rules as
Linear Temporal Logic specifications. However, the uniform state
transition time assumed in the method makes it impractical
when dealing with velocity-related rules. This thesis addresses
this limitation by introducing a timed MDP and formulating
transition-dependent time discounting in the method. The refined
risk-aware method is integrated into an autonomous driving
system built on Simcenter Prescan and the Robot Operating
System (ROS) for validation. In addition, a traffic sign detection
dataset is collected on the Simcenter Prescan platform and used
to train a YOLO-based traffic sign detection model, which is also
integrated into the system. The experimental results show that
the refined method achieves a balance of efficiency and safety by
guiding the car to follow the fastest state transition path while
maintaining compliance with traffic rules.

## Specific ROS nodes
This branch added the following specific ROS nodes based on the main branch:
- **risk_aware_agent**: the path is: `f1-tenth-prescan-hjy/agent/scripts/agents/risk_aware_agent`, which is a agent node based on the paper.
- **perception**: the path is: `f1-tenth-prescan-hjy/agent/scripts/perception`, which contains the tranffic sign detector code.

## Setup

Please follow the "main" branch for a basic setup. Specific requirements of this branch are listed below.
### Prerequisites
On the Linux Computer, make sure you have the following packages installed:
- Gurobi, networkx, scipy, cv_bridge, cv2, ultralytics, ros_numpy

### Speed limit sign experiment
The speed limit sign experiment is in the directory: `f1-tenth-prescan-hjy/prescan/examples/risk_aware_2`. Please move this experiment to your Prescan experiments folder on the Windows side.

## Usage

First please make sure checking out to this branch:
`git checkout -b risk-aware`

### On linux side
**Offline/ Online running**

For the speed limit sign experiment, a pre-computed control policy is used for faster running. Since computing a control policy consumes long time, in this project, you can choose to run the experiment offline (use the pre-computed control ploicy instead of computing one using traffic sign detection in real-time). In this mode, the experiment can start in a short time. You can also choose to run online (compute a control policy using traffic sign detection), however, the experiment will take a long time to start (around 3-4 minutes). The path of the control policy is `f1-tenth-prescan-hjy/agent/scripts/agents/risk_aware_agent/optimal_policy_risk_aware2.npy`. 

To run offline: please fill the control policy path in the file `f1-tenth-prescan-hjy/agent/scripts/agents/risk_aware_agent/risk_aware_agent.py`. 

To run online: please comment out the lines of using a pre-computed control policy in the file `f1-tenth-prescan-hjy/agent/scripts/agents/risk_aware_agent/risk_aware_agent.py`. And uncomment the lines of the setting up subscribers and publishes.

**Source the setup script**:

`source catkin_ws/devel/setup.bash`

**Launch a agent:**

`roslaunch agent agent.launch env:=sim safety:=false agent:=risk_aware sim_agent_speed:=8 sim_mode:=frenet`

Some arguments are:
- `agent`:  the selected agent to launch (idle, straight, random, pure_pursuit, risk-aware). To run this branch, please select risk_aware.
- `sim_agent_speed`: maximum velocity of the car.
- `sim_mode`: the selected kinematic model of the car (PID, RNN, frenet). To run this branch, please select frenet.

### On Windows (Prescan) side
In the "runExperiment.m" script:

- Run the first section "Add required scripts to the path".
- Run the fourth section "Run the Experiment" to start the experiment.

### Expected output
The car will go to the destination in the upper-right corner of the square space, while speeding up to the velocity around 2.5. The video at the beginning demonstrated the expected result.