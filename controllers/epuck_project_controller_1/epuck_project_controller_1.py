# File: epuck_project_controller_1.py

from controller import Robot, Motor
# from deepbots.supervisor.controllers.robot_supervisor_env import RobotSupervisorEnv
# from utilities import normalize_to_range
# from PPO_agent import PPOAgent, Transition

# from gym.spaces import Box, Discrete
# import numpy as np
# import torch
# import pathlib

# create the Robot instance.
robot = Robot()

# get the time step of the current world
timestep = int(robot.getBasicTimeStep())

# get the motor devices
leftMotor = robot.getDevice('left wheel motor')
rightMotor = robot.getDevice('right wheel motor')
# set the target position of the motors
leftMotor.setPosition(10.0)
rightMotor.setPosition(10.0)



while robot.step(timestep) != -1:
  pass