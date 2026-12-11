# File: epuck_project_controller_1.py

from deepbots.supervisor.controllers.robot_supervisor_env import RobotSupervisorEnv
from utilities import normalize_to_range
from PPO_agent import PPOAgent, Transition

from gym.spaces import Box, Discrete
import numpy as np
import pathlib


# Tunable constants
# Smoke-test defaults: short run (~1–2 min with Webots "Run as fast as possible").
# For real training, raise EPISODE_LIMIT (e.g. 2000) and STEPS_PER_EPISODE (e.g. 400).
GOAL_THRES = 0.08          # meters; counts as reaching the ball
STEPS_PER_EPISODE = 1000    # max steps before episode timeout (~6.4s at 32ms)
TIME_PENALTY = 0.01         # per-step reward penalty
GOAL_REWARD = 10.0          # bonus when the ball is reached
SOLVED_WINDOW = 5           # episodes used to judge "solved"
SOLVED_SUCCESS_RATE = 0.8   # fraction of successes required in that window
MOTOR_SPEED = 5.0           # wheel velocity magnitude (rad/s)
NUM_ACTIONS = 4             # forward, turn left, turn right, stop
EPISODE_LIMIT = 200         # max training episodes (smoke test)
TRAINED_AGENT_NAME = "epuck_ball_seek"

class BallPusherRobot(RobotSupervisorEnv):
  def __init__(self):
    super().__init__()

    # Define agent's observation space using Gym's Box, setting the lowest and highest possible values
    # [robot_x, robot_y, ball_x, ball_y, yaw] (world is 2x2)
    self.observation_space = Box(
      low=np.array([-1.0, -1.0, -1.0, -1.0, -1.0]),
      high=np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
      dtype=np.float64
    )

    # Define agent's action space using Gym's Discrete
    self.action_space = Discrete(NUM_ACTIONS)

    # Grab the robot reference from the supervisor to access various robot methods
    self.robot = self.getSelf()

    # Get the ball
    self.ball = self.getFromDef("RED_BALL")

    # Get the motor devices
    self.left_motor = self.getDevice('left wheel motor')
    self.right_motor = self.getDevice('right wheel motor')

    # Set starting position and set starting velocity to 0.0
    self.left_motor.setPosition(float('inf'))
    self.right_motor.setPosition(float('inf'))
    self.left_motor.setVelocity(0.0)
    self.right_motor.setVelocity(0.0)

    # Initialize previous distance from the ball for assessing if robot has moved closer to ball
    self.prev_dist = None

    self.steps_per_episode = STEPS_PER_EPISODE
    self.episode_step = 0  # Current step within the episode (for timeout)
    self.episode_score = 0  # Score accumulated during an episode
    self.episode_score_list = []  # Episode returns (optional logging)
    self.episode_success_list = []  # 1 if reached ball, 0 if timed out
    self.reached_goal = False
  

  def _refresh_nodes(self):
    """Re-acquire robot/ball handles (needed after simulation reset)."""
    self.robot = self.getSelf()
    self.ball = self.getFromDef("RED_BALL")

  # Get the observations for the PPO agent to make its decisions
  # Returns [robot_x, robot_y, ball_x, ball_y, yaw] (normalized)
  def get_observations(self):
    self._refresh_nodes()
    robot_pos = self.robot.getPosition()
    ball_pos = self.ball.getPosition()

    # Orientation matrix is row-major; yaw around Z from forward (+X) axis
    orient = self.robot.getOrientation()
    yaw = np.arctan2(orient[3], orient[0])

    # Normalize the observations before returning them
    robot_x = normalize_to_range(robot_pos[0], -1.0, 1.0, -1.0, 1.0, clip=True)
    robot_y = normalize_to_range(robot_pos[1], -1.0, 1.0, -1.0, 1.0, clip=True)
    ball_x = normalize_to_range(ball_pos[0], -1.0, 1.0, -1.0, 1.0, clip=True)
    ball_y = normalize_to_range(ball_pos[1], -1.0, 1.0, -1.0, 1.0, clip=True)
    yaw = normalize_to_range(yaw, -np.pi, np.pi, -1.0, 1.0, clip=True)

    return [robot_x, robot_y, ball_x, ball_y, yaw]


  # Reset the PPO agent's observations when a new episode is started
  def get_default_observation(self):
    self._refresh_nodes()
    self.left_motor.setPosition(float("inf"))
    self.right_motor.setPosition(float("inf"))
    self.left_motor.setVelocity(0.0)
    self.right_motor.setVelocity(0.0)
    self.episode_step = 0
    self.prev_dist = None
    self.reached_goal = False
    # Returns a zero vector as a default observation
    return [0.0 for _ in range(self.observation_space.shape[0])]
  

  # Determine the agent's reward
  def get_reward(self, action=None):
    self._refresh_nodes()
    robot_pos = self.robot.getPosition()
    ball_pos = self.ball.getPosition()
    dist = np.hypot(ball_pos[0] - robot_pos[0], ball_pos[1] - robot_pos[1])

    if self.prev_dist is None:
      self.prev_dist = dist

    # Positive when the robot moved closer since last step
    reward = self.prev_dist - dist
    reward -= TIME_PENALTY  # small time penalty

    # Reward if we've reached the goal (terminal)
    if dist < GOAL_THRES:
      reward += GOAL_REWARD

    self.prev_dist = dist
    return reward

      
  # Determine if episode has reached a terminal state
  def is_done(self):
    self.episode_step += 1
    self._refresh_nodes()

    robot_pos = self.robot.getPosition()
    ball_pos = self.ball.getPosition()
    dist = np.hypot(ball_pos[0] - robot_pos[0], ball_pos[1] - robot_pos[1])

    # Success: close enough to the ball
    if dist < GOAL_THRES:
      self.reached_goal = True
      return True

    # Timeout: keep training episodes short
    if self.episode_step >= self.steps_per_episode:
      self.reached_goal = False
      return True

    return False


  # True when training can stop: robot reliably reaches the ball
  def solved(self):
    if len(self.episode_success_list) < SOLVED_WINDOW:
      return False
    return np.mean(self.episode_success_list[-SOLVED_WINDOW:]) >= SOLVED_SUCCESS_RATE


  def get_info(self):
    return None


  def render(self, mode="human"):
    pass

    
  # Relay the agent's chosen action to the wheel motors
  # 0 = forward, 1 = turn left, 2 = turn right, 3 = stop
  def apply_action(self, action):
    action = int(action[0])
    v = MOTOR_SPEED

    if action == 0:      # forward
      left_speed, right_speed = v, v
    elif action == 1:    # turn left
      left_speed, right_speed = -v / 2, v / 2
    elif action == 2:    # turn right
      left_speed, right_speed = v / 2, -v / 2
    else:                # stop
      left_speed, right_speed = 0.0, 0.0

    self.left_motor.setVelocity(left_speed)
    self.right_motor.setVelocity(right_speed)


env = BallPusherRobot()
agent = PPOAgent(number_of_inputs=env.observation_space.shape[0], number_of_actor_outputs=env.action_space.n)

trained_agents_dir = pathlib.Path(__file__).parent / "trained_agents"
trained_agents_dir.mkdir(exist_ok=True)


def agent_files_exist(save_stem):
  """True if both actor and critic pickles exist for this save stem."""
  return (
    (trained_agents_dir / f"{save_stem}_actor.pkl").is_file()
    and (trained_agents_dir / f"{save_stem}_critic.pkl").is_file()
  )


def next_available_agent_path(base_name=TRAINED_AGENT_NAME):
  """
  Return a path stem that will not overwrite existing saves.
  Uses base_name, then base_name_1, base_name_2, ...
  """
  if not agent_files_exist(base_name):
    return trained_agents_dir / base_name
  suffix = 1
  while agent_files_exist(f"{base_name}_{suffix}"):
    suffix += 1
  return trained_agents_dir / f"{base_name}_{suffix}"


trained_agent_path = trained_agents_dir / TRAINED_AGENT_NAME
if agent_files_exist(TRAINED_AGENT_NAME):
  print("Loading agent from trained data...")
  agent.load(str(trained_agent_path))

solved = False
episode_count = 0

# Run outer loop until the episodes limit is reached or the task is solved
while not solved and episode_count < EPISODE_LIMIT:
  observation = env.reset()
  env.episode_score = 0

  for step in range(env.steps_per_episode):
    # In training mode the agent samples from the probability distribution, naturally implementing
    # implementing exploration
    selected_action, action_prob = agent.work(observation, type_="selectAction")
    # Step the supervisor to get the current selected_action's reward, the new observation and 
    # whether we reached the done condition.
    new_observation, reward, done, info = env.step([selected_action])

    # Save the current state transition in agent's memory
    trans = Transition(observation, selected_action, action_prob, reward, new_observation)
    agent.store_transition(trans)

    env.episode_score += reward
    observation = new_observation

    if done:
      env.episode_score_list.append(env.episode_score)
      env.episode_success_list.append(1 if env.reached_goal else 0)
      agent.train_step(batch_size=step + 1)
      solved = env.solved()  # Check whether the task is solved
      break

  print(
    "\nEpisode #", episode_count,
    "Score:", round(env.episode_score, 3),
    "Success: ", bool(env.reached_goal),
  )
  episode_count += 1


# Deploy the agent after solving or reaching max episodes
if not solved:
  print("Task is not solved, deploying agent for testing...")
elif solved:
  print("Task is solved, deploying agent for testing...")
  save_path = next_available_agent_path(TRAINED_AGENT_NAME)
  print("Saving agent to:", save_path)
  agent.save(str(save_path))

observation = env.reset()

# Test the agent indefinitely
while True:
  # Pick the action with the highest score
  selected_action, action_prob = agent.work(observation, type_="selectActionMax")
  observation, _, done, _ = env.step([selected_action])
  if done:
    observation = env.reset()