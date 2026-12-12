# File: epuck_project_controller_1.py

from deepbots.supervisor.controllers.robot_supervisor_env import RobotSupervisorEnv
from utilities import normalize_to_range
from PPO_agent import PPOAgent, Transition

from gym.spaces import Box, Discrete
from datetime import datetime
import csv
import numpy as np
import pathlib


# Tunable constants
GOAL_THRES = 0.08           # meters; counts as reaching the ball
STEPS_PER_EPISODE = 500     # enough to reach a 0.75m ball with turns?
TIME_PENALTY = 0.01         # per-step reward penalty
ALIGN_WEIGHT = 0.01         # heading bonus/penalty
PROGRESS_WEIGHT = 10.0      # scales millimetre-scale distance progress for F
HEADING_PROGRESS_WEIGHT = 1.0  # scales turn-step heading improvement for F
GOAL_REWARD = 10.0          # bonus when the ball is reached
SOLVED_WINDOW = 100         # size of window of most recent episodes to determine if solved
SOLVED_SUCCESS_RATE = 0.8   # percent of successes required in success window
MOTOR_SPEED = 5.0           # wheel velocity magnitude (rad/s)
NUM_ACTIONS = 3             # forward, turn left, turn right
EPISODE_LIMIT = 4000        # max training episodes (set this to 0 to skip training and test a loaded agent)
# If loading an agent, this name needs to match the agent files in /trained_agents (minus the _actor/critic at the end).
TRAINED_AGENT_NAME = "reward_F_4000"
LOAD_BASE_AGENT = False     # Set this to true if you want to load a pretrained agent from /trained_agents
BALL_Z_POS = 0.02           # Constant for the ball's z position
WALL_MARGIN = 0.5           # For randomizing position of the ball
ARENA_HALF = 1.0            # World is 2x2 meters
REWARD_TYPE = "F"           # Options: A, B, C, D, E, or F. These correspond to the reward function listed in get_reward()


class BallPusherRobot(RobotSupervisorEnv):
  def __init__(self):
    super().__init__()

    # [ball_x_rel, ball_y_rel, yaw]
    self.observation_space = Box(
      low=np.array([-1.0, -1.0, -1.0]),
      high=np.array([1.0, 1.0, 1.0]),
      dtype=np.float64
    )
    self.action_space = Discrete(NUM_ACTIONS)

    self.robot = None
    self.ball = None
    self.left_motor = None
    self.right_motor = None
    self._setup_devices()

    self.prev_dist = None
    self.prev_align = None
    self.steps_per_episode = STEPS_PER_EPISODE
    self.episode_step = 0
    self.episode_score = 0
    self.episode_score_list = []
    self.episode_success_list = []
    self.reached_goal = False

  def _setup_devices(self):
    self.robot = self.getSelf()
    self.ball = self.getFromDef("RED_BALL")
    self.left_motor = self.getDevice("left wheel motor")
    self.right_motor = self.getDevice("right wheel motor")
    self.left_motor.setPosition(float("inf"))
    self.right_motor.setPosition(float("inf"))
    self.left_motor.setVelocity(0.0)
    self.right_motor.setVelocity(0.0)

  # Get the relative position of the robot to the goal
  def _goal_in_robot_frame(self):
    robot_pos = self.robot.getPosition()
    ball_pos = self.ball.getPosition()
    orient = self.robot.getOrientation()
    yaw = np.arctan2(orient[3], orient[0])

    dx = ball_pos[0] - robot_pos[0]
    dy = ball_pos[1] - robot_pos[1]

    # Get coordinates relative to the robots position wrt the ball
    rel_x = dx * np.cos(yaw) + dy * np.sin(yaw)
    rel_y = -dx * np.sin(yaw) + dy * np.cos(yaw)
    dist = np.hypot(dx, dy)
    return rel_x, rel_y, yaw, dist

  def get_observations(self):
    self._setup_devices()
    rel_x, rel_y, yaw, _ = self._goal_in_robot_frame()
    return [
      normalize_to_range(rel_x, -2.0, 2.0, -1.0, 1.0, clip=True),
      normalize_to_range(rel_y, -2.0, 2.0, -1.0, 1.0, clip=True),
      normalize_to_range(yaw, -np.pi, np.pi, -1.0, 1.0, clip=True),
    ]

  def get_default_observation(self):
    self._setup_devices()
    self._randomize_ball()
    self.episode_step = 0
    self.prev_dist = None
    self.prev_align = None
    self.reached_goal = False
    return self.get_observations()

  def _randomize_ball(self):
    lo = -ARENA_HALF + WALL_MARGIN
    hi = ARENA_HALF - WALL_MARGIN

    # Make sure the ball spawns a min distance from the robot
    while True:
      x = float(np.random.uniform(lo, hi))
      y = float(np.random.uniform(lo, hi))
      if np.hypot(x, y) >= 0.3:
        break

    self.ball.getField("translation").setSFVec3f([x, y, BALL_Z_POS])
    self.ball.resetPhysics()  # clear any leftover physics

  def get_reward(self, action=None):
    self._setup_devices()
    rel_x, _, _, dist = self._goal_in_robot_frame()

    # Initialize the previous distance from goal
    if self.prev_dist is None:
      self.prev_dist = dist

    align = rel_x / (dist + 1e-8)  # +1 ball ahead, 0 side, -1 behind
    if self.prev_align is None:
      self.prev_align = align

    match REWARD_TYPE:
      case "A":
        # Dense distance reward
        reward = (self.prev_dist - dist) - TIME_PENALTY
        if dist < GOAL_THRES:
          reward += GOAL_REWARD
      case "B":
        # Sparse reward
        reward = 0.0
        if dist < GOAL_THRES:
          reward += GOAL_REWARD
      case "C":
        # Cost-efficiency reward
        reward = -TIME_PENALTY
        if dist < GOAL_THRES:
          reward += GOAL_REWARD
      case "D":
        # Distance reward
        reward = -dist
        if dist < GOAL_THRES:
          reward += GOAL_REWARD
      case "E":
        # Heading-based progress reward
        progress = self.prev_dist - dist
        reward = progress + ALIGN_WEIGHT * align - TIME_PENALTY
        if dist < GOAL_THRES:
          reward += GOAL_REWARD
      case "F":
        # Action-conditioned heading/progress reward
        progress = self.prev_dist - dist
        heading_progress = align - self.prev_align
        action_id = int(action[0])
        if action_id == 0:  # forward
          reward = PROGRESS_WEIGHT * progress + ALIGN_WEIGHT * max(align, 0.0) - TIME_PENALTY
        else:               # turn left / turn right
          reward = HEADING_PROGRESS_WEIGHT * heading_progress - TIME_PENALTY
        if dist < GOAL_THRES:
          reward += GOAL_REWARD
      case _:
        raise ValueError(f"Unknown REWARD_TYPE: {REWARD_TYPE!r} (expected 'A', 'B', 'C', 'D', 'E', or 'F')")

    self.prev_dist = dist
    self.prev_align = align
    return reward

  def is_done(self):
    self.episode_step += 1
    self._setup_devices()
    _, _, _, dist = self._goal_in_robot_frame()

    # Indicate if we've reached the goal
    if dist < GOAL_THRES:
      self.reached_goal = True
      return True

    # Quit early if we've taken too long
    if self.episode_step >= self.steps_per_episode:
      self.reached_goal = False
      return True

    return False

  # Check if we've had enough successes to stop training
  def solved(self):
    if len(self.episode_success_list) < SOLVED_WINDOW:
      return False
    return np.mean(self.episode_success_list[-SOLVED_WINDOW:]) >= SOLVED_SUCCESS_RATE

  # Keep these 2 methods, they're needed for deepbots
  def get_info(self):
    return None
  def render(self, mode="human"):
    pass

  # 0 = forward, 1 = turn left, 2 = turn right
  def apply_action(self, action):
    self._setup_devices()
    action = int(action[0])
    v = MOTOR_SPEED

    if action == 0:      # forward
      left_speed, right_speed = v, v
    elif action == 1:    # turn left
      left_speed, right_speed = -v / 2, v / 2
    else:                # turn right
      left_speed, right_speed = v / 2, -v / 2

    self.left_motor.setVelocity(left_speed)
    self.right_motor.setVelocity(right_speed)


env = BallPusherRobot()
agent = PPOAgent(number_of_inputs=env.observation_space.shape[0], number_of_actor_outputs=env.action_space.n)

controller_dir = pathlib.Path(__file__).parent
trained_agents_dir = controller_dir / "trained_agents"
trained_agents_dir.mkdir(exist_ok=True)

output_dir = controller_dir / "output"
output_dir.mkdir(exist_ok=True)
run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
episode_csv_path = output_dir / f"episode_data_{run_stamp}.csv"
time_elapsed_csv_path = output_dir / f"time_elapsed_{run_stamp}.csv"


# Check if an agent file exists for loading in (looks for actor and critic pickles)
def agent_files_exist(save_stem):
  return (
    (trained_agents_dir / f"{save_stem}_actor.pkl").is_file()
    and (trained_agents_dir / f"{save_stem}_critic.pkl").is_file()
  )


def timestamped_agent_path(base_name=TRAINED_AGENT_NAME):
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  return trained_agents_dir / f"{base_name}_{stamp}"


# Initilize the CSV file for storing episode stats
def init_episode_csv(path):
  with path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["episode_num", "score", "steps_taken", "success"])

# Log an episode to the CSV episode stats file
def log_episode_csv(path, episode_num, score, steps_taken, success):
  with path.open("a", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([episode_num, score, steps_taken, success])


def write_time_elapsed_csv(path, start_time, end_time):
  elapsed = end_time - start_time
  # Format elapsed as H:MM:SS.mmm for readability
  total_seconds = elapsed.total_seconds()
  hours, rem = divmod(total_seconds, 3600)
  minutes, seconds = divmod(rem, 60)
  elapsed_str = f"{int(hours)}:{int(minutes):02d}:{seconds:06.3f}"

  with path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["start_time", "end_time", "time_elapsed"])
    writer.writerow([
      start_time.strftime("%Y-%m-%d %H:%M:%S"),
      end_time.strftime("%Y-%m-%d %H:%M:%S"),
      elapsed_str,
    ])


trained_agent_path = trained_agents_dir / TRAINED_AGENT_NAME
if LOAD_BASE_AGENT and agent_files_exist(TRAINED_AGENT_NAME):
  print("Loading agent from trained data...")
  agent.load(str(trained_agent_path))
elif LOAD_BASE_AGENT:
  print("LOAD_BASE_AGENT is True but no base save found; training from scratch.")

solved = False

if EPISODE_LIMIT > 0:
  init_episode_csv(episode_csv_path)
  print("Logging episode data to:", episode_csv_path)
  print("Will log training duration to:", time_elapsed_csv_path)

  episode_count = 0
  training_start_time = datetime.now()

  # Run outer loop until the episodes limit is reached or the task is solved
  while not solved and episode_count < EPISODE_LIMIT:
    observation = env.reset()
    env.episode_score = 0

    for step in range(env.steps_per_episode):
      # In training mode the agent samples from the probability distribution, naturally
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

    success = bool(env.reached_goal)
    steps_taken = env.episode_step
    score = round(env.episode_score, 6)
    log_episode_csv(episode_csv_path, episode_count, score, steps_taken, success)

    episode_count += 1

  training_end_time = datetime.now()
  write_time_elapsed_csv(time_elapsed_csv_path, training_start_time, training_end_time)
  print(
    "Training duration saved to:", time_elapsed_csv_path,
    "| elapsed:", (training_end_time - training_start_time),
  )

  save_path = timestamped_agent_path(TRAINED_AGENT_NAME)
  print("Saving agent to:", save_path)
  agent.save(str(save_path))

  # Save and deploy after training (solved or episode limit)
  if solved:
    print("Task is solved, deploying agent for testing...")
  else:
    print("Task is not solved, deploying agent for testing...")

else:
  print("EPISODE_LIMIT=0: skipping training and going right to testing...")

observation = env.reset()
env.episode_score = 0

# Test the agent indefinitely
while True:
  # selectAction picks actions mostly according to the policy but allows for some exploration
  selected_action, action_prob = agent.work(observation, type_="selectAction")
  observation, reward, done, _ = env.step([selected_action])
  env.episode_score += reward
  if done:
    print(
      "Testing episode done.",
      "Score:", round(env.episode_score, 3),
      "Success:", bool(env.reached_goal),
    )
    observation = env.reset()
    env.episode_score = 0