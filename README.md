# COMP3106A Final Project Details

**Group #:** 36

**Group Members:**

- Mason McLeod (101229241)
- Paige Noualy (101236315)

## Acknowledgments

- This project implementation is directly built on the DeepBots framework and specifically based on the DeepBots robot Supervisor Scheme Tutorial project.
- Deepbots framework: [Deepbots](https://github.com/aidudezzz/deepbots)
- Deepbots robotSupervisorSchemeTutorial tutorial project: [Deepbots tutorial project](https://github.com/aidudezzz/deepbots-tutorials)
- `PPO_agent.py` and `utilities.py` are not written by us; they are from the deepbots framework.

## How to Run

1. Download Webots from [https://cyberbotics.com/](https://cyberbotics.com/)
2. Make sure you have Python version 3.10 installed (must be version 3.10). You can download Python 3.10 from [https://www.python.org/downloads/release/python-31011](https://www.python.org/downloads/release/python-31011) with the installers located at the very bottom of the page.
3. Run the following command to install all dependencies:

```bash
py -3.10 -m pip install -r requirements.txt
```
4. Go to `/worlds` and select to open `epuck_training.wbt` in Webots. For different options running the simulation, see the constants at the top of the controller `epuck_project_controller_1.py`.

## Additional Info
Our pretrained agents can be found within `controllers/epuck_project_controller_1/trained_agents`.
The raw data of all episodes from each agent in `/trained_agents` is stored in `/saved_output`, with the subfolders referring to each of the six different agents and their reward function.