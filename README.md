# Reinforcement Learning Policy for a Multi-Agent Collaborative Task

CSC413 final project, University of Toronto Mississauga, Fall 2026.

## Introduction

We study how well reinforcement learning (RL), combined with a motion planner, can
solve a two-arm manipulation task with da Vinci Research Kit (dVRK) surgical robot
arms in simulation. The task is modelled on the Fundamentals of Laparoscopic Surgery
peg transfer:

1. Arm 1 lifts a ring off a peg and places it on a target square.
2. Arm 2 picks the ring up and puts it back on the peg.

The two arms must never touch. We compare a planner, a policy trained with proximal
policy optimization (PPO), and a hybrid of the two, and test how each one copes with
noise in the measured ring pose.

## Model

- **Planner (baseline):** computes collision-free moves and grasps for both arms, in the style of cuArms. It is not trained.
- **PPO:** one neural network controls both arms.
- **Hybrid:** the planner and the network act together at every step: `action = clip(planner + α · network, −1, 1)`, with α = 0.25, 0.5 or 1.0.

**Forward pass.** The input is 58 numbers: joint angles, the previous action, and the
state of the task (tool, ring, peg and goal positions, ring orientation, and which arm
is holding the ring). The hybrid also sees the planner's action, so its input is 66
numbers. The input is normalized and passed through three hidden layers (256, 256 and
128 units, ELU). The output is 8 numbers: x, y and z movement and jaw open/close for
each arm. The tool orientation is fixed. A critic with the same hidden layers estimates
the value of each state and is only used in training.

**Parameters**

| | Policy (actor) | Critic | Total |
|---|---:|---:|---:|
| PPO | 114,832 | 113,922 | 228,754 |
| Hybrid | 116,880 | 115,970 | 232,850 |

These are the weights and biases of the four linear layers in each network, plus the
learned action noise (8 values in the policy, 1 in the critic).

**Architecture of the hybrid**

![Architecture diagram: the planner's action plus alpha times the residual policy's output, clipped and sent to the two arms](figures/architecture.png)

**Examples from the test episodes.** Four successful and four unsuccessful episodes of the
hybrid (α = 0.5, trained without noise, seed 42), tested with 2 mm / 5° noise. They are the
first four of each from one run of 256 episodes, shown at 2× speed.

*Successful:* all four complete the handoff and put the ring back on the peg. Clip 3 takes
about twice as long as the fastest one (33.8 s vs 17.5 s), because arm 1 needs several
tries to lift the ring.

![Four successful episodes](figures/examples_success.gif)

*Unsuccessful:* all four run out of time (40 s).

- **1 and 3:** arm 1 grips the ring but never gets it off the peg.
- **2:** arm 1 delivers the ring. Arm 2 grips it but loses it, and it ends up on the floor next to the target.
- **4:** arm 1 delivers the ring, but it tips onto its side and arm 2 cannot get a proper grip.

![Four unsuccessful episodes](figures/examples_failure.gif)

## Data

There is no fixed dataset. The training data is generated online in the mjlab physics
simulator, with 1024 environments running in parallel.

- **Randomization:** the starting positions, friction, ring mass and arm control gains change at every reset.
- **Transformations:** inputs are normalized with a running mean and standard deviation, and actions are clipped to [−1, 1].
- **Noise:** to test robustness, we add Gaussian noise to the ring pose that the controllers see: a fixed error per episode plus new noise at every step. The levels (standard deviation of position / yaw) go from 0.5 mm / 1.25° to 4 mm / 10°.
- **Evaluation:** there is no train/test split. Each trained model is tested on 1024 simulated episodes per noise level, with the same environment seed for every method.

## Training

| | |
|---|---|
| Algorithm | PPO, 24 steps per environment per iteration, 5 epochs, 12 minibatches |
| Learning rate | 3e-4, fixed |
| Discount γ / GAE λ / clip | 0.99 / 0.95 / 0.2 |
| Entropy coefficient / initial action std | 0.005 / 0.5 |
| Iterations | 6000 for PPO, 1500 for the hybrid |
| Seeds | 42, 43, 44 |

**Tuning.** The PPO settings above were the same for every run. We changed the reward, in
three versions described in [`docs/task1_reward.md`](docs/task1_reward.md), and compared
three values of α and three levels of training noise. We also ran 22 PPO trainings with
other reward weights, shorter episodes or a time penalty (one seed each). Twenty reached
84–97% success during training, against 93% for the original settings, and two with a
time penalty never succeeded. The final models use the original settings.

**Training curves**, trained without noise. The curves for the other two training-noise
levels are in `figures/`.

![Training curves for PPO and the hybrids, trained without noise](figures/training_curves_none.png)

## Results

The main metric is the success rate: the share of episodes that end with the ring back
on the peg and released within 40 s. We also measure collisions between the arms,
dropped rings, timeouts and time to success.

Success rate (%) for models trained without noise, as mean ± standard deviation over
three seeds. The planner is a single run.

| Method | No noise | 0.5 mm / 1.25° | 1 mm / 2.5° | 2 mm / 5° | 4 mm / 10° | Time to success, no noise |
|---|---:|---:|---:|---:|---:|---:|
| Planner (baseline) | 99.9 | 99.7 | 95.3 | 70.9 | 16.0 | 15.5 s |
| PPO | 82.6 ± 22.9 | 83.2 ± 22.7 | 80.4 ± 19.5 | 63.8 ± 15.6 | 21.2 ± 11.4 | 7.9 s |
| Hybrid α = 0.25 | 99.7 ± 0.1 | 99.2 ± 0.3 | 95.2 ± 0.9 | 70.0 ± 1.7 | 14.8 ± 2.4 | 15.7 s |
| Hybrid α = 0.5 | 99.7 ± 0.1 | 99.0 ± 0.3 | 94.2 ± 0.7 | 66.3 ± 1.0 | 15.0 ± 1.1 | 14.6 s |
| Hybrid α = 1.0 | 97.2 ± 2.4 | 95.4 ± 1.7 | 86.1 ± 2.0 | 47.8 ± 3.8 | 7.0 ± 0.9 | 12.0 s |

- Success drops sharply for every method once the noise reaches 2 mm / 5°. Most failed episodes run out of time; collisions and dropped rings are less common.
- PPO is about twice as fast as the planner, but its success rate varies a lot between seeds.
- The hybrids with α = 0.25 and 0.5 perform close to the planner.

All results, including the models trained with noise, are in
[`results/task1_results_summary.csv`](results/task1_results_summary.csv).
[`results/task1_results_columns.csv`](results/task1_results_columns.csv) explains the columns.

**Why this performance is reasonable.** Performance is reasonable given the difficulty
of the task. The key difficulty is managing the collision rate while the two arms work
close together to complete the handoff. PPO trades a slightly higher collision rate
(1–2%, against at most 0.2% for the planner) for finishing about twice as fast, although
its success rate varies a lot between seeds. The hybrid depends on α: with α = 0.25 or
0.5 it keeps the planner's high success rate and, at low noise, its low collision rate,
while α = 1.0 is faster but less reliable under noise. Noise mostly causes timeouts,
likely because the controllers aim at the wrong spot: at 2 mm / 5° the position error
(about 3–4.5 mm) is about as large as the play between the ring and the peg (about
3.4 mm), so grasps and insertions can keep missing until the 40 s limit. In the 256
example episodes, the hybrid succeeded 89% of the time when the fixed error in the
measured ring position was under 2 mm, but only 36% when it was over 5 mm
([`results/task1_example_episodes.csv`](results/task1_example_episodes.csv)).

## Ethical considerations

- The policy is not clinically validated. These simulation results should not be used to justify autonomous surgery.
- Any real use would need extensive testing, safety mechanisms and supervision by an experienced surgeon. The model does not account for people or other obstacles around the robot.
- The training data comes from simulation, so no patient or personal data is involved.
- **Limitations:** we trained with only three seeds, tested only in simulation, and gave the policy state information that a real robot would have to estimate with cameras or sensors.

## Authors

Fata A. Niazi, Hardik Narkhede, Austin Sunesh, Zhengbian Wang.

**Who did what**

- **Fata A. Niazi:** developed the planner, based on the cuArms approach, and its evaluation. Designed the ring-pose noise experiments and wrote the planner's noise model. Wrote the methods section of the report and reviewed other sections.
- **Hardik Narkhede:** defined the task and configured the simulator. Worked on the initial hypotheses and experiment design, the PPO reward, and the hybrid policy. Set up training on the lab machines and ran training and evaluation in parallel across several GPUs. Put together this repository and its README along with reviewing the report.
- **Zhengbian (Jerry) Wang:** designed the PPO reward tuning experiments: 22 configurations testing reward weights, episode length and a time penalty. Wrote several sections of the report along with proofreading and editing the final report, checked the results against the hypotheses and shared the NeurIPS formatting with Austin.
- **Austin Sunesh:**  selected the training seeds (43, 44, 45) and designed the multi-seed training/evaluation setup for the Task 1 PPO policies. Then planned the final report structure, wrote several sections, including the discussion and conclusion, and shared the NeurIPS formatting with Jerry.

## Repository contents

| Folder | Contents |
|---|---|
| `code/task1/` | task, rewards, noise model, hybrid and PPO settings |
| `code/planner/` | the planner |
| `code/scripts/` | evaluation, result tables and training run scripts |
| `code/tests/` | planner tests |
| `results/` | final results, training-curve data and the example episodes (CSV) |
| `docs/` | how the reward was designed |
| `state_information/` | early notes on the state each task needs |

The code imports the simulator as the `sim` package, which is not included here. To access
the developed simulator with all the assets, please contact Dr Amey at amey.pore@utoronto.ca.

## References

- cuArms: Huang et al., 2026. https://arxiv.org/abs/2610.36250
- mjlab: Zakka et al., 2026. https://arxiv.org/abs/2601.22074
- PPO: Schulman et al., 2017. https://arxiv.org/abs/1707.06347
- FLS peg transfer: Fried et al., 2004. https://doi.org/10.1097/01.sla.0000136941.46529.56
