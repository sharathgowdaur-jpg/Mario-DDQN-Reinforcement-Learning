
<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0D1117,50:E52521,100:049CD8&height=250&section=header&text=MARIO%20AI&fontSize=65&fontColor=FFFFFF&animation=fadeIn&fontAlignY=38&desc=Double%20Deep%20Q-Network%20%7C%20Reinforcement%20Learning&descAlignY=60&descSize=17" width="100%"/>

# 🍄 Super Mario Bros — DDQN AI Agent

### Learning to Play. Learning to Adapt. Learning to Win.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

![RL](https://img.shields.io/badge/Reinforcement-Learning-8B5CF6?style=for-the-badge)
![Algorithm](https://img.shields.io/badge/Algorithm-DDQN-E52521?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Training%20%26%20Optimization-yellow?style=for-the-badge)

**An AI agent that learns to play Super Mario Bros through experience, rewards, and deep reinforcement learning.**

[Overview](#-project-overview) •
[Architecture](#-system-architecture) •
[Results](#-training-results) •
[Installation](#-installation) •
[Gameplay](#-run-the-trained-agent)

</div>

---

## 🎮 Project Overview

This project implements an autonomous Super Mario Bros
playing agent using **Double Deep Q-Networks (DDQN)**,
a deep reinforcement learning algorithm designed to
reduce Q-value overestimation.

Unlike traditional rule-based game agents, Mario learns
through continuous interactions with the environment,
receiving rewards and penalties based on its actions.

The agent processes raw game observations using a
Convolutional Neural Network (CNN) and progressively
improves its decision-making through experience replay,
temporal difference learning, and neural network optimization.

This project was developed as part of a
**Reinforcement Learning Assignment** following the
official PyTorch Mario reinforcement learning tutorial.

---

## 🎯 Project Objectives

- Implement a Double Deep Q-Network from scratch.
- Understand reinforcement learning fundamentals.
- Process raw game frames using computer vision techniques.
- Train an autonomous game-playing agent.
- Reduce Q-value overestimation using two neural networks.
- Evaluate agent performance using measurable metrics.
- Save and reload trained model checkpoints.
- Improve the agent towards successful level completion.

---

## ✨ Key Features

| Feature | Implementation |
|---|---|
| 🤖 Autonomous AI Agent | Double Deep Q-Network |
| 🧠 Deep Learning | Convolutional Neural Network |
| 👁️ Computer Vision | Grayscale, resizing and frame stacking |
| 🎮 Game Environment | Super Mario Bros — World 1-1 |
| 🔄 Experience Replay | Random mini-batch sampling |
| 🎯 Action Selection | Epsilon-greedy policy |
| ⚡ Optimization | Adam optimizer |
| 📉 Loss Function | Smooth L1 Loss |
| 🛡️ Training Stability | Gradient clipping |
| 💾 Model Persistence | PyTorch checkpoints |
| 📊 Performance Analysis | Matplotlib and CSV metrics |
| 🖥️ Hardware Support | CPU and CUDA GPU |
| 🕹️ Live Gameplay | Saved model inference |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Super Mario Bros Environment] --> B[Raw RGB Frames]
    B --> C[Frame Skipping]
    C --> D[Grayscale Conversion]
    D --> E[Resize 84 x 84]
    E --> F[Stack 4 Frames]
    F --> G[Online CNN Network]
    G --> H[Epsilon-Greedy Policy]
    H --> I[Select Action]
    I --> A
    A --> J[Reward and Next State]
    J --> K[Experience Replay Buffer]
    K --> L[Random Mini-Batch]
    L --> M[Double DQN Learning]
    G --> M
    N[Target Network] --> M
    M --> O[Smooth L1 Loss]
    O --> P[Backpropagation]
    P --> Q[Adam Optimizer]
    Q --> G
    G -. Periodic Synchronization .-> N

    style A fill:#E52521,color:#fff
    style G fill:#049CD8,color:#fff
    style N fill:#43B047,color:#fff
    style M fill:#8B5CF6,color:#fff
    style K fill:#F5B041,color:#000
```

---

## 🧠 Neural Network Architecture

The agent uses a convolutional neural network to
extract spatial and temporal features from the
preprocessed game observations.

| Layer | Configuration | Output Shape |
|---|---|---|
| Input | Four grayscale frames | 4 × 84 × 84 |
| Conv2D | 32 filters, kernel 8, stride 4 | 32 × 20 × 20 |
| ReLU | Activation | 32 × 20 × 20 |
| Conv2D | 64 filters, kernel 4, stride 2 | 64 × 9 × 9 |
| ReLU | Activation | 64 × 9 × 9 |
| Conv2D | 64 filters, kernel 3, stride 1 | 64 × 7 × 7 |
| ReLU | Activation | 64 × 7 × 7 |
| Flatten | Feature extraction | 3136 |
| Linear | Fully connected | 512 |
| ReLU | Activation | 512 |
| Output | Q-value prediction | 2 |

```mermaid
flowchart LR
    A["Input\n4 × 84 × 84"]
    --> B["Conv2D\n32 Filters"]
    --> C["Conv2D\n64 Filters"]
    --> D["Conv2D\n64 Filters"]
    --> E["Flatten\n3136"]
    --> F["Dense\n512"]
    --> G["Q-Values\n2 Actions"]

    style A fill:#374151,color:#fff
    style B fill:#2563EB,color:#fff
    style C fill:#2563EB,color:#fff
    style D fill:#2563EB,color:#fff
    style E fill:#7C3AED,color:#fff
    style F fill:#7C3AED,color:#fff
    style G fill:#16A34A,color:#fff
```

---

## 🔬 Image Preprocessing

Raw game frames are transformed before being passed
to the neural network.

| Stage | Observation Shape |
|---|---|
| Original RGB Frame | 240 × 256 × 3 |
| Grayscale | 240 × 256 |
| Resize | 84 × 84 |
| Frame Stack | 4 × 84 × 84 |
| Batch Input | N × 4 × 84 × 84 |

### Preprocessing Techniques

- **Frame Skipping:** Repeats an action for up to four
  game steps.
- **Grayscale Conversion:** Removes unnecessary colour
  information.
- **Image Resizing:** Reduces computational complexity.
- **Frame Stacking:** Preserves temporal information
  across consecutive observations.
- **Normalization:** Scales pixel values from 0–255
  to 0–1.

---

## 🎮 Action Space

The initial implementation uses two controller actions
to simplify the reinforcement learning problem.

| Action ID | Controller Input | Movement |
|---|---|---|
| 0 | RIGHT | Move right |
| 1 | RIGHT + A | Jump right |

The neural network predicts a Q-value for each action.

The agent selects an action using an epsilon-greedy
exploration strategy during training and greedy action
selection during evaluation.

---

## 📐 Double DQN Algorithm

Traditional DQN can overestimate action values.

Double DQN separates action selection from action
evaluation using two neural networks.

### Online Network

- Selects the best action.
- Predicts current Q-values.
- Updates through backpropagation.

### Target Network

- Evaluates the action selected by the online network.
- Remains frozen between synchronization events.
- Receives periodic copies of the online network weights.

### Bellman Target

$$
a^* = \arg\max_a Q_{\text{online}}(s',a)
$$

$$
y = r + \gamma(1-d)Q_{\text{target}}(s',a^*)
$$

Where:

| Symbol | Description |
|---|---|
| s | Current state |
| s' | Next state |
| a | Action |
| r | Reward |
| γ | Discount factor |
| d | Terminal state indicator |
| Q | Estimated action value |

### DQN vs Double DQN

| Property | DQN | Double DQN |
|---|---|---|
| Action Selection | Target Network | Online Network |
| Action Evaluation | Target Network | Target Network |
| Overestimation Bias | More susceptible | Reduced |
| Experience Replay | Supported | Supported |
| Target Synchronization | Supported | Supported |

---

## 🔄 Experience Replay

The agent stores previous interactions as:

$$
(s_t,a_t,r_t,s_{t+1},d_t)
$$

Random mini-batches are sampled from the replay buffer
to train the neural network.

Benefits:

- Reduces correlation between consecutive observations.
- Allows reuse of previous experiences.
- Improves training data efficiency.
- Helps stabilize neural network updates.

---

## ⚙️ Training Configuration

The following hyperparameters were used for the
initial 1,000-episode training experiment.

| Hyperparameter | Value |
|---|---|
| Algorithm | Double DQN |
| Environment | SuperMarioBros-1-1-v0 |
| Training Episodes | 1,000 |
| Learning Rate | 0.00025 |
| Discount Factor | 0.9 |
| Batch Size | 32 |
| Replay Buffer | 10,000 |
| Initial Epsilon | 1.0 |
| Minimum Epsilon | 0.1 |
| Epsilon Decay | 0.999995 |
| Burn-in Steps | 1,000 |
| Learning Interval | 3 Steps |
| Target Sync Interval | 10,000 Steps |
| Frame Skip | 4 |
| Frame Stack | 4 |
| Optimizer | Adam |
| Loss Function | Smooth L1 Loss |
| Gradient Clipping | 10.0 |

---

## 📊 Training Results

<div align="center">

![Episodes](https://img.shields.io/badge/Episodes-1000-049CD8?style=for-the-badge)
![Steps](https://img.shields.io/badge/Training%20Steps-192512-8B5CF6?style=for-the-badge)
![Updates](https://img.shields.io/badge/Learning%20Updates-63837-43B047?style=for-the-badge)

</div>

### Initial Training Experiment

| Performance Metric | Recorded Result |
|---|---:|
| Training Episodes Completed | 1,000 |
| Training Progress | 100% |
| Total Agent Steps | 192,512 |
| Learning Updates | 63,837 |
| Final Episode Reward | 1,041.00 |
| Recent Average Reward | 676.80 |
| Best Training Reward | 1,831.00 |
| Final Episode Average Loss | 1.4126 |
| Final Episode Average Q-Value | 38.4494 |
| Final Exploration Rate | 0.381913 |
| Best Training Distance | 2,011 |
| Final Training Distance | 1,138 |
| Replay Memory Size | 10,000 |
| Successful Level Completions | 0 |

### Saved Model Gameplay Evaluation

| Metric | Result |
|---|---:|
| Checkpoint | mario_best.pth |
| Evaluation Policy | Greedy |
| Total Reward | 634.0 |
| Maximum Distance | 722 |
| Level Completed | False |

### Results Interpretation

The initial experiment demonstrates that the agent
can execute the reinforcement learning pipeline,
perform neural network updates, save checkpoints,
and independently select gameplay actions.

However, the agent has not yet successfully completed
the entire level.

Further training, hyperparameter optimization,
and evaluation-based checkpoint selection are required
to improve the learned policy.

> Completing training is not the same as mastering
> the environment. Level completion remains an ongoing
> optimization objective.

---

## 📈 Training Performance Visualization

The notebook automatically generates performance
graphs for the following metrics:

- Episode rewards
- Rolling average reward
- Training loss
- Average Q-values
- Exploration rate
- Maximum distance travelled
- Episode length

<div align="center">

<img src="results/training_performance.png" width="95%" alt="DDQN Training Performance"/>

</div>

The experiment results are also exported as:

```text
results/training_metrics.csv
```

---

## 🛠️ Technology Stack

<div align="center">

<img src="https://skillicons.dev/icons?i=python,pytorch,github,git,vscode&theme=dark" />

</div>

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Neural network and optimization |
| Gym | Reinforcement learning interface |
| Gym Super Mario Bros | Game environment |
| NES-Py | NES game emulator and controls |
| NumPy | Numerical and array processing |
| Pillow | Image preprocessing |
| Matplotlib | Performance visualization |
| Jupyter Notebook | Development and experimentation |
| Git & GitHub | Version control |

---

## 📂 Project Structure

```text
Mario-DDQN-Reinforcement-Learning/
│
├── Mario_DDQN.ipynb
│
├── checkpoints/
│   ├── mario_best.pth
│   ├── mario_final.pth
│   ├── mario_episode_50.pth
│   ├── mario_episode_100.pth
│   └── ...
│
├── results/
│   ├── training_metrics.csv
│   └── training_performance.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/sharathgowdaur-jpg/Mario-DDQN-Reinforcement-Learning.git

cd Mario-DDQN-Reinforcement-Learning
```

### 2. Create a virtual environment

Python 3.10 is recommended for compatibility with
the legacy Mario emulator.

```bash
py -3.10 -m venv mario_env
```

### 3. Activate the environment

Windows:

```bash
mario_env\Scripts\activate
```

Linux / macOS:

```bash
source mario_env/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Register the Jupyter kernel

```bash
python -m ipykernel install --user --name mario_env --display-name "Python (Mario DDQN)"
```

### 6. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `Mario_DDQN.ipynb` and select the registered
Python kernel.

---

## 🏋️ Train the Agent

Open the notebook and configure the number of episodes.

```python
EPISODES = 1000
BATCH_SIZE = 32
MEMORY_CAPACITY = 10000
LEARNING_RATE = 0.00025
```

For an initial pipeline test:

```python
EPISODES = 5
```

Execute the notebook cells to start training.

The training pipeline automatically:

1. Initializes the Mario environment.
2. Preprocesses game observations.
3. Collects replay experiences.
4. Calculates Double DQN targets.
5. Updates neural network parameters.
6. Saves model checkpoints.
7. Generates training statistics and graphs.

---

## 🕹️ Run the Trained Agent

After training, execute the following code in
the active Jupyter Notebook kernel.

### Load the best training-reward checkpoint

```python
play_mario("mario_best.pth")
```

### Load the final model

```python
play_mario("mario_final.pth")
```

### Evaluate the model

```python
evaluate_mario("mario_best.pth", episodes=10)
```

The agent selects actions independently using
the learned Q-values without random exploration.

Model architecture and helper functions must be
defined before loading a checkpoint.

---

## 💾 Model Checkpoints

| Checkpoint | Description |
|---|---|
| mario_best.pth | Highest training-reward checkpoint |
| mario_final.pth | Final training checkpoint |
| mario_episode_N.pth | Periodic training checkpoint |

Checkpoints contain:

- Online network parameters
- Target network parameters
- Optimizer state
- Exploration rate
- Current training step

Replay memory is not included in the saved checkpoints.

---

## 🧪 Implementation Status

- [x] Game environment initialization
- [x] Frame skipping
- [x] Grayscale conversion
- [x] Image resizing
- [x] Frame stacking
- [x] CNN implementation
- [x] Online and target networks
- [x] Experience replay
- [x] Epsilon-greedy exploration
- [x] Double DQN Bellman target
- [x] Backpropagation
- [x] Gradient clipping
- [x] Model checkpointing
- [x] Initial 1,000-episode training
- [x] Performance visualization
- [x] Autonomous gameplay evaluation
- [ ] Successful level completion
- [ ] Reliable winning policy

---

## 🔮 Future Enhancements

- Extended training with additional agent interactions.
- Prioritized Experience Replay.
- Dueling Double DQN architecture.
- Multi-step learning targets.
- Evaluation-based checkpoint selection.
- Hyperparameter optimization.
- Expanded Mario action space.
- Improved reward shaping.
- Training across multiple Mario levels.
- Real-time training dashboard.
- Comparison with PPO and other RL algorithms.

---

## 🎓 Learning Outcomes

Through this project, I gained practical experience in:

- Reinforcement learning fundamentals
- Markov Decision Processes
- Deep Q-Learning
- Double Deep Q-Networks
- Convolutional Neural Networks
- Computer vision preprocessing
- Experience replay mechanisms
- Temporal difference learning
- Bellman equations
- Neural network optimization
- Model checkpoint management
- Performance evaluation
- Python-based AI development

---

## 📚 References and Acknowledgements

This project is an educational implementation inspired by
the official PyTorch Mario reinforcement learning tutorial.

### Official Documentation

- [PyTorch Mario RL Tutorial](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Gym Super Mario Bros](https://github.com/Kautenja/gym-super-mario-bros)

### Research Paper

**Deep Reinforcement Learning with Double Q-learning**

Hado van Hasselt, Arthur Guez, and David Silver.

[Read the Double DQN Research Paper](https://arxiv.org/abs/1509.06461)

Super Mario Bros and its characters belong to Nintendo.
This repository is intended for educational and research
purposes and is not affiliated with Nintendo.

---

## 🎮 Game Environment Preview

<div align="center">

<img src="assets\Mario-DDQN-Reinforcement-Learning.png" width="500" alt="Super Mario Bros Original Environment State"/>

**Super Mario Bros — Original Environment State**

*Game observation captured using the Gym Super Mario Bros environment and visualized through Matplotlib.*

</div>

The original RGB game observation is processed through
grayscale conversion, image resizing, frame skipping,
and frame stacking before being passed to the Double
DQN neural network.

| Observation Property | Configuration |
|---|---|
| Environment | SuperMarioBros-1-1-v0 |
| Original Resolution | 240 × 256 |
| Colour Channels | RGB |
| Processed Resolution | 84 × 84 |
| Frame Stack | 4 |
| Algorithm | Double DQN |

---
"# Mario-DDQN-Reinforcement-Learning"

---

## 👨‍💻 Developer

<div align="center">

### SHARATH U R

**Artificial Intelligence & Machine Learning**

Reinforcement Learning | Deep Learning | Software Engineering

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/sharathgowdaur-jpg)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/sharath-u-r/)
[![Portfolio](https://img.shields.io/badge/Portfolio-8B5CF6?style=for-the-badge&logo=vercel&logoColor=white)](https://ur-portfolio-three.vercel.app/)
[![LeetCode](https://img.shields.io/badge/LeetCode-FFA116?style=for-the-badge&logo=leetcode&logoColor=black)](https://leetcode.com/u/sharath_u_r/)
[![Email](https://img.shields.io/badge/Email-EA4335?style=for-the-badge&logo=gmail&logoColor=white)](mailto:sharathgowdaur@gmail.com)

---

### ⭐ Star this repository if you find it useful!

**Every failure is another experience. Every experience is another opportunity to learn.**

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0D1117,50:E52521,100:049CD8&height=120&section=footer" width="100%"/>

</div>



---
