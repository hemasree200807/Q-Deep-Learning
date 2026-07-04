# 🚗 Mountain Car Reinforcement Learning using DQN

A Deep Reinforcement Learning project developed using **Python** that trains an intelligent agent to solve the classic **Mountain Car** environment using a **Deep Q-Network (DQN)**. The agent learns to drive an underpowered car to the top of the mountain by interacting with the environment and improving its decision-making through experience.

---

## 📖 Project Overview

This project demonstrates the application of **Deep Reinforcement Learning** using the Mountain Car environment. A Deep Q-Network (DQN) agent learns the optimal policy by interacting with the environment, collecting rewards, and updating its neural network over multiple training episodes.

The trained agent gradually learns to build momentum by moving back and forth until it successfully reaches the goal at the top of the mountain.

---

## ✨ Features

- 🚗 Mountain Car environment simulation
- 🤖 Deep Q-Network (DQN) agent
- 🧠 Experience-based learning
- 📈 Reward-driven training
- 🏁 Goal-reaching evaluation
- 🎯 Automatic action selection
- ⚡ Deep Reinforcement Learning implementation
- 💻 Simple Python program

---

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- Gym / Gymnasium
- NumPy
- Matplotlib
- Pygame

---

## 📂 Project Structure

```
Mountain-Car-DQN/
│── dqn_mountaincar.py
```

---

## 🚀 Installation

### Clone the repository

```bash
git clone https://github.com/hemasree200807/Mountain-Car-DQN.git
```

### Navigate to the project directory

```bash
cd Mountain-Car-DQN
```

### Install the required packages

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

Run the application using:

```bash
python dqn_mountaincar.py
```

---

## ⚙️ How It Works

1. Initialize the Mountain Car environment.
2. Create the Deep Q-Network (DQN) agent.
3. Observe the current state of the environment.
4. Select actions using the learned policy.
5. Receive rewards based on the selected actions.
6. Store experiences and train the neural network.
7. Update the model over multiple training episodes.
8. Test the trained agent in the environment.

---

## 📊 Output

During execution, the application:

- Starts the Mountain Car environment.
- Trains the DQN agent over multiple episodes.
- Displays the Mountain Car simulation window.
- Learns to reach the goal by maximizing cumulative rewards.

---

## 📈 Training Visualization

The project demonstrates:

- Deep Q-Network learning process
- Reward-based policy improvement
- Agent interaction with the Mountain Car environment
- Successful navigation toward the goal

---

## 🎯 Learning Objective

The objective of the agent is to:

- Learn the optimal sequence of actions.
- Build enough momentum to climb the mountain.
- Reach the goal while maximizing cumulative rewards.
- Improve performance through continuous learning.

---

## 📈 Future Enhancements

- Double Deep Q-Network (DDQN)
- Dueling DQN
- Prioritized Experience Replay
- Interactive training dashboard
- Performance comparison with other RL algorithms
- Hyperparameter optimization

---

## 👩‍💻 Developed By

**Hemasree**

GitHub: https://github.com/hemasree200807

---

## 📄 License

This project is developed for educational and learning purposes.
