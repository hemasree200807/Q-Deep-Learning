import gym
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque


# 🧠 Neural Network
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, x):
        return self.model(x)


# 🎮 Environment
env = gym.make("MountainCar-v0", render_mode="human")

state_size = env.observation_space.shape[0]
action_size = env.action_space.n

model = DQN(state_size, action_size)
optimizer = optim.Adam(model.parameters(), lr=0.001)

memory = deque(maxlen=5000)

gamma = 0.95
epsilon = 1.0
epsilon_decay = 0.995
epsilon_min = 0.01


# 🔥 Training
episodes = 200

for episode in range(episodes):

    state, _ = env.reset()
    total_reward = 0

    while True:

        # explore / exploit
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            state_tensor = torch.FloatTensor(state)
            action = torch.argmax(model(state_tensor)).item()

        next_state, reward, done, _, _ = env.step(action)

        memory.append((state, action, reward, next_state, done))

        state = next_state
        total_reward += reward

        # 🧠 training
        if len(memory) > 64:
            batch = random.sample(memory, 64)

            for s, a, r, ns, d in batch:

                q_value = model(torch.FloatTensor(s))[a]

                target = r
                if not d:
                    target += gamma * torch.max(model(torch.FloatTensor(ns)))

                loss = (q_value - target.detach()) ** 2

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        if done:
            break

    # epsilon decay
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    print(f"Episode: {episode} | Reward: {total_reward}")

env.close()

# 🧾 keep window open
input("Training finished. Press Enter to exit...")