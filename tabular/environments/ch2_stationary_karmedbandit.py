import numpy as np # For argmax, and default_rng

class StationaryKArmedBandit:
    def __init__(self, k, mean_q, sigma_q, sigma_r, seed=None):
        self.k = int(k) # K-number of bandits
        self.mean_q = mean_q #  Mean used for initializing the true action values (q*) of bandits
        self.sigma_q = sigma_q # Standard deviation used for initializing the true action values (q*) of bandits
        self.sigma_r = sigma_r # Standard deviation of reward
        self.rng = np.random.default_rng(seed) # Random seeding for reproducibility
        self.q_star = None # Set of k-normal dist bandits

    def reset(self): # Reset corresponds to new run or new bandit problem. new set of q*(a)
        # Initializes arms w/ values sampled from a normal distribution of mean=mean_q ad standard deviation=sigma_q
        self.q_star = self.rng.normal(self.mean_q, self.sigma_q, size=self.k)

    def step(self, action):
        if self.q_star is None: raise RuntimeError("Call reset() before step().") # Prevents calling step before reset
        a = int(action) # Selected action at step
        if not (0 <= a < self.k): raise ValueError(f"action must be in [0, {self.k-1}]; Instead got '{a}'.")
        # For experiment info/debugging
        optimal = int(np.argmax(self.q_star))
        reward = float(self.rng.normal(self.q_star[a], self.sigma_r)) # Samples reward from N(q*(a), sigma^2)
        info = {"optimal_action": optimal, "is_optimal": (a == optimal)}
        return reward, info
    