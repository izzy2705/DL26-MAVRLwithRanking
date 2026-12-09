"""Model-based adapter to Gymnasium FrozenLake's transition table."""
import gymnasium as gym
import numpy as np

GAMMA = 0.99


class Lake:
    def __init__(self, slippery=False):
        env = gym.make('FrozenLake-v1', map_name='4x4', is_slippery=slippery)
        base = env.unwrapped
        self.tiles = np.char.decode(base.desc).ravel()
        self.S, self.A = env.observation_space.n, env.action_space.n
        self.start = int(np.flatnonzero(self.tiles == 'S')[0])
        self.terminal = np.isin(self.tiles, ['H', 'G'])
        self.live = np.flatnonzero(~self.terminal)
        self.P = np.zeros((self.S, self.A, self.S), dtype=np.float64)
        for s in self.live:
            for a in range(self.A):
                for p, ns, _, _ in base.P[int(s)][a]:
                    self.P[s, a, ns] += p
        env.close()
        # Custom reward on entering the next state; not the Gym default.
        reward_by_tile = np.where(self.tiles == 'G', 1.,
                                  np.where(self.tiles == 'H', -1., -.01))
        self.R = np.broadcast_to(reward_by_tile, self.P.shape).copy()
        self.eye_s = np.eye(self.S)
        self.eye_a = np.eye(self.A)
        self.q_true = self.q_values(self.R)

    def q_values(self, reward):
        v = np.zeros(self.S)
        for _ in range(2500):
            q = (self.P * (reward + GAMMA * v[None, None, :])).sum(-1)
            new_v = q.max(-1)
            new_v[self.terminal] = 0.
            if np.max(np.abs(new_v - v)) < 1e-10:
                break
            v = new_v
        return q

    def policy(self, reward):
        return self.q_values(reward).argmax(-1)

    def evaluate(self, policy, horizon=100):
        """Exact finite-horizon success/failure/discounted GT return from S."""
        p = self.P[np.arange(self.S), policy]
        expected_reward = (p * self.R[np.arange(self.S), policy]).sum(-1)
        mass = self.eye_s[self.start].copy()
        success = failure = total = 0.
        for t in range(horizon):
            total += GAMMA ** t * (mass @ expected_reward)
            mass = mass @ p
            success += mass[self.tiles == 'G'].sum()
            failure += mass[self.tiles == 'H'].sum()
            mass[self.terminal] = 0.
        return dict(success=float(success), failure=float(failure),
                    timeout=float(mass.sum()), gt_return=float(total))

    def segment(self, rng, length=8, expert=False):
        """Sample a padded trajectory from a random nonterminal start.

        The oracle only determines simulated feedback and query policy.
        For query trajectories choose a 50/50 random/expert mixture.
        """
        def action(s):
            if not expert and rng.random() < .5:
                return int(rng.integers(self.A))
            z = 5. * self.q_true[s]
            probs = np.exp(z - z.max())
            return int(rng.choice(self.A, p=probs / probs.sum()))

        s = int(rng.choice(self.live))
        a = action(s)
        states = np.zeros(length, dtype=int)
        next_states = states.copy()
        acts = states.copy()
        next_acts = states.copy()
        valid = np.zeros(length, dtype=bool)
        terminal = valid.copy()
        rewards = np.zeros(length)
        for t in range(length):
            ns = int(rng.choice(self.S, p=self.P[s, a]))
            done = self.terminal[ns]
            na = 0 if done else action(ns)
            states[t], next_states[t] = s, ns
            acts[t], next_acts[t] = a, na
            valid[t], terminal[t] = True, done
            rewards[t] = self.R[s, a, ns]
            if done:
                break
            s, a = ns, na
        return dict(s=states, ns=next_states, a=acts, na=next_acts,
                    valid=valid, terminal=terminal, rewards=rewards)
