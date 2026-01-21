import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import random
from collections import defaultdict

class Action(Enum):
    """Three possible actions for incentive adjustments."""
    DECREASE = -1  # -δ
    NEUTRAL = 0    # 0
    INCREASE = 1   # +δ

@dataclass
class CountyState:
    """Represents the state of a county at time t."""
    county_id: str
    year: int
    hybrid_need: float  # N̂_it^hybrid
    osr: float          # Own Source Revenue performance
    dev: float          # Development spending performance
    delta_poverty: float  # Δ poverty (change in poverty)
    poverty: float       # Current poverty level
    population: float    # Population size
    
    def to_feature_vector(self) -> np.ndarray:
        """Convert state to feature vector for Q-learning."""
        # Normalize features for better learning
        return np.array([
            self.hybrid_need / 1000,  # Scale assumption
            self.osr,
            self.dev,
            self.delta_poverty,
            self.poverty,
            self.population / 1000000  # Scale to millions
        ])

class RLIncentiveSystem:
    """Reinforcement Learning based adaptive incentive system."""
    
    def __init__(
        self,
        delta: float = 0.05,  # δ parameter - max adjustment
        gamma: float = 0.9,   # Discount factor for future rewards
        alpha: float = 0.1,   # Learning rate
        exploration_rate: float = 0.1,  # Epsilon for exploration
        reward_weights: Tuple[float, float, float] = (0.5, 0.3, 0.2)
    ):
        """
        Initialize the RL incentive system.
        
        Args:
            delta: Maximum incentive adjustment (±δ)
            gamma: Discount factor for future rewards (0 < γ < 1)
            alpha: Learning rate for Q-updates
            exploration_rate: Probability of taking random action (epsilon)
            reward_weights: Weights for (Δpoverty, OSR, DEV) in reward function
        """
        self.delta = delta
        self.gamma = gamma
        self.alpha = alpha
        self.exploration_rate = exploration_rate
        
        # Reward function weights
        self.w1, self.w2, self.w3 = reward_weights
        
        # Q-table: state -> action -> Q-value
        # Using feature discretization for tabular Q-learning
        self.q_table = defaultdict(lambda: defaultdict(float))
        
        # For tracking performance
        self.history = []
        
    def discretize_state(self, state_vector: np.ndarray, bins: int = 10) -> str:
        """
        Discretize continuous state for tabular Q-learning.
        In practice, you might want to use function approximation for high-dimensional states.
        
        Args:
            state_vector: Continuous state features
            bins: Number of bins for discretization
            
        Returns:
            Discretized state key for Q-table
        """
        # Simple binning - could be improved with more sophisticated methods
        discretized = []
        for i, value in enumerate(state_vector):
            # Bin each feature
            bin_idx = min(int(value * bins), bins - 1)
            discretized.append(f"{i}_{bin_idx}")
        
        return "_".join(discretized)
    
    def calculate_reward(
        self,
        next_state: CountyState,
        current_state: Optional[CountyState] = None
    ) -> float:
        """
        Calculate reward based on next year's outcomes.
        
        R_it = ω₁Δpoverty_(t+1) + ω₂OSR_(t+1) + ω₃DEV_(t+1)
        
        Args:
            next_state: State at time t+1
            current_state: State at time t (optional, for relative calculations)
            
        Returns:
            Calculated reward value
        """
        # Using next_state values directly as described
        reward = (
            self.w1 * next_state.delta_poverty +  # Note: Δpoverty is already a change
            self.w2 * next_state.osr +
            self.w3 * next_state.dev
        )
        
        return reward
    
    def choose_action(self, state: CountyState, explore: bool = True) -> Action:
        """
        Choose action using ε-greedy policy.
        
        Args:
            state: Current county state
            explore: Whether to allow exploration
            
        Returns:
            Selected action
        """
        state_key = self.discretize_state(state.to_feature_vector())
        
        # Exploration: random action
        if explore and random.random() < self.exploration_rate:
            return random.choice(list(Action))
        
        # Exploitation: choose best action based on Q-values
        q_values = {}
        for action in Action:
            q_values[action] = self.q_table[state_key][action.value]
        
        # Choose action with highest Q-value
        best_action = max(q_values.items(), key=lambda x: x[1])[0]
        
        return best_action
    
    def get_action_value(self, action: Action) -> float:
        """
        Get the actual adjustment value for an action.
        
        Args:
            action: Selected action
            
        Returns:
            Adjustment value (-δ, 0, or +δ)
        """
        return action.value * self.delta
    
    def update_q_value(
        self,
        state: CountyState,
        action: Action,
        reward: float,
        next_state: CountyState
    ):
        """
        Update Q-value using temporal difference learning.
        
        Q(s,a) ← Q(s,a) + α[R + γ max_a' Q(s',a') - Q(s,a)]
        
        Args:
            state: Current state S_it
            action: Taken action A_it
            reward: Observed reward R_(i,t+1)
            next_state: Next state S_(i,t+1)
        """
        state_key = self.discretize_state(state.to_feature_vector())
        next_state_key = self.discretize_state(next_state.to_feature_vector())
        
        # Current Q-value
        current_q = self.q_table[state_key][action.value]
        
        # Maximum Q-value for next state
        max_next_q = float('-inf')
        for next_action in Action:
            q_val = self.q_table[next_state_key][next_action.value]
            if q_val > max_next_q:
                max_next_q = q_val
        
        # If no Q-values for next state yet, use 0
        if max_next_q == float('-inf'):
            max_next_q = 0
        
        # Temporal difference target
        target = reward + self.gamma * max_next_q
        
        # Update Q-value
        new_q = current_q + self.alpha * (target - current_q)
        self.q_table[state_key][action.value] = new_q
    
    def calculate_adjusted_need(
        self,
        hybrid_need: float,
        action: Action
    ) -> float:
        """
        Calculate adjusted need after incentive.
        
        N̂_it^adj = N̂_it^hybrid * (1 + A_it)
        
        Args:
            hybrid_need: Base hybrid need estimate
            action: Selected incentive action
            
        Returns:
            Adjusted need
        """
        adjustment = self.get_action_value(action)
        return hybrid_need * (1 + adjustment)
    
    def run_episode(
        self,
        county_data: List[Tuple[CountyState, CountyState]],
        county_id: str
    ) -> List[Dict]:
        """
        Run one episode (county's time series) through the RL system.
        
        Args:
            county_data: List of (current_state, next_state) pairs
            county_id: County identifier
            
        Returns:
            List of decisions and outcomes for the episode
        """
        episode_history = []
        
        for current_state, next_state in county_data:
            # Choose action
            action = self.choose_action(current_state)
            
            # Calculate reward based on next state
            reward = self.calculate_reward(next_state, current_state)
            
            # Update Q-value
            self.update_q_value(current_state, action, reward, next_state)
            
            # Calculate adjusted need
            adjusted_need = self.calculate_adjusted_need(
                current_state.hybrid_need,
                action
            )
            
            # Record decision
            record = {
                'county_id': county_id,
                'year': current_state.year,
                'action': action.name,
                'adjustment': self.get_action_value(action),
                'hybrid_need': current_state.hybrid_need,
                'adjusted_need': adjusted_need,
                'reward': reward,
                'current_osr': current_state.osr,
                'next_osr': next_state.osr,
                'current_poverty': current_state.poverty,
                'next_poverty': next_state.poverty,
                'delta_poverty': next_state.delta_poverty
            }
            
            episode_history.append(record)
            self.history.append(record)
        
        return episode_history
    
    def train(
        self,
        training_data: Dict[str, List[Tuple[CountyState, CountyState]]],
        epochs: int = 10
    ) -> pd.DataFrame:
        """
        Train the RL system on historical county data.
        
        Args:
            training_data: Dictionary mapping county_id to time series data
            epochs: Number of training epochs
            
        Returns:
            Training history DataFrame
        """
        for epoch in range(epochs):
            print(f"Training epoch {epoch + 1}/{epochs}")
            
            # Gradually decrease exploration
            self.exploration_rate = max(0.01, 0.1 * (0.9 ** epoch))
            
            for county_id, county_data in training_data.items():
                self.run_episode(county_data, county_id)
        
        return pd.DataFrame(self.history)
    
    def predict_action(self, state: CountyState) -> Action:
        """
        Predict optimal action for a given state (without exploration).
        
        Args:
            state: Current county state
            
        Returns:
            Optimal action
        """
        return self.choose_action(state, explore=False)
    
    def get_optimal_adjustment(self, state: CountyState) -> float:
        """
        Get optimal adjustment for a county state.
        
        Args:
            state: Current county state
            
        Returns:
            Optimal adjustment value
        """
        optimal_action = self.predict_action(state)
        return self.get_action_value(optimal_action)
    
    def analyze_policy(self, sample_states: List[CountyState]) -> pd.DataFrame:
        """
        Analyze learned policy on sample states.
        
        Args:
            sample_states: List of states to analyze
            
        Returns:
            Policy analysis DataFrame
        """
        analysis = []
        
        for state in sample_states:
            for action in Action:
                state_key = self.discretize_state(state.to_feature_vector())
                q_value = self.q_table[state_key][action.value]
                
                analysis.append({
                    'county_id': state.county_id,
                    'year': state.year,
                    'osr': state.osr,
                    'poverty': state.poverty,
                    'action': action.name,
                    'q_value': q_value,
                    'adjustment': self.get_action_value(action)
                })
        
        return pd.DataFrame(analysis)


# Example usage and data preparation
def prepare_sample_data() -> Dict[str, List[Tuple[CountyState, CountyState]]]:
    """
    Prepare sample training data.
    In practice, you would load this from your actual dataset.
    """
    training_data = {}
    
    # Sample data for two counties
    for county_id in ['A001', 'B002']:
        county_series = []
        
        for year in range(2010, 2020):
            # Create current state
            current_state = CountyState(
                county_id=county_id,
                year=year,
                hybrid_need=np.random.uniform(1000, 5000),
                osr=np.random.uniform(0.1, 0.9),
                dev=np.random.uniform(0.1, 0.9),
                delta_poverty=np.random.uniform(-0.1, 0.1),
                poverty=np.random.uniform(0.1, 0.6),
                population=np.random.uniform(10000, 500000)
            )
            
            # Create next state (year t+1)
            next_state = CountyState(
                county_id=county_id,
                year=year + 1,
                hybrid_need=current_state.hybrid_need * np.random.uniform(0.9, 1.1),
                osr=current_state.osr * np.random.uniform(0.8, 1.2),
                dev=current_state.dev * np.random.uniform(0.8, 1.2),
                delta_poverty=np.random.uniform(-0.15, 0.15),
                poverty=max(0, current_state.poverty + np.random.uniform(-0.1, 0.1)),
                population=current_state.population * np.random.uniform(0.98, 1.02)
            )
            
            county_series.append((current_state, next_state))
        
        training_data[county_id] = county_series
    
    return training_data


def main():
    """Main demonstration of the RL incentive system."""
    # Initialize the system
    rl_system = RLIncentiveSystem(
        delta=0.05,  # ±5% adjustments
        gamma=0.9,   # Emphasize long-term outcomes
        alpha=0.1,   # Moderate learning rate
        exploration_rate=0.2,  # Start with exploration
        reward_weights=(0.5, 0.3, 0.2)  # Weight poverty reduction highest
    )
    
    # Prepare sample data
    print("Preparing training data...")
    training_data = prepare_sample_data()
    
    # Train the system
    print("\nTraining RL system...")
    history_df = rl_system.train(training_data, epochs=5)
    
    # Analyze learned policy
    print("\nAnalyzing learned policy...")
    
    # Create sample states for analysis
    sample_states = []
    for county_id in ['A001', 'B002']:
        for poverty_level in [0.3, 0.5, 0.7]:  # Low, medium, high poverty
            sample_state = CountyState(
                county_id=county_id,
                year=2021,
                hybrid_need=3000,
                osr=0.5,
                dev=0.5,
                delta_poverty=0.0,
                poverty=poverty_level,
                population=200000
            )
            sample_states.append(sample_state)
    
    policy_analysis = rl_system.analyze_policy(sample_states)
    
    # Display policy insights
    print("\n=== Policy Insights ===")
    for _, row in policy_analysis.iterrows():
        if row['action'] == 'INCREASE':
            print(f"County {row['county_id']} (Poverty: {row['poverty']:.1%}): "
                  f"Q-value for INCREASE = {row['q_value']:.4f}")
    
    # Test on new state
    print("\n=== Test Prediction ===")
    test_state = CountyState(
        county_id='C003',
        year=2022,
        hybrid_need=2500,
        osr=0.3,  # Low revenue effort
        dev=0.6,  # Moderate development spending
        delta_poverty=-0.05,  # Improving poverty
        poverty=0.4,
        population=150000
    )
    
    optimal_action = rl_system.predict_action(test_state)
    adjustment = rl_system.get_optimal_adjustment(test_state)
    adjusted_need = rl_system.calculate_adjusted_need(
        test_state.hybrid_need,
        optimal_action
    )
    
    print(f"Test County C003:")
    print(f"  Current hybrid need: ${test_state.hybrid_need:,.2f}")
    print(f"  Optimal action: {optimal_action.name}")
    print(f"  Adjustment: {adjustment:+.1%}")
    print(f"  Adjusted need: ${adjusted_need:,.2f}")
    print(f"  Change: ${adjusted_need - test_state.hybrid_need:,.2f}")

if __name__ == "__main__":
    main()