import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime, timedelta

class MonteCarloPortfolioSimulator:
    def __init__(self, tickers, weights, start_date='2020-01-01', 
                 initial_investment=10000, days_to_simulate=252, num_simulations=10000):
        self.tickers = tickers
        self.weights = np.array(weights)
        self.start_date = start_date
        self.end_date = datetime.now().strftime('%Y-%m-%d')
        self.initial_investment = initial_investment
        self.days_to_simulate = days_to_simulate
        self.num_simulations = num_simulations
        
        self.data = None
        self.returns = None
        self.mean_returns = None
        self.volatility = None
        self.correlation_matrix = None
        self.portfolio_return = None
        self.portfolio_volatility = None
        self.simulation_results = None
        self.final_values = None
        
    def load_data(self):
        print(f"Downloading data for {', '.join(self.tickers)}...")
        self.data = yf.download(self.tickers, start=self.start_date, end=self.end_date, multi_level_index=False)['Close']
        print(f"\nData shape: {self.data.shape}")
        print(f"Date range: {self.data.index[0]} to {self.data.index[-1]}")
        
    def calculate(self):
        self.returns = self.data.pct_change().dropna()
        print("\n" + "="*60)
        print("Daily Returns Statistics:")
        print("="*60)
        print(self.returns.describe())
        
        plt.figure(figsize=(11.69, 8.27))
        plt.subplot(1, 2, 1)
        stats.probplot(self.returns[self.tickers[0]], dist="norm", plot=plt)
        plt.title('Q-Q Plot (Normal Distribution Test)')
        plt.tight_layout()
        
        stat, p_value = stats.shapiro(self.returns[self.tickers[0]].sample(
            min(5000, len(self.returns))))
        print(f"\nShapiro-Wilk Test for Normality ({self.tickers[0]}):")
        print(f"Test Statistic: {stat:.4f}")
        print(f"P-value: {p_value:.4f}")
        print(f"Normal Distribution: {'Yes' if p_value > 0.05 else 'No'}")
        
        self.mean_returns = self.returns.mean()
        self.volatility = self.returns.std()
        self.correlation_matrix = self.returns.corr()
        
        print("\n" + "="*60)
        print("PORTFOLIO PARAMETERS")
        print("="*60)
        print("\nMean Daily Returns:")
        print(self.mean_returns)
        print(f"\nAnnualized Returns (approx 252 trading days):")
        print(self.mean_returns * 252)
        
        print("\nDaily Volatility (Standard Deviation):")
        print(self.volatility)
        print(f"\nAnnualized Volatility:")
        print(self.volatility * np.sqrt(252))
        
        print("\nCorrelation Matrix:")
        print(self.correlation_matrix)
        
        plt.subplot(1, 2, 2)
        sns.heatmap(self.correlation_matrix, annot=True, cmap='RdYlGn', 
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Asset Correlation Matrix')
        plt.show()
        
        self.portfolio_return = np.dot(self.weights, self.mean_returns)
        self.portfolio_volatility = np.sqrt(
            np.dot(self.weights.T, np.dot(self.returns.cov(), self.weights)))
        
        print("\n" + "="*60)
        print("PORTFOLIO ALLOCATION")
        print("="*60)
        for ticker, weight in zip(self.tickers, self.weights):
            print(f"  {ticker}: {weight*100:.0f}%")
        
        print(f"\nPortfolio Statistics:")
        print(f"  Expected Daily Return: {self.portfolio_return:.4f} "
              f"({self.portfolio_return*252*100:.2f}% annualized)")
        print(f"  Daily Volatility: {self.portfolio_volatility:.4f} "
              f"({self.portfolio_volatility*np.sqrt(252)*100:.2f}% annualized)")
        
    def run(self):
        print("\n" + "="*60)
        print("RUNNING MONTE CARLO SIMULATION")
        print("="*60)
        print(f"Initial Investment: ${self.initial_investment:,.0f}")
        print(f"Time Horizon: {self.days_to_simulate} days (~1 year)")
        print(f"Number of Simulations: {self.num_simulations:,}")
        print("\nSimulating...")
        
        self.simulation_results = np.zeros((self.days_to_simulate, self.num_simulations))
        
        for sim in range(self.num_simulations):
            daily_returns = np.random.normal(
                self.portfolio_return, self.portfolio_volatility, self.days_to_simulate)
            price_path = self.initial_investment * np.exp(np.cumsum(daily_returns))
            self.simulation_results[:, sim] = price_path
        
        self.final_values = self.simulation_results[-1, :]
        
        print(f"Simulation complete! Generated {self.num_simulations:,} scenarios.")
        print(f"\nFinal Portfolio Value Statistics:")
        print(f"  Mean: ${self.final_values.mean():,.0f}")
        print(f"  Median: ${np.median(self.final_values):,.0f}")
        print(f"  Std Dev: ${self.final_values.std():,.0f}")
        print(f"  Min: ${self.final_values.min():,.0f}")
        print(f"  Max: ${self.final_values.max():,.0f}")
        
    def visualize(self):
        plt.figure(figsize=(11.69, 8.27))
        
        plt.subplot(2, 2, 1)
        sample_paths = np.random.choice(self.num_simulations, 100, replace=False)
        for path in sample_paths:
            plt.plot(self.simulation_results[:, path], alpha=0.3, 
                    linewidth=0.5, color='#00BFA5')
        plt.axhline(y=self.initial_investment, color='#FF7043', 
                   linestyle='--', linewidth=2, label='Initial Investment')
        plt.title('Sample of 100 Simulation Paths')
        plt.xlabel('Trading Days')
        plt.ylabel('Portfolio Value ($)')
        plt.legend()
        
        plt.subplot(2, 2, 2)
        percentiles = [10, 25, 50, 75, 90]
        for p in percentiles:
            plt.plot(np.percentile(self.simulation_results, p, axis=1), 
                    label=f'{p}th percentile', linewidth=2)
        plt.axhline(y=self.initial_investment, color='#FF7043', 
                   linestyle='--', linewidth=2, label='Initial Investment')
        plt.title('Percentile Bands Over Time')
        plt.xlabel('Trading Days')
        plt.ylabel('Portfolio Value ($)')
        plt.legend()
        plt.grid(alpha=0.3)
        
        plt.subplot(2, 2, 3)
        plt.hist(self.final_values, bins=50, alpha=0.7, 
                color='#00BFA5', edgecolor='black')
        plt.axvline(x=self.initial_investment, color='#FF7043', 
                   linestyle='--', linewidth=2, label='Initial Investment')
        plt.axvline(x=np.median(self.final_values), color='#FFC107', 
                   linestyle='-', linewidth=2, label='Median Outcome')
        plt.title('Distribution of Final Portfolio Values')
        plt.xlabel('Final Portfolio Value ($)')
        plt.ylabel('Frequency')
        plt.legend()
        
        plt.subplot(2, 2, 4)
        sorted_values = np.sort(self.final_values)
        cumulative_prob = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
        plt.plot(sorted_values, cumulative_prob * 100, linewidth=2, color='#00BFA5')
        plt.axvline(x=self.initial_investment, color='#FF7043', 
                   linestyle='--', linewidth=2, label='Initial Investment')
        plt.axhline(y=50, color='#FFC107', linestyle='--', linewidth=1, alpha=0.5)
        plt.title('Cumulative Probability Distribution')
        plt.xlabel('Portfolio Value ($)')
        plt.ylabel('Probability (%)')
        plt.grid(alpha=0.3)
        plt.legend()
        
        plt.tight_layout()
        plt.show()
        
    def risk_metrics(self):
        confidence_level = 0.05
        var_value = np.percentile(self.final_values, confidence_level * 100)
        cvar_value = self.final_values[self.final_values <= var_value].mean()
        
        print("\n" + "="*60)
        print("RISK ANALYSIS")
        print("="*60)
        print(f"\nValue at Risk (VaR) at {confidence_level*100:.0f}% confidence:")
        print(f"  There is a {confidence_level*100:.0f}% chance your portfolio "
              f"will be worth less than ${var_value:,.0f}")
        print(f"  Potential loss: ${self.initial_investment - var_value:,.0f} "
              f"({(self.initial_investment - var_value)/self.initial_investment*100:.1f}%)")
        
        print(f"\nConditional VaR (CVaR):")
        print(f"  If things go badly (worst {confidence_level*100:.0f}% of outcomes), "
              f"average portfolio value: ${cvar_value:,.0f}")
        print(f"  Average loss in worst scenarios: "
              f"${self.initial_investment - cvar_value:,.0f}")
        
        prob_profit = (self.final_values > self.initial_investment).sum() / self.num_simulations * 100
        prob_double = (self.final_values > self.initial_investment * 2).sum() / self.num_simulations * 100
        prob_loss_50 = (self.final_values < self.initial_investment * 0.5).sum() / self.num_simulations * 100
        
        print(f"\nProbability Analysis:")
        print(f"  Probability of any profit: {prob_profit:.1f}%")
        print(f"  Probability of doubling investment: {prob_double:.1f}%")
        print(f"  Probability of losing 50%+: {prob_loss_50:.1f}%")
        
        expected_value = self.final_values.mean()
        expected_return = (expected_value - self.initial_investment) / self.initial_investment * 100
        
        print(f"\nExpected Outcomes:")
        print(f"  Expected Portfolio Value: ${expected_value:,.0f}")
        print(f"  Expected Return: {expected_return:.1f}%")
        
        return var_value, cvar_value, expected_value, expected_return, prob_profit, prob_double, prob_loss_50
        
    def dashboard(self):
        var_value, cvar_value, expected_value, expected_return, prob_profit, prob_double, prob_loss_50 = self.risk_metrics()
        
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        
        percentile_95 = np.percentile(self.final_values, 95)
        percentile_5 = np.percentile(self.final_values, 5)
        median_value = np.median(self.final_values)
        
        axes[0, 0].hist(self.final_values, bins=50, alpha=0.7, 
                       color='#00BFA5', edgecolor='black')
        axes[0, 0].axvline(x=self.initial_investment, color='#FF7043', 
                          linestyle='--', linewidth=3, 
                          label=f'Initial: ${self.initial_investment:,.0f}')
        axes[0, 0].axvline(x=median_value, color='#FFC107', 
                          linestyle='-', linewidth=3, 
                          label=f'Median: ${median_value:,.0f}')
        axes[0, 0].axvline(x=percentile_5, color='red', linestyle=':', 
                          linewidth=2, label=f'5th %ile: ${percentile_5:,.0f}')
        axes[0, 0].axvline(x=percentile_95, color='green', linestyle=':', 
                          linewidth=2, label=f'95th %ile: ${percentile_95:,.0f}')
        axes[0, 0].set_title('Distribution of Final Portfolio Values', 
                            fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Portfolio Value ($)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        returns_pct = (self.final_values - self.initial_investment) / self.initial_investment * 100
        axes[0, 1].hist(returns_pct, bins=50, alpha=0.7, 
                       color='#FF7043', edgecolor='black')
        axes[0, 1].axvline(x=0, color='#333', linestyle='--', 
                          linewidth=3, label='Break Even')
        axes[0, 1].axvline(x=np.median(returns_pct), color='#FFC107', 
                          linestyle='-', linewidth=3, 
                          label=f'Median: {np.median(returns_pct):.1f}%')
        axes[0, 1].set_title('Distribution of Returns', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Return (%)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        percentiles_to_plot = [5, 10, 25, 50, 75, 90, 95]
        colors_map = {5: 'red', 10: 'orange', 25: '#FF7043', 50: '#FFC107', 
                     75: '#00BFA5', 90: 'lightgreen', 95: 'green'}
        for p in percentiles_to_plot:
            axes[1, 0].plot(np.percentile(self.simulation_results, p, axis=1), 
                          label=f'{p}th %ile', linewidth=2, color=colors_map[p])
        axes[1, 0].axhline(y=self.initial_investment, color='#333', 
                          linestyle='--', linewidth=2, label='Initial')
        axes[1, 0].set_title('Portfolio Value Percentiles Over Time', 
                            fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Trading Days')
        axes[1, 0].set_ylabel('Portfolio Value ($)')
        axes[1, 0].legend(loc='best', fontsize=8)
        axes[1, 0].grid(alpha=0.3)
        
        risk_metrics = {
            'Expected Value': expected_value,
            'Median Value': median_value,
            '95th Percentile': percentile_95,
            '5th Percentile (VaR)': percentile_5,
            'CVaR (avg worst 5%)': cvar_value
        }
        metric_names = list(risk_metrics.keys())
        metric_values = list(risk_metrics.values())
        colors_bars = ['#FFC107', '#FFC107', 'green', 'red', 'darkred']
        bars = axes[1, 1].barh(metric_names, metric_values, 
                              color=colors_bars, alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(x=self.initial_investment, color='#333', 
                          linestyle='--', linewidth=3, label='Initial Investment')
        axes[1, 1].set_title('Key Risk Metrics', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Portfolio Value ($)')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3, axis='x')
        
        for bar in bars:
            width = bar.get_width()
            axes[1, 1].text(width, bar.get_y() + bar.get_height()/2, 
                          f'${width:,.0f}', ha='left', va='center', 
                          fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        scenarios = [
            ("Catastrophic Loss (>50%)", 
             (self.final_values < self.initial_investment * 0.5).sum() / self.num_simulations * 100),
            ("Significant Loss (20-50%)", 
             ((self.final_values >= self.initial_investment * 0.5) & 
              (self.final_values < self.initial_investment * 0.8)).sum() / self.num_simulations * 100),
            ("Moderate Loss (0-20%)", 
             ((self.final_values >= self.initial_investment * 0.8) & 
              (self.final_values < self.initial_investment)).sum() / self.num_simulations * 100),
            ("Moderate Gain (0-20%)", 
             ((self.final_values >= self.initial_investment) & 
              (self.final_values < self.initial_investment * 1.2)).sum() / self.num_simulations * 100),
            ("Good Gain (20-50%)", 
             ((self.final_values >= self.initial_investment * 1.2) & 
              (self.final_values < self.initial_investment * 1.5)).sum() / self.num_simulations * 100),
            ("Excellent Gain (50-100%)", 
             ((self.final_values >= self.initial_investment * 1.5) & 
              (self.final_values < self.initial_investment * 2)).sum() / self.num_simulations * 100),
            ("Exceptional Gain (>100%)", 
             (self.final_values >= self.initial_investment * 2).sum() / self.num_simulations * 100),
        ]
        
        print("\n" + "="*60)
        print("SCENARIO PROBABILITY TABLE")
        print("="*60)
        for scenario, probability in scenarios:
            print(f"{scenario:.<40} {probability:>6.2f}%")
        print("="*60)
        
        decision_summary = f"""
MONTE CARLO SIMULATION DECISION SUMMARY
{'='*60}
Portfolio: {', '.join([f'{t} ({w*100:.0f}%)' for t, w in zip(self.tickers, self.weights)])}
Initial Investment: ${self.initial_investment:,.0f}
Time Horizon: {self.days_to_simulate} days
{'='*60}

EXPECTED OUTCOMES:
- Expected Final Value: ${expected_value:,.0f}
- Median Final Value: ${median_value:,.0f}
- Expected Return: {expected_return:.1f}%

RISK METRICS:
- 5% VaR: ${percentile_5:,.0f} (potential loss: ${self.initial_investment - percentile_5:,.0f})
- CVaR (worst 5% avg): ${cvar_value:,.0f}
- 95% Confidence Interval: ${percentile_5:,.0f} to ${percentile_95:,.0f}

PROBABILITY ANALYSIS:
- Probability of Profit: {prob_profit:.1f}%
- Probability of 50%+ Loss: {prob_loss_50:.1f}%
- Probability of Doubling: {prob_double:.1f}%
{'='*60}
        """
        print(decision_summary)
        with open('./decision-summary.txt', 'w', encoding='utf-8') as file:
            file.write(decision_summary)
        
    def run_full_analysis(self):
        self.load_data()
        self.calculate()
        self.run()
        self.visualize()
        self.dashboard()


if __name__ == "__main__":
    tickers = ['SPY', 'ARMN', 'SNDK', 'ORCL', 'EOSE', 'WDC', 'HYMC', 'NBTX', 'CLS', 'AU', 'MU']
    weights = [0.3, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07]
    
    simulator = MonteCarloPortfolioSimulator(
        tickers=tickers,
        weights=weights,
        start_date='2025-06-29',
        initial_investment=100_000,
        days_to_simulate=256,
        num_simulations=100_000
    )
    
    simulator.run_full_analysis()
