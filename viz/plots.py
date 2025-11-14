# viz/plots.py
import matplotlib.pyplot as plt
def plot_learning(rewards, losses, success_rates):
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.plot(rewards); plt.title('Episode Reward')
    plt.subplot(1,3,2)
    plt.plot(losses); plt.title('Loss')
    plt.subplot(1,3,3)
    plt.plot(success_rates); plt.title('Success rates (per 50 ep)')
    plt.tight_layout()
    plt.savefig('training_plots.png')
    plt.show()
