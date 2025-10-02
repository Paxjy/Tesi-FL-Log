import matplotlib.pyplot as plt
import os

# Centralized data
epochs = [1, 2, 3, 4, 5]
centralized_loss = [0.04928772523999214, 0.04594862088561058, 0.041688401252031326, 0.046272292733192444, 0.04576626047492027]
centralized_accuracy = [0.991583224495719, 0.9921636917718764, 0.9931795095051517, 0.9925990422289943, 0.9925990422289943]
centralized_f1 = [0.9915790992646412, 0.9921598510394936, 0.9931784737940688, 0.9925965581180856, 0.9925974663643281]
centralized_precision = [0.9915861251632311, 0.9921671685308598, 0.9931785275035919, 0.9925993472979743, 0.9925980249265688]
centralized_recall = [0.991583224495719, 0.9921636917718764, 0.9931795095051517, 0.9925990422289943, 0.9925990422289943]

# Federated data
rounds = [1, 2, 3, 4, 5]
federated_loss = [0.05927739169323285, 0.05992482510112278, 0.05779103575957174, 0.0577575802185039, 0.05315993263239253]
federated_accuracy = [0.9881004208387753, 0.9876650703816572, 0.9889711217530112, 0.9895515890291685, 0.9905674067624438]
federated_f1 = [0.9880938493750306, 0.9876594070439587, 0.9889629630312716, 0.9895418824685576, 0.990559538434192]
federated_precision = [0.9881013406293374, 0.9876635012270754, 0.9889798471625727, 0.9895713596123125, 0.99058343248854]
federated_recall = [0.9881004208387753, 0.9876650703816572, 0.9889711217530112, 0.9895515890291685, 0.9905674067624438]

# Create output folder
output_dir = "plot_versus"
os.makedirs(output_dir, exist_ok=True)

# Function to generate and save comparison plots with a subtitle under the title
def plot_and_save(central_values, federated_values, metric_name, lower_is_better=True):
    plt.figure(figsize=(8,5))
    plt.plot(range(1, len(central_values)+1), central_values, marker='o', label=f'Centralized')
    plt.plot(range(1, len(federated_values)+1), federated_values, marker='s', label=f'Federated')
    plt.xlabel('Epochs / Rounds')
    plt.ylabel(metric_name)
    plt.title(f'Comparison {metric_name}: Centralized vs Federated')
    subtitle = 'Lower the Better' if lower_is_better else 'Higher the Better'
    plt.text(1, -0.12, subtitle, ha='center', va='center', fontsize=10, color='black', transform=plt.gca().transAxes)  # subtitle under the title
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"{metric_name.lower().replace('-', '_')}_versus.png"), bbox_inches='tight')
    plt.close()

# Generate and save comparison plots
metrics = {
    "Loss": (centralized_loss, federated_loss, True),
    "Accuracy": (centralized_accuracy, federated_accuracy, False),
    "F1-score": (centralized_f1, federated_f1, False),
    "Precision": (centralized_precision, federated_precision, False),
    "Recall": (centralized_recall, federated_recall, False)
}

for name, (central, federated, lower_is_better) in metrics.items():
    plot_and_save(central, federated, name, lower_is_better)
