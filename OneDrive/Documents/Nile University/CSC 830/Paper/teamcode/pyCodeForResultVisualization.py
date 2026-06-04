import matplotlib.pyplot as plt
import numpy as np

# Data from Table 2
k_steps = [1, 2, 3, 4, 5]
r_gcn_acc = [0.99, 0.98, 0.95, 0.918, 0.82]
hnsf_acc = [0.99, 0.99, 0.97, 0.935, 0.89]

# Create figure with publication-quality formatting
plt.figure(figsize=(10, 6))
plt.plot(k_steps, r_gcn_acc, 'o-', linewidth=2.5, markersize=10, 
         label='Standalone R-GCN', color='#D62728', markeredgewidth=1.5)
plt.plot(k_steps, hnsf_acc, 's-', linewidth=2.5, markersize=10, 
         label='HNSF (Proposed)', color='#1F77B4', markeredgewidth=1.5)

# Add labels and title with appropriate font sizes
plt.xlabel('Number of Reasoning Steps (k)', fontsize=14, fontweight='bold')
plt.ylabel('Test Accuracy', fontsize=14, fontweight='bold')
plt.title('Model Performance vs. Reasoning Complexity on CLUTRR', fontsize=16, fontweight='bold')
plt.legend(fontsize=12, loc='lower left')
plt.grid(True, alpha=0.3, linestyle='--')
plt.xticks(k_steps, fontsize=11)
plt.ylim(0.75, 1.01)

# Annotate each point with its accuracy value
for i, (x, y1, y2) in enumerate(zip(k_steps, r_gcn_acc, hnsf_acc)):
    plt.annotate(f'{y1:.3f}', (x, y1), textcoords="offset points", 
                 xytext=(0, 12), ha='center', fontsize=9, color='#D62728')
    plt.annotate(f'{y2:.3f}', (x, y2), textcoords="offset points", 
                 xytext=(0, -15), ha='center', fontsize=9, color='#1F77B4')

# Highlight the performance gap at k=5
plt.annotate('HNSF advantage: +7.0%', xy=(4.8, 0.86), xytext=(4.2, 0.79),
             arrowprops=dict(arrowstyle='->', color='gray', lw=1),
             fontsize=10, color='gray')

plt.tight_layout()
plt.savefig('accuracy_vs_complexity.png', dpi=300, bbox_inches='tight')
plt.show()