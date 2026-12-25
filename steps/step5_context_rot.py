"""Step 5: what happens when the history gets too long or too noisy."""
import context_rot

print("A) Big window, more and more noise")
for size in [0, 10, 50, 150]:
    print(context_rot.run_experiment(size, window=12000))

print("\nB) Small window: the oldest messages fall out")
for size in [0, 10, 50]:
    print(context_rot.run_experiment(size, window=500))
