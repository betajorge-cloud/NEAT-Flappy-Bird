import ensemble_analysis as ea
import json

nets = ea.load_nets()
if not nets:
    print(json.dumps([]))
else:
    val = ea.evaluate_individuals(nets, val_episodes=200)
    val_sorted = sorted(val, key=lambda x: x[1], reverse=True)
    top3 = [name for name, _ in val_sorted[:3]]
    print(json.dumps(top3))
