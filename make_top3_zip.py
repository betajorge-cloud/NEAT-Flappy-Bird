import zipfile
import os

models = ['models\\best_net_robust.pickle','models\\best_net_robust_seed4.pickle','models\\best_net_robust_seed5.pickle']
# add paired genomes if present
for m in list(models):
    g = m.replace('net','genome')
    if os.path.exists(g):
        models.append(g)
with zipfile.ZipFile('top3_models.zip','w') as z:
    for p in models:
        if os.path.exists(p):
            z.write(p)
            print('added',p)
print('zip created')
