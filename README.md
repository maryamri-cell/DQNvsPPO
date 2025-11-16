# Grid World - Comparaison DQN vs PPO
Ces notebooks compare deux algorithmes de Reinforcement Learning (DQN et PPO) sur un environnement Grid World simple avec des objectifs fixes et variables.

## 📋 Vue d'ensemble

Le projet contient 4 fichiers Python qui implémentent et comparent deux algorithmes d'apprentissage par renforcement :
- **DQN** (Deep Q-Network) - Apprentissage hors-politique
- **PPO** (Proximal Policy Optimization) - Apprentissage sur-politique

Chaque algorithme est testé sur deux variantes d'environnement :
- **Objectif fixe** : La cible reste au même endroit (coin inférieur droit)
- **Objectif variable** : La cible change de position à chaque épisode

---

## 📁 Structure des fichiers

### 1. `DQN_grid_word1.1.py` - DQN avec Objectif Fixe

**Description** : Implémentation de DQN sur une grille 5×5 avec une cible fixe en position (4,4) et un obstacle en (2,2).

**Caractéristiques** :
- 🎯 Cible fixe : `[4, 4]`
- 🚧 Obstacle fixe : `[2, 2]`
- 🤖 Agent : Position aléatoire au départ
- 📊 Observation : Dictionnaire `{agent, target}`

**Paramètres DQN** :
```python
TOTAL_TIMESTEPS = 100000
LEARNING_RATE = 0.0005
BUFFER_SIZE = 50000
BATCH_SIZE = 64
TARGET_UPDATE_INTERVAL = 500
```

**Système de récompenses** :
- ✅ Atteindre la cible : `+100`
- ❌ Collision obstacle : `-20`
- ⏱️ Pénalité par step : `-1`

**Démonstration** :

![DQN Objectif Fixe](./Doc/DQN%20fixe.gif)

---

### 2. `DQN_grid_word1.2.py` - DQN avec Objectif Variable (Optimisé)

**Description** : Version optimisée de DQN avec **reward shaping** pour gérer un objectif qui change à chaque épisode.

**Caractéristiques** :
- 🎯 Cible variable : Change à chaque épisode
- 🚧 Obstacles fixes : `[1, 1]` et `[3, 3]`
- 📈 Reward shaping basé sur la distance de Manhattan
- 🔄 Observation vectorielle plate (4 valeurs)
- ⏰ Limite de temps : 100 steps par épisode

**Paramètres DQN optimisés** :
```python
TOTAL_TIMESTEPS = 100000
LEARNING_RATE = 0.0005
BUFFER_SIZE = 100000
BATCH_SIZE = 128
GAMMA = 0.99
EXPLORATION_FRACTION = 0.3
EXPLORATION_FINAL = 0.05  # 5% exploration finale
```

**Système de récompenses amélioré** :
- ✅ Atteindre la cible : `+100`
- 📍 Se rapprocher : `+1.0`
- 📍 S'éloigner : `-0.5`
- 🧱 Mouvement neutre : `-0.3`
- ❌ Collision obstacle : `-10`
- ⏱️ Timeout : `-5`

**Démonstration** :

![DQN Objectif Variable](./Doc/DQN%20variable.gif)

---

### 3. `PPOgrid_worldv1.1.py` - PPO avec Objectif Fixe

**Description** : Implémentation de PPO sur une grille 5×5 avec une cible fixe, baseline pour comparaison.

**Caractéristiques** :
- 🎯 Cible fixe : `[4, 4]`
- 🚧 Obstacle fixe : `[2, 2]`
- 🤖 Architecture : MultiInputPolicy
- 📊 Très stable et convergence rapide

**Paramètres PPO** :
```python
TOTAL_TIMESTEPS = 100000
N_STEPS = 512
LEARNING_RATE = 0.0003
```

**Système de récompenses** :
- ✅ Atteindre la cible : `+100`
- ❌ Collision obstacle : `-20`
- ⏱️ Pénalité par step : `-1`


---

### 4. `PPOgrid_wordv1.2.py` - PPO avec Objectif Variable

**Description** : PPO adapté pour gérer un objectif variable. **Performance 100% de succès** grâce à la stabilité de l'algorithme.

**Caractéristiques** :
- 🎯 Cible variable : Change à chaque épisode
- 🚧 Obstacle fixe : `[2, 2]`
- 🏆 Taux de succès : ~100%
- 🎨 Architecture réseau : `[64, 64]`

**Paramètres PPO** :
```python
TOTAL_TIMESTEPS = 500000  # Plus long pour l'objectif variable
N_STEPS = 512
LEARNING_RATE = 0.0003
POLICY_NET_ARCHITECTURES = [64, 64]
```

**Système de récompenses** :
- ✅ Atteindre la cible : `+100`
- ❌ Collision obstacle : `-20`
- ⏱️ Pénalité par step : `-1`

**Démonstration** :

![PPO Objectif Variable](./Doc/PPOVariable.gif)

---

## 🔬 Analyse Comparative

### Performance Générale

| Algorithme | Objectif Fixe | Objectif Variable | Stabilité | Vitesse d'entraînement |
|------------|---------------|-------------------|-----------|------------------------|
| **DQN**    | ⭐⭐⭐⭐ | ⭐⭐⭐ | Moyenne | Rapide |
| **PPO**    | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | Excellente | Moyenne |

### Taux de Succès (sur 100 épisodes)

```
DQN Objectif Fixe     : 90-95%
DQN Objectif Variable : 60-80% (avec optimisations)
PPO Objectif Fixe     : 98-100%
PPO Objectif Variable : 95-100%
```

### Pourquoi PPO est meilleur ?

**Avantages de PPO** :
1. ✅ **Apprentissage on-policy** : Apprend directement de ses expériences actuelles
2. ✅ **Mises à jour stables** : Clip les gradients pour éviter les grandes variations
3. ✅ **Moins d'hyperparamètres sensibles** : Plus robuste aux changements
4. ✅ **Meilleure généralisation** : S'adapte mieux aux objectifs variables

**Limitations de DQN** :
1. ⚠️ **Apprentissage off-policy** : Peut "oublier" avec le replay buffer
2. ⚠️ **Exploration ε-greedy** : 5% d'actions aléatoires même après entraînement
3. ⚠️ **Sensible aux hyperparamètres** : Nécessite un tuning précis
4. ⚠️ **Instabilité** : Peut avoir des performances variables

---

## 📊 Résultats Expérimentaux

### DQN avec Objectif Variable (après optimisations)
```
============================================================
RÉSULTATS FINAUX
============================================================
Taux de succès: 16/20 (80.0%)
Récompense moyenne: 59.45 ± 48.32
Récompense min/max: -42.0 / 95.0
============================================================
```

### PPO avec Objectif Variable
```
============================================================
RÉSULTATS FINAUX
============================================================
Taux de succès: 100/100 (100.0%)
Récompense moyenne: 87.32 ± 8.15
Récompense min/max: 72.0 / 98.0
============================================================
```

---

## 🎓 Concepts Clés

### Reward Shaping
Le **reward shaping** dans DQN v1.2 guide l'agent vers la cible :
```python
if distance_after < distance_before:
    reward = +1.0   # Se rapproche
elif distance_after > distance_before:
    reward = -0.5   # S'éloigne
```

### Exploration vs Exploitation
- **DQN** : ε-greedy (commence à 100%, finit à 5%)
- **PPO** : Entropy bonus intégré dans la policy

### On-policy vs Off-policy
- **On-policy (PPO)** : Apprend uniquement de ses expériences récentes
- **Off-policy (DQN)** : Apprend d'un buffer d'expériences passées

---

## 🛠️ Personnalisation

### Modifier la taille de la grille
```python
env = SimpleGridEnv(size=10)  # Grille 10×10
```

### Ajouter plus d'obstacles
```python
self._obstacle_locations = [
    np.array([1, 1]),
    np.array([3, 3]),
    np.array([2, 4]),  # Nouvel obstacle
]
```

### Changer les récompenses
```python
REWARD_TARGET = 100    # Atteindre la cible
REWARD_OBSTACLE = -20  # Collision
REWARD_STEP = -1       # Pénalité par step
```

---

## 📈 Visualisation avec TensorBoard

Tous les scripts loguent les métriques d'entraînement :

```bash
tensorboard --logdir=./grid_dqn_optimized_log/
tensorboard --logdir=./grid_ppo_log/
```

Métriques disponibles :
- 📊 Récompense par épisode
- 📉 Loss du réseau
- 🎯 Taux de succès
- ⏱️ Longueur des épisodes

---

## 🤝 Conclusion

### Recommandations

**Utilisez DQN si** :
- ✅ Vous avez un objectif fixe
- ✅ Vous voulez un entraînement rapide
- ✅ L'environnement est simple

**Utilisez PPO si** :
- ✅ Vous avez un objectif variable
- ✅ Vous privilégiez la stabilité
- ✅ Vous voulez des performances fiables
- ✅ L'environnement est complexe

**Pour ce projet Grid World avec objectif variable : PPO est clairement supérieur** 🏆

---
