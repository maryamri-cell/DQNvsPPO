import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
# Ligne supprimée: from stable_baselines3.common.policies import MlpPolicy
import os

# Tenter d'importer Pygame.
try:
    import pygame
except ImportError:
    print("Avertissement: Pygame non trouvé. Le rendu visuel sera désactivé.")
    pygame = None

# --- CONFIGURATION UTILISATEUR (Modifiez ces valeurs) ---
MODEL_FILENAME = "ppo_grid_world_custom.zip"
TOTAL_TIMESTEPS = 500000   # Augmenté pour l'apprentissage de la cible aléatoire
N_STEPS = 512              # Taille du buffer/mini-lot pour PPO
LEARNING_RATE = 0.0003     # Taux d'apprentissage
DEMO_EPISODES = 100        # Nombre d'épisodes de démonstration à exécuter
SHOULD_TRAIN = False        # Mis à True pour entraîner le modèle sur la nouvelle tâche

# Architecture du réseau neuronal de la politique
POLICY_NET_ARCHITECTURES = [64, 64] 

# --- DÉFINITION DE LA CLASSE GRID WORLD (Cible Aléatoire) ---

class SimpleGridEnv(gym.Env):
    """
    Un environnement Grid World (5x5) avec obstacle (2,2).
    La cible change de position à chaque épisode (Random Goal).
    """
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self, render_mode=None, size=5):
        self.size = size
        self.window_size = 512
        
        # État: Position de l'agent et position de la cible
        self.observation_space = spaces.Dict(
            {
                "agent": spaces.Box(0, size - 1, shape=(2,), dtype=int),
                "target": spaces.Box(0, size - 1, shape=(2,), dtype=int),
            }
        )
        
        # Actions: 0: Droite, 1: Gauche, 2: Haut, 3: Bas
        self.action_space = spaces.Discrete(4)

        # L'obstacle reste fixe
        self._obstacle_location = np.array([2, 2])
        # La cible est initialisée à None et sera définie dans reset()
        self._target_location = None 

        self._action_to_direction = {
            0: np.array([0, 1]),   # Droite (colonne +1)
            1: np.array([0, -1]),  # Gauche (colonne -1)
            2: np.array([-1, 0]),  # Haut (ligne -1)
            3: np.array([1, 0]),   # Bas (ligne +1)
        }
        
        self.render_mode = render_mode
        self.window = None
        self.clock = None,
        if self.render_mode == "human" and pygame:
            pygame.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
            self.clock = pygame.time.Clock()


    def _get_obs(self):
        return {"agent": self._agent_location, "target": self._target_location}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Générer toutes les positions valides (non-obstacle)
        all_possible_positions = np.array([
            (r, c) for r in range(self.size) for c in range(self.size)
            if not np.array_equal([r, c], self._obstacle_location)
        ])
        
        # 1. Choisir une cible aléatoire parmi les positions valides
        target_index = self.np_random.choice(len(all_possible_positions))
        self._target_location = all_possible_positions[target_index]
        
        # 2. Les positions restantes sont valides pour l'agent
        agent_possible_positions = np.delete(all_possible_positions, target_index, axis=0)
        
        # 3. Choisir un emplacement d'agent aléatoire
        agent_index = self.np_random.choice(len(agent_possible_positions))
        self._agent_location = agent_possible_positions[agent_index]

        observation = self._get_obs()
        
        if self.render_mode == "human" and pygame:
            self._render_frame()

        return observation, {}

    def step(self, action: int):
        direction = self._action_to_direction[action]
        new_location = self._agent_location + direction

        # Assurer que la nouvelle position reste dans les limites
        new_location = np.clip(new_location, 0, self.size - 1)
        
        terminated = False
        reward = -1 # Pénalité de temps

        # 1. Collision avec l'Obstacle
        if np.array_equal(new_location, self._obstacle_location):
            reward = -20
            # L'agent ne bouge pas, mais on ne reset pas l'épisode
            pass 
        else:
            self._agent_location = new_location

        # 2. Atteinte de la Cible
        if np.array_equal(self._agent_location, self._target_location):
            reward = 100
            terminated = True 

        observation = self._get_obs()
        
        if self.render_mode == "human" and pygame:
            self._render_frame()

        return observation, reward, terminated, False, {} 

    # --- Code de rendu visuel (avec Pygame) ---
    def render(self):
        if self.render_mode == "human" and pygame:
            return self._render_frame()

    def _render_frame(self):
        if self.window is None:
            return

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255)) # Fond blanc
        pix_square_size = self.window_size / self.size

        # Dessiner la cible (Vert)
        if self._target_location is not None:
            target_center = (
                int((self._target_location[1] + 0.5) * pix_square_size),
                int((self._target_location[0] + 0.5) * pix_square_size),
            )
            pygame.draw.circle(canvas, (0, 200, 0), target_center, pix_square_size / 3)

        # Dessiner l'obstacle (Rouge)
        obstacle_rect = pygame.Rect(
            self._obstacle_location[1] * pix_square_size,
            self._obstacle_location[0] * pix_square_size,
            pix_square_size,
            pix_square_size,
        )
        pygame.draw.rect(canvas, (255, 0, 0), obstacle_rect)

        # Dessiner l'agent (Bleu)
        agent_center = (
            int((self._agent_location[1] + 0.5) * pix_square_size),
            int((self._agent_location[0] + 0.5) * pix_square_size),
        )
        pygame.draw.circle(canvas, (0, 0, 255), agent_center, pix_square_size / 3)

        # Dessiner la grille
        for x in range(self.size + 1):
            pygame.draw.line(
                canvas,
                (0, 0, 0),
                (0, pix_square_size * x),
                (self.window_size, pix_square_size * x),
                width=1,
            )
            pygame.draw.line(
                canvas,
                (0, 0, 0),
                (pix_square_size * x, 0),
                (pix_square_size * x, self.window_size),
                width=1,
            )

        self.window.blit(canvas, canvas.get_rect())
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None:
            pygame.quit()


# --- LOGIQUE PRINCIPALE : CHARGEMENT OU ENTRAÎNEMENT ---

if __name__ == "__main__":
    
    # Initialisation de l'environnement pour l'entraînement/le test
    env = SimpleGridEnv()
    
    # Définition des arguments de la politique
    policy_kwargs = dict(net_arch=POLICY_NET_ARCHITECTURES)

    # --- PHASE D'ENTRAÎNEMENT ---
    if SHOULD_TRAIN or not os.path.exists(MODEL_FILENAME):
        if os.path.exists(MODEL_FILENAME):
             print(f"Modèle '{MODEL_FILENAME}' existant. Entraînement forcé (SHOULD_TRAIN=True).")
        else:
            print(f"Le fichier de modèle '{MODEL_FILENAME}' n'existe pas. Démarrage de l'ENTRAÎNEMENT.")

        # Utilisation des hyperparamètres définis par l'utilisateur
        model = PPO("MultiInputPolicy", env, verbose=1, 
                    n_steps=N_STEPS, 
                    learning_rate=LEARNING_RATE,
                    tensorboard_log="./grid_ppo_log/",
                    policy_kwargs=policy_kwargs) 

        print(f"Démarrage de l'entraînement ({TOTAL_TIMESTEPS} timesteps, LR={LEARNING_RATE}, N_steps={N_STEPS}, Net_Arch={POLICY_NET_ARCHITECTURES})...")
        model.learn(total_timesteps=TOTAL_TIMESTEPS) 
        model.save(MODEL_FILENAME)
        print(f"Modèle entraîné et sauvegardé sous {MODEL_FILENAME}.")
    else:
        print(f"SHOULD_TRAIN=False et modèle '{MODEL_FILENAME}' trouvé. Saut de l'étape d'entraînement.")
        
    # --- PHASE DE DÉMONSTRATION (TEST) ---
    
    # 1. Charger le modèle entraîné
    test_env = SimpleGridEnv(render_mode="human")
    try:
        # Nous devons charger le modèle avec la même structure de politique
        model = PPO.load(MODEL_FILENAME, env=test_env, policy_kwargs=policy_kwargs)
    except Exception as e:
        print(f"Erreur lors du chargement du modèle : {e}. Assurez-vous que le fichier est valide.")
        test_env.close()
        exit()

    # 2. Exécuter la démonstration
    obs, info = test_env.reset()
    episode_count = 0
    
    print(f"\nDémarrage de la démonstration du modèle pour {DEMO_EPISODES} épisodes...")

    while episode_count < DEMO_EPISODES:
        total_reward = 0
        while True:
            # Prédire l'action
            action_array, _states = model.predict(obs, deterministic=True)
            action_scalar = action_array.item()
            
            # Exécuter l'action
            obs, reward, terminated, truncated, info = test_env.step(action_scalar)
            total_reward += reward 
            
            if terminated or truncated:
                print(f"Épisode {episode_count+1}/{DEMO_EPISODES} terminé. Récompense finale: {total_reward:.0f}")
                obs, info = test_env.reset()
                episode_count += 1
                break
            
    test_env.close()
    print("Démonstration terminée.")