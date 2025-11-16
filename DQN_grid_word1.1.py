import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import DQN
import os

# Tenter d'importer Pygame.
try:
    import pygame
except ImportError:
    print("Avertissement: Pygame non trouvé. Le rendu visuel sera désactivé.")
    pygame = None

# --- CONFIGURATION UTILISATEUR POUR DQN (Modifiez ces valeurs) ---
MODEL_FILENAME = "dqn_grid_world_custom.zip"
TOTAL_TIMESTEPS = 100000 
LEARNING_RATE = 0.0005 
BUFFER_SIZE = 50000      # Taille du buffer de relecture pour DQN
LEARNING_STARTS = 1000   # Nombre d'étapes avant de commencer l'entraînement
BATCH_SIZE = 64          # Taille du mini-lot pour l'entraînement
TARGET_UPDATE_INTERVAL = 500 # Fréquence de mise à jour du réseau cible
DEMO_EPISODES = 100 
SHOULD_TRAIN = True


class SimpleGridEnv(gym.Env):
    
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

        self._target_location = np.array([size - 1, size - 1])
        # Position de l'obstacle, par exemple au milieu de la grille 5x5
        self._obstacle_location = np.array([2, 2]) 

        self._action_to_direction = {
            0: np.array([0, 1]),   # Droite (colonne +1)
            1: np.array([0, -1]),  # Gauche (colonne -1)
            2: np.array([-1, 0]),  # Haut (ligne -1)
            3: np.array([1, 0]),   # Bas (ligne +1)
        }
        
        self.render_mode = render_mode
        self.window = None
        self.clock = None
        if self.render_mode == "human" and pygame:
            pygame.init()
            # Mettre le titre de la fenêtre pour un meilleur aperçu
            pygame.display.set_caption("Grid World DQN Demo")
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
            self.clock = pygame.time.Clock()


    def _get_obs(self):
        # L'observation doit retourner un dictionnaire pour la MultiInputPolicy
        return {"agent": self._agent_location, "target": self._target_location}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Initialiser l'agent à une position valide aléatoire (pas la cible ni l'obstacle)
        while True:
            # Génère aléatoirement la position (ligne, colonne)
            self._agent_location = self.observation_space["agent"].sample()
            if not np.array_equal(self._agent_location, self._target_location) and \
               not np.array_equal(self._agent_location, self._obstacle_location):
                break

        observation = self._get_obs()
        
        if self.render_mode == "human" and pygame:
            self._render_frame()

        return observation, {}

    def step(self, action: int):
        direction = self._action_to_direction[action]
        # Calculer la position potentielle
        potential_location = self._agent_location + direction

        # Assurer que la nouvelle position reste dans les limites
        new_location = np.clip(potential_location, 0, self.size - 1)
        
        terminated = False
        reward = -1 # Pénalité de temps (step penalty)

        # 1. Collision avec l'Obstacle
        if np.array_equal(new_location, self._obstacle_location):
            reward = -20
            # L'agent ne bouge pas si l'action le mène sur l'obstacle
            pass 
        else:
            # Si pas d'obstacle, l'agent se déplace. 
            # Note: Si l'agent tente de sortir de la grille, il est clippé et reste sur le bord.
            self._agent_location = new_location

        # 2. Atteinte de la Cible
        if np.array_equal(self._agent_location, self._target_location):
            reward = 100
            terminated = True 

        observation = self._get_obs()
        
        if self.render_mode == "human" and pygame:
            self._render_frame()

        # truncated est False car nous n'utilisons pas de limite de temps (TimeLimit)
        return observation, reward, terminated, False, {} 

    # --- Code de rendu visuel (avec Pygame) ---
    def render(self):
        if self.render_mode == "human" and pygame:
            return self._render_frame()

    def _render_frame(self):
        if self.window is None:
            return

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((250, 250, 255)) # Fond bleu très clair
        pix_square_size = self.window_size / self.size

        # Dessiner la cible (Vert)
        target_center = (
            int((self._target_location[1] + 0.5) * pix_square_size),
            int((self._target_location[0] + 0.5) * pix_square_size),
        )
        pygame.draw.circle(canvas, (0, 180, 0), target_center, pix_square_size * 0.45) # Plus grand

        # Dessiner l'obstacle (Rouge - case pleine)
        obstacle_rect = pygame.Rect(
            self._obstacle_location[1] * pix_square_size,
            self._obstacle_location[0] * pix_square_size,
            pix_square_size,
            pix_square_size,
        )
        pygame.draw.rect(canvas, (200, 50, 50), obstacle_rect) # Rouge plus doux

        # Dessiner l'agent (Bleu)
        agent_center = (
            int((self._agent_location[1] + 0.5) * pix_square_size),
            int((self._agent_location[0] + 0.5) * pix_square_size),
        )
        pygame.draw.circle(canvas, (0, 100, 255), agent_center, pix_square_size / 3) # Bleu vibrant

        # Dessiner la grille
        for x in range(self.size + 1):
            line_color = (150, 150, 150) # Grille grise
            pygame.draw.line(
                canvas,
                line_color,
                (0, pix_square_size * x),
                (self.window_size, pix_square_size * x),
                width=1,
            )
            pygame.draw.line(
                canvas,
                line_color,
                (pix_square_size * x, 0),
                (pix_square_size * x, self.window_size),
                width=1,
            )

        self.window.blit(canvas, canvas.get_rect())
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None and pygame:
            pygame.quit()


# --- LOGIQUE PRINCIPALE : CHARGEMENT OU ENTRAÎNEMENT ---

if __name__ == "__main__":
    
    # Initialisation de l'environnement pour l'entraînement/le test
    env = SimpleGridEnv()
    
    # --- PHASE D'ENTRAÎNEMENT ---
    if SHOULD_TRAIN or not os.path.exists(MODEL_FILENAME):
        if os.path.exists(MODEL_FILENAME):
            print(f"Modèle '{MODEL_FILENAME}' existant. Entraînement forcé (SHOULD_TRAIN=True).")
        else:
            print(f"Le fichier de modèle '{MODEL_FILENAME}' n'existe pas. Démarrage de l'ENTRAÎNEMENT DQN.")

        # Initialisation du modèle DQN
        model = DQN(
            "MultiInputPolicy", 
            env, 
            verbose=1, 
            learning_rate=LEARNING_RATE,
            buffer_size=BUFFER_SIZE, 
            learning_starts=LEARNING_STARTS,
            batch_size=BATCH_SIZE,
            target_update_interval=TARGET_UPDATE_INTERVAL,
            tensorboard_log="./grid_dqn_log/"
        )

        print(f"Démarrage de l'entraînement DQN ({TOTAL_TIMESTEPS} timesteps)...")
        model.learn(total_timesteps=TOTAL_TIMESTEPS) 
        model.save(MODEL_FILENAME)
        print(f"Modèle DQN entraîné et sauvegardé sous {MODEL_FILENAME}.")
    else:
        print(f"SHOULD_TRAIN=False et modèle '{MODEL_FILENAME}' trouvé. Saut de l'étape d'entraînement.")
        
    # --- PHASE DE DÉMONSTRATION (TEST) ---
    
    # 1. Charger le modèle entraîné
    test_env = SimpleGridEnv(render_mode="human")
    try:
        model = DQN.load(MODEL_FILENAME, env=test_env)
    except Exception as e:
        print(f"Erreur lors du chargement du modèle : {e}. Assurez-vous que le fichier est valide.")
        test_env.close()
        exit()

    # 2. Exécuter la démonstration
    obs, info = test_env.reset()
    episode_count = 0
    
    print(f"\nDémarrage de la démonstration du modèle DQN pour {DEMO_EPISODES} épisodes...")

    while episode_count < DEMO_EPISODES:
        total_reward = 0
        while True:
            # Prédire l'action
            # DQN utilise `model.predict` de la même manière que PPO
            action_array, _states = model.predict(obs, deterministic=True)
            # Récupérer l'action scalaire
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