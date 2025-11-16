import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
import os

# Tenter d'importer Pygame.
try:
    import pygame
except ImportError:
    print("Avertissement: Pygame non trouvé. Le rendu visuel sera désactivé.")
    pygame = None

# --- CONFIGURATION OPTIMISÉE POUR CONVERGENCE ---
MODEL_FILENAME = "dqn_grid_world_optimized.zip"
TOTAL_TIMESTEPS = 100000     # Suffisant avec les corrections
LEARNING_RATE = 0.0005       # Taux d'apprentissage stable
BUFFER_SIZE = 100000         # Buffer plus large pour diversité
LEARNING_STARTS = 5000       # Plus d'exploration initiale
BATCH_SIZE = 128             # Batch plus grand pour stabilité
TARGET_UPDATE_INTERVAL = 1000 # Mise à jour moins fréquente du réseau cible
GAMMA = 0.99                 # Discount factor pour récompenses futures
EXPLORATION_FRACTION = 0.3   # 30% du temps pour exploration
EXPLORATION_INITIAL = 1.0    # Commence avec exploration maximale
EXPLORATION_FINAL = 0.05     # Termine avec 5% d'exploration
TAU = 1.0                    # Soft update du réseau cible
DEMO_EPISODES = 20
SHOULD_TRAIN = False


class ProgressCallback(BaseCallback):
    """Callback pour afficher la progression de l'entraînement"""
    def __init__(self, check_freq=10000, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0
        self.current_episode_length = 0

    def _on_step(self):
        self.current_episode_reward += self.locals['rewards'][0]
        self.current_episode_length += 1
        
        if self.locals['dones'][0]:
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)
            self.current_episode_reward = 0
            self.current_episode_length = 0
            
            if len(self.episode_rewards) % 100 == 0:
                mean_reward = np.mean(self.episode_rewards[-100:])
                mean_length = np.mean(self.episode_lengths[-100:])
                print(f"\n[Épisode {len(self.episode_rewards)}] "
                      f"Récompense moyenne (100 derniers): {mean_reward:.2f}, "
                      f"Longueur moyenne: {mean_length:.1f}")
        
        return True


class SimpleGridEnv(gym.Env):
    
    metadata = {"render_modes": ["human"], "render_fps": 8}

    def __init__(self, render_mode=None, size=5, max_steps=100):
        self.size = size
        self.window_size = 512
        self.max_steps = max_steps
        self.current_step = 0
        
        # État: Position de l'agent et position de la cible (observation aplatie)
        # Utilisation de Box pour simplifier l'apprentissage
        self.observation_space = spaces.Box(
            low=0, 
            high=size - 1, 
            shape=(4,),  # [agent_x, agent_y, target_x, target_y]
            dtype=np.float32
        )
        
        # Actions: 0: Droite, 1: Gauche, 2: Haut, 3: Bas
        self.action_space = spaces.Discrete(4)

        self._target_location = np.array([0, 0]) 
        self._agent_location = np.array([0, 0])
        
        # Obstacles fixes
        self._obstacle_locations = [
            np.array([1, 1]),
            np.array([3, 3]),
        ]

        self._action_to_direction = {
            0: np.array([0, 1]),   # Droite
            1: np.array([0, -1]),  # Gauche
            2: np.array([-1, 0]),  # Haut
            3: np.array([1, 0]),   # Bas
        }
        
        self.render_mode = render_mode
        self.window = None
        self.clock = None
        if self.render_mode == "human" and pygame:
            pygame.init()
            pygame.display.set_caption("Grid World DQN - Goal Variable")
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
            self.clock = pygame.time.Clock()

    def _get_obs(self):
        """Retourne l'observation sous forme de vecteur aplati"""
        return np.concatenate([
            self._agent_location.astype(np.float32),
            self._target_location.astype(np.float32)
        ])

    def _manhattan_distance(self, pos1, pos2):
        """Calcule la distance de Manhattan entre deux positions"""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        obstacle_coords = [tuple(loc) for loc in self._obstacle_locations]
        
        # Position cible aléatoire (non sur obstacle)
        while True:
            new_target = np.array([
                self.np_random.integers(0, self.size),
                self.np_random.integers(0, self.size)
            ])
            if tuple(new_target) not in obstacle_coords:
                self._target_location = new_target
                break
                
        # Position agent aléatoire (différente de la cible et des obstacles)
        while True:
            self._agent_location = np.array([
                self.np_random.integers(0, self.size),
                self.np_random.integers(0, self.size)
            ])
            
            agent_coords = tuple(self._agent_location)
            target_coords = tuple(self._target_location)
            
            if agent_coords != target_coords and agent_coords not in obstacle_coords:
                break

        observation = self._get_obs()
        
        if self.render_mode == "human" and pygame:
            self._render_frame()

        return observation, {}

    def step(self, action: int):
        self.current_step += 1
        
        # Calculer la distance avant le mouvement
        distance_before = self._manhattan_distance(self._agent_location, self._target_location)
        
        direction = self._action_to_direction[action]
        potential_location = self._agent_location + direction
        new_location = np.clip(potential_location, 0, self.size - 1)
        
        terminated = False
        truncated = False
        
        # Vérifier collision avec obstacles
        is_colliding = any(np.array_equal(new_location, obs_loc) 
                          for obs_loc in self._obstacle_locations)

        if is_colliding:
            # Forte pénalité pour collision
            reward = -10.0
            # L'agent reste en place
        else:
            # L'agent se déplace
            self._agent_location = new_location
            
            # Calculer la distance après le mouvement
            distance_after = self._manhattan_distance(self._agent_location, self._target_location)
            
            # REWARD SHAPING: Récompense basée sur la progression
            if distance_after < distance_before:
                # Se rapproche de la cible
                reward = 1.0
            elif distance_after > distance_before:
                # S'éloigne de la cible
                reward = -0.5
            else:
                # Mouvement neutre (ex: contre un mur)
                reward = -0.3
        
        # Vérifier si l'agent atteint la cible
        if np.array_equal(self._agent_location, self._target_location):
            reward = 100.0  # Grande récompense pour succès
            terminated = True 
        
        # Limite de temps pour éviter les épisodes infinis
        if self.current_step >= self.max_steps:
            truncated = True
            reward -= 5.0  # Petite pénalité pour timeout

        observation = self._get_obs()
        
        if self.render_mode == "human" and pygame:
            self._render_frame()

        return observation, reward, terminated, truncated, {} 

    def render(self):
        if self.render_mode == "human" and pygame:
            return self._render_frame()

    def _render_frame(self):
        if self.window is None:
            return

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((250, 250, 255)) 
        pix_square_size = self.window_size / self.size

        # Dessiner la cible (Vert)
        target_center = (
            int((self._target_location[1] + 0.5) * pix_square_size),
            int((self._target_location[0] + 0.5) * pix_square_size),
        )
        pygame.draw.circle(canvas, (0, 200, 0), target_center, pix_square_size * 0.45) 

        # Dessiner les obstacles (Rouge)
        for obs_loc in self._obstacle_locations:
            obstacle_rect = pygame.Rect(
                obs_loc[1] * pix_square_size,
                obs_loc[0] * pix_square_size,
                pix_square_size,
                pix_square_size,
            )
            pygame.draw.rect(canvas, (220, 50, 50), obstacle_rect)

        # Dessiner l'agent (Bleu)
        agent_center = (
            int((self._agent_location[1] + 0.5) * pix_square_size),
            int((self._agent_location[0] + 0.5) * pix_square_size),
        )
        pygame.draw.circle(canvas, (0, 100, 255), agent_center, pix_square_size / 3) 

        # Dessiner la grille
        for x in range(self.size + 1):
            line_color = (150, 150, 150) 
            pygame.draw.line(canvas, line_color, (0, pix_square_size * x),
                           (self.window_size, pix_square_size * x), width=1)
            pygame.draw.line(canvas, line_color, (pix_square_size * x, 0),
                           (pix_square_size * x, self.window_size), width=1)

        # Afficher le numéro de step
        if pygame:
            font = pygame.font.Font(None, 36)
            text = font.render(f"Step: {self.current_step}", True, (0, 0, 0))
            canvas.blit(text, (10, 10))

        self.window.blit(canvas, canvas.get_rect())
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None and pygame:
            pygame.quit()


if __name__ == "__main__":
    
    env = SimpleGridEnv()
    
    # --- ENTRAÎNEMENT ---
    if SHOULD_TRAIN or not os.path.exists(MODEL_FILENAME):
        if os.path.exists(MODEL_FILENAME):
            print(f"Modèle existant. Ré-entraînement (SHOULD_TRAIN=True).")
        else:
            print(f"Pas de modèle trouvé. Démarrage de l'ENTRAÎNEMENT DQN OPTIMISÉ.")

        model = DQN(
            "MlpPolicy",  # Policy pour observations vectorielles
            env, 
            verbose=1, 
            learning_rate=LEARNING_RATE,
            buffer_size=BUFFER_SIZE, 
            learning_starts=LEARNING_STARTS,
            batch_size=BATCH_SIZE,
            tau=TAU,
            gamma=GAMMA,
            target_update_interval=TARGET_UPDATE_INTERVAL,
            exploration_fraction=EXPLORATION_FRACTION,
            exploration_initial_eps=EXPLORATION_INITIAL,
            exploration_final_eps=EXPLORATION_FINAL,
            tensorboard_log="./grid_dqn_optimized_log/"
        )

        print(f"\nEntraînement DQN ({TOTAL_TIMESTEPS} timesteps)...")
        print("Paramètres optimisés pour goal variable:")
        print(f"- Reward shaping activé (progression vers goal)")
        print(f"- Exploration: {EXPLORATION_INITIAL} -> {EXPLORATION_FINAL}")
        print(f"- Learning rate: {LEARNING_RATE}")
        print(f"- Gamma: {GAMMA}\n")
        
        callback = ProgressCallback()
        model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callback) 
        model.save(MODEL_FILENAME)
        print(f"\n✓ Modèle DQN entraîné et sauvegardé: {MODEL_FILENAME}")
    else:
        print(f"SHOULD_TRAIN=False. Chargement du modèle existant.")
        
    # --- DÉMONSTRATION ---
    test_env = SimpleGridEnv(render_mode="human")
    try:
        model = DQN.load(MODEL_FILENAME, env=test_env)
        print(f"\n✓ Modèle chargé: {MODEL_FILENAME}")
    except Exception as e:
        print(f"Erreur chargement: {e}")
        test_env.close()
        exit()

    obs, info = test_env.reset()
    episode_count = 0
    success_count = 0
    total_rewards = []
    
    print(f"\n{'='*60}")
    print(f"DÉMONSTRATION - {DEMO_EPISODES} épisodes")
    print(f"{'='*60}\n")

    while episode_count < DEMO_EPISODES:
        episode_reward = 0
        steps = 0
        
        while True:
            action, _states = model.predict(obs, deterministic=True)
            # Convertir l'action numpy array en entier
            action_scalar = int(action)
            obs, reward, terminated, truncated, info = test_env.step(action_scalar)
            episode_reward += reward
            steps += 1
            
            if terminated or truncated:
                total_rewards.append(episode_reward)
                if terminated and reward > 50:  # Succès
                    success_count += 1
                    status = "✓ SUCCÈS"
                else:
                    status = "✗ Échec"
                
                print(f"Épisode {episode_count+1:2d}/{DEMO_EPISODES} | "
                      f"Récompense: {episode_reward:6.1f} | "
                      f"Steps: {steps:3d} | {status}")
                
                obs, info = test_env.reset()
                episode_count += 1
                break
    
    test_env.close()
    
    # Statistiques finales
    print(f"\n{'='*60}")
    print(f"RÉSULTATS FINAUX")
    print(f"{'='*60}")
    print(f"Taux de succès: {success_count}/{DEMO_EPISODES} ({100*success_count/DEMO_EPISODES:.1f}%)")
    print(f"Récompense moyenne: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"Récompense min/max: {np.min(total_rewards):.1f} / {np.max(total_rewards):.1f}")
    print(f"{'='*60}\n")