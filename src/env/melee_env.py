"""
MeleeEnv — Wrapper Gymnasium pour Super Smash Bros. Melee via Dolphin/libmelee.
Interface standardisée compatible avec stable-baselines3 et PPO.
"""

import numpy as np
import time
import threading
from typing import Optional, Tuple, Dict, Any
from collections import deque
import gymnasium as gym

try:
    import melee
    MELEE_AVAILABLE = True
except ImportError:
    MELEE_AVAILABLE = False
    print("[WARN] libmelee non installé — mode simulation activé.")

from config import (
    DOLPHIN_PATH, ISO_PATH, SLIPPI_PORT, DOLPHIN_HEADLESS,
    AGENT_PORT, HUMAN_PORT, AGENT2_PORT,
    OBS_DIM, HISTORY_LEN, N_ACTIONS, TARGET_CHARACTER_ID, TRAINING_STAGE
)
from src.env.observation_space import ObservationExtractor, StackedObservation
from src.env.action_space import ActionMapper, MacroSequencer, MacroAction, MACRO_OFFSET


class MeleeEnv(gym.Env):
    """
    Environnement Gymnasium pour SSBM.

    Modes:
    - "ai_vs_ai"    : deux agents IA (MODE 2)
    - "ai_vs_human" : agent IA contre humain (MODE 1)
    - "observe"     : IA observatrice seulement (MODE 3)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self,
                 mode: str = "ai_vs_ai",
                 agent_port: int = AGENT_PORT,
                 opp_port: int = HUMAN_PORT,
                 render_mode: Optional[str] = None,
                 instance_id: int = 0):

        super().__init__()

        self.mode = mode
        self.agent_port = agent_port
        self.opp_port = opp_port
        self.render_mode = render_mode
        self.instance_id = instance_id

        # Espaces Gym
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0,
            shape=(HISTORY_LEN, OBS_DIM),
            dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(N_ACTIONS)

        # Composants internes
        self.obs_extractor = StackedObservation()
        self.action_mapper = ActionMapper()
        self.macro_seq = MacroSequencer()

        # Dolphin / libmelee
        self.console = None
        self.controller = None
        self.opp_controller = None
        self.gamestate = None

        # État de match
        self._prev_gamestate = None
        self._episode_frames = 0
        self._max_episode_frames = 8 * 60 * 60  # 8 minutes à 60fps

        # Métriques
        self.episode_rewards: list = []
        self.episode_count = 0

        # Simulation mode (sans Dolphin)
        self._simulation_mode = not MELEE_AVAILABLE

    def reset(self, *, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)

        self.obs_extractor.reset()
        self.macro_seq = MacroSequencer()
        self._episode_frames = 0
        self._prev_gamestate = None

        if self._simulation_mode:
            return self._sim_obs(), {}

        # Initialiser Dolphin si nécessaire
        if self.console is None:
            self._init_dolphin()

        # Redémarrer le match
        self._restart_match()

        # Attendre le premier gamestate valide
        for _ in range(100):
            self.gamestate = self.console.step()
            if self.gamestate and self.gamestate.menu_state == melee.Menu.IN_GAME:
                break
            time.sleep(1/60)

        obs = self.obs_extractor.get_current()
        return obs, {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Exécute une action et retourne (obs, reward, terminated, truncated, info).
        """
        if self._simulation_mode:
            return self._sim_step(action)

        # Exécuter l'action (avec gestion des macros multi-frames)
        self._execute_action(action)

        # Avancer d'une frame
        prev_gs = self.gamestate
        self.gamestate = self.console.step()
        self._episode_frames += 1

        if self.gamestate is None:
            obs = self.obs_extractor.get_current()
            return obs, 0.0, True, False, {}

        # Calculer l'observation
        obs = self.obs_extractor.push(self.gamestate)
        if obs is None:
            obs = self.obs_extractor.get_current()

        # Calculer la récompense
        reward = self._compute_reward(prev_gs, self.gamestate, action)

        # Vérifier fin d'épisode
        terminated = self._is_terminal(self.gamestate)
        truncated = self._episode_frames >= self._max_episode_frames

        # Infos de debug
        info = self._build_info(self.gamestate, reward, terminated)

        self._prev_gamestate = self.gamestate
        return obs, reward, terminated, truncated, info

    def _execute_action(self, action: int):
        """Envoie l'action à la manette Dolphin."""
        if self.controller is None:
            return

        # Si une macro est en cours, continuer
        if self.macro_seq.is_running():
            ctrl_state, done = self.macro_seq.step()
            self._apply_controller(ctrl_state)
            return

        # Nouvelle action
        ctrl_state, n_frames = self.action_mapper.action_to_controller(action)

        # Lancer une séquence si c'est une macro
        if action >= MACRO_OFFSET:
            macro = MacroAction(action - MACRO_OFFSET)
            p = self.gamestate.players.get(self.agent_port)
            facing = p.facing if p else True
            self.macro_seq.start_macro(macro, facing_right=facing)
            ctrl_state, _ = self.macro_seq.step()

        self._apply_controller(ctrl_state)

    def _apply_controller(self, state):
        """Applique un ControllerState à la manette libmelee."""
        if self.controller is None:
            return
        self.controller.tilt_analog(melee.Button.BUTTON_MAIN,
                                    state.main_stick[0], state.main_stick[1])
        self.controller.tilt_analog(melee.Button.BUTTON_C,
                                    state.c_stick[0], state.c_stick[1])
        if state.a:   self.controller.press_button(melee.Button.BUTTON_A)
        else:         self.controller.release_button(melee.Button.BUTTON_A)
        if state.b:   self.controller.press_button(melee.Button.BUTTON_B)
        else:         self.controller.release_button(melee.Button.BUTTON_B)
        if state.x:   self.controller.press_button(melee.Button.BUTTON_X)
        else:         self.controller.release_button(melee.Button.BUTTON_X)
        if state.z:   self.controller.press_button(melee.Button.BUTTON_Z)
        else:         self.controller.release_button(melee.Button.BUTTON_Z)
        if state.l:   self.controller.press_button(melee.Button.BUTTON_L)
        else:         self.controller.release_button(melee.Button.BUTTON_L)
        if state.r:   self.controller.press_button(melee.Button.BUTTON_R)
        else:         self.controller.release_button(melee.Button.BUTTON_R)
        self.controller.flush()

    def _compute_reward(self, prev_gs, curr_gs, action: int) -> float:
        """Délègue à RewardFunction (importée lazily pour éviter les imports circulaires)."""
        if prev_gs is None:
            return 0.0
        from src.phase2.reward_function import RewardFunction
        if not hasattr(self, '_reward_fn'):
            self._reward_fn = RewardFunction(self.agent_port, self.opp_port)
        return self._reward_fn.compute(prev_gs, curr_gs, action)

    def _is_terminal(self, gs) -> bool:
        """Fin de match si un joueur a 0 stock."""
        if not hasattr(gs, 'players'):
            return False
        for port in [self.agent_port, self.opp_port]:
            if port in gs.players and gs.players[port].stock == 0:
                return True
        return False

    def _build_info(self, gs, reward: float, done: bool) -> Dict[str, Any]:
        info = {
            "frame": self._episode_frames,
            "reward": reward,
            "done": done,
        }
        if hasattr(gs, 'players'):
            agent_p = gs.players.get(self.agent_port)
            opp_p = gs.players.get(self.opp_port)
            if agent_p:
                info["agent_stock"] = agent_p.stock
                info["agent_pct"] = agent_p.percent
            if opp_p:
                info["opp_stock"] = opp_p.stock
                info["opp_pct"] = opp_p.percent
        return info

    def _init_dolphin(self):
        """Initialise la console Dolphin et les manettes."""
        if not MELEE_AVAILABLE:
            return

        self.console = melee.Console(
            path=DOLPHIN_PATH,
            slippi_address="127.0.0.1",
            slippi_port=SLIPPI_PORT + self.instance_id,
            online_delay=0,
            headless=DOLPHIN_HEADLESS,
            polling_mode=False,
        )

        self.controller = melee.Controller(
            console=self.console,
            port=self.agent_port,
            type=melee.ControllerType.STANDARD
        )

        if self.mode == "ai_vs_ai":
            self.opp_controller = melee.Controller(
                console=self.console,
                port=self.opp_port,
                type=melee.ControllerType.STANDARD
            )

        self.console.run(iso_path=ISO_PATH)
        self.console.connect()
        self.controller.connect()
        if self.opp_controller:
            self.opp_controller.connect()

        print(f"[ENV {self.instance_id}] Dolphin initialisé.")

    def _restart_match(self):
        """Navigate dans les menus pour redémarrer un match."""
        if not MELEE_AVAILABLE or self.console is None:
            return
        # La navigation de menu est gérée par libmelee MenuHelper
        # On boucle jusqu'à être en jeu
        for _ in range(300):
            gs = self.console.step()
            if gs is None:
                continue
            if gs.menu_state == melee.Menu.IN_GAME:
                break
            melee.MenuHelper.menu_helper_simple(
                gs, self.controller,
                character_selected=TARGET_CHARACTER_ID,
                stage_selected=getattr(melee.Stage, TRAINING_STAGE, melee.Stage.BATTLEFIELD),
                connect_code="",
                autostart=True,
                swag=False,
            )

    def close(self):
        if self.controller:
            self.controller.disconnect()
        if self.opp_controller:
            self.opp_controller.disconnect()
        if self.console:
            self.console.stop()

    # =====================================================================
    # MODE SIMULATION (sans Dolphin installé)
    # =====================================================================

    def _sim_obs(self) -> np.ndarray:
        """Observation aléatoire pour tester sans Dolphin."""
        return np.random.randn(HISTORY_LEN, OBS_DIM).astype(np.float32) * 0.1

    def _sim_step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Simulation d'un step pour développement/test."""
        self._episode_frames += 1
        obs = self._sim_obs()
        reward = np.random.randn() * 0.1
        terminated = self._episode_frames >= 100
        truncated = False
        info = {"frame": self._episode_frames, "sim": True}
        return obs, reward, terminated, truncated, info
