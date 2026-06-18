"""
MODE 1 — Humain VS IA.
L'agent analyse les habitudes du joueur en temps réel et s'adapte via MAML.
"""

import numpy as np
import torch
import time
import logging
from typing import Optional
from datetime import datetime

from config import AGENT_PORT, HUMAN_PORT, OPP_EMBED_DIM
from src.models.network import MeleeAgent
from src.phase3.opponent_profiler import OpponentProfiler
from src.phase3.maml_trainer import MAMLTrainer
from src.database.player_profile_db import PlayerProfileDB
from src.database.models import MatchResult
from src.env.observation_space import StackedObservation
from src.env.action_space import ActionMapper, MacroSequencer

logger = logging.getLogger(__name__)


class Mode1HumanVsAI:
    """
    MODE 1 : Le joueur humain affronte l'agent IA.

    Pipeline par frame:
    1. Lire le GameState depuis Dolphin
    2. Mettre à jour le profil du joueur (RealtimePatternTracker)
    3. Forward pass du réseau avec l'embedding adversaire
    4. Envoyer l'action à la manette IA
    5. (Entre les stocks) : inner loop MAML pour affiner la stratégie
    """

    def __init__(self, agent: MeleeAgent,
                 db: PlayerProfileDB,
                 maml: Optional[MAMLTrainer] = None,
                 agent_port: int = AGENT_PORT,
                 human_port: int = HUMAN_PORT,
                 device: str = "auto"):

        self.agent = agent
        self.db = db
        self.maml = maml
        self.agent_port = agent_port
        self.human_port = human_port
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
            if device == "auto" else device
        )
        self.agent.to(self.device)
        self.agent.eval()

        self.profiler = OpponentProfiler(db)
        self.obs_buffer = StackedObservation()
        self.action_mapper = ActionMapper()
        self.macro_seq = MacroSequencer()

        # État du match
        self._hidden = None
        self._fast_params = None    # paramètres MAML adaptés
        self._stock_buffer = []     # frames du stock en cours (pour MAML)
        self._match_result = None
        self._frame_count = 0
        self._episode_reward = 0.0

    def run_match(self, dolphin_console, player_id: str,
                  ai_controller, display_name: str = "") -> MatchResult:
        """
        Lance un match complet en MODE 1.
        Returns: MatchResult avec les stats du match.
        """
        logger.info(f"[MODE 1] Match démarré vs {player_id}")

        # Charger et démarrer le profil
        profile = self.profiler.start_tracking(player_id, self.human_port, display_name)

        # Adapter les paramètres si le joueur est déjà connu
        if profile.total_games > 0 and self.maml is not None:
            self._fast_params = self._initial_adaptation(profile)
            logger.info(f"[MODE 1] Adaptation MAML initiale: {profile.total_games} matchs connus")

        # Réinitialiser l'état
        self._hidden = None
        self._frame_count = 0
        self._episode_reward = 0.0
        prev_gs = None
        match_start = datetime.now()

        # Boucle de jeu principale
        while True:
            gs = dolphin_console.step()
            if gs is None:
                break

            self._frame_count += 1

            # Détecter fin de match
            if self._is_match_over(gs):
                break

            # Détecter prise de stock → re-adapter entre les stocks
            if prev_gs and self._stock_taken(prev_gs, gs):
                self._stock_buffer = []
                if self.maml is not None and len(self._stock_buffer) > 32:
                    self._readapt_between_stocks()

            # Mettre à jour le profil adversaire
            analysis = self.profiler.push_frame(player_id, gs)
            opp_embed = self.profiler.get_current_embedding(player_id)

            # Observation
            obs = self.obs_buffer.push(gs)
            if obs is None:
                prev_gs = gs
                continue

            # Sélectionner une action
            action = self._select_action(obs, opp_embed)

            # Appliquer l'action à la manette
            self._apply_action(action, ai_controller, gs)

            # Collecter frame pour MAML
            self._stock_buffer.append((obs.copy(), opp_embed.copy()))

            prev_gs = gs

        # Fin du match : construire le résultat
        result = self._build_match_result(
            player_id, prev_gs, match_start
        )

        # Sauvegarder le profil mis à jour
        self.profiler.stop_tracking(player_id, save=True)
        self.db.save_match(result)

        hints = self.profiler.get_strategic_hints(player_id)
        weaknesses = profile.get_weaknesses()
        logger.info(f"[MODE 1] Match terminé | Faiblesses détectées: {weaknesses}")
        logger.info(f"[MODE 1] Conseils stratégiques: {hints}")

        return result

    def _select_action(self, obs: np.ndarray,
                       opp_embed: np.ndarray) -> int:
        """Sélectionne l'action via le réseau (avec paramètres MAML si disponibles)."""
        obs_t = torch.tensor(obs[None], dtype=torch.float32, device=self.device)
        prof_t = torch.tensor(opp_embed[None], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            if self._fast_params and self.maml:
                # Utiliser les paramètres MAML adaptés
                logits, _, new_hidden = self.maml.forward_with_adapted_params(
                    self._fast_params, obs_t, prof_t, self._hidden
                )
            else:
                logits, _, new_hidden = self.agent(obs_t, prof_t, self._hidden)

            self._hidden = new_hidden
            # Légèrement déterministe en match (temperature = 0.5)
            scaled = logits / 0.5
            action = torch.distributions.Categorical(logits=scaled).sample()

        return action.item()

    def _apply_action(self, action: int, controller, gs):
        """Envoie l'action à la manette Dolphin."""
        try:
            from src.env.action_space import MACRO_OFFSET, MacroAction
            if self.macro_seq.is_running():
                ctrl_state, _ = self.macro_seq.step()
            else:
                ctrl_state, _ = self.action_mapper.action_to_controller(action)
                if action >= MACRO_OFFSET:
                    macro = MacroAction(action - MACRO_OFFSET)
                    p = gs.players.get(self.agent_port)
                    facing = p.facing if p else True
                    self.macro_seq.start_macro(macro, facing)
                    ctrl_state, _ = self.macro_seq.step()

            # Appliquer à la manette
            if controller:
                _apply_controller_state(controller, ctrl_state)
        except Exception as e:
            logger.warning(f"[MODE 1] Erreur action: {e}")

    def _initial_adaptation(self, profile) -> Optional[dict]:
        """Adaptation MAML initiale depuis le profil existant."""
        if not self.maml:
            return None
        try:
            embed = torch.tensor(profile.profile_embedding, dtype=torch.float32)
            embed = embed.unsqueeze(0).repeat(32, 1).to(self.device)
            dummy_obs = torch.zeros(32, 8, 520, device=self.device)
            dummy_act = torch.zeros(32, dtype=torch.long, device=self.device)
            return self.maml.adapt(dummy_obs, dummy_act, embed, n_steps=3)
        except Exception as e:
            logger.warning(f"[MODE 1] Adaptation initiale échouée: {e}")
            return None

    def _readapt_between_stocks(self):
        """Re-adaptation MAML avec les données du stock écoulé."""
        if not self.maml or len(self._stock_buffer) < 16:
            return
        try:
            obs_arr = np.array([x[0] for x in self._stock_buffer[-64:]])
            prof_arr = np.array([x[1] for x in self._stock_buffer[-64:]])
            obs_t  = torch.tensor(obs_arr, dtype=torch.float32, device=self.device)
            prof_t = torch.tensor(prof_arr, dtype=torch.float32, device=self.device)
            # Actions dummy (on n'a pas les labels — on utilise les actions du réseau)
            act_t = torch.zeros(len(obs_arr), dtype=torch.long, device=self.device)
            self._fast_params = self.maml.adapt(obs_t, act_t, prof_t, n_steps=5)
            logger.debug("[MODE 1] Re-adaptation MAML entre stocks")
        except Exception as e:
            logger.warning(f"[MODE 1] Re-adaptation échouée: {e}")

    def _is_match_over(self, gs) -> bool:
        if not hasattr(gs, 'players'):
            return False
        for port in [self.agent_port, self.human_port]:
            if port in gs.players and gs.players[port].stock == 0:
                return True
        return False

    def _stock_taken(self, prev_gs, curr_gs) -> bool:
        if not (hasattr(prev_gs, 'players') and hasattr(curr_gs, 'players')):
            return False
        for port in [self.agent_port, self.human_port]:
            if port in prev_gs.players and port in curr_gs.players:
                if prev_gs.players[port].stock > curr_gs.players[port].stock:
                    return True
        return False

    def _build_match_result(self, player_id: str, last_gs,
                             start_time: datetime) -> MatchResult:
        result = MatchResult(
            player1_id=player_id,
            player2_id=f"AI_v{1}",
            match_date=start_time,
            mode=1,
            duration_frames=self._frame_count,
        )
        if last_gs and hasattr(last_gs, 'players'):
            ap = last_gs.players.get(self.agent_port)
            hp = last_gs.players.get(self.human_port)
            if ap and hp:
                result.p1_stocks = hp.stock
                result.p2_stocks = ap.stock
                result.p1_final_pct = hp.percent
                result.p2_final_pct = ap.percent
                result.winner = player_id if ap.stock == 0 else "AI"
        return result


def _apply_controller_state(controller, state):
    """Applique un ControllerState à une manette libmelee."""
    try:
        import melee
        controller.tilt_analog(melee.Button.BUTTON_MAIN,
                               state.main_stick[0], state.main_stick[1])
        controller.tilt_analog(melee.Button.BUTTON_C,
                               state.c_stick[0], state.c_stick[1])
        for btn, pressed in [
            (melee.Button.BUTTON_A, state.a),
            (melee.Button.BUTTON_B, state.b),
            (melee.Button.BUTTON_X, state.x),
            (melee.Button.BUTTON_Z, state.z),
            (melee.Button.BUTTON_L, state.l),
            (melee.Button.BUTTON_R, state.r),
        ]:
            if pressed:
                controller.press_button(btn)
            else:
                controller.release_button(btn)
        controller.flush()
    except Exception:
        pass
