"""
Reward Function — Récompense Dense pour Melee.
Multi-composante pour guider le RL au-delà du simple win/loss.
"""

import numpy as np
from collections import deque
from typing import Optional
import logging

from config import REWARD_WEIGHTS, AGENT_PORT, HUMAN_PORT

logger = logging.getLogger(__name__)


class RewardFunction:
    """
    Calcule une récompense dense et multi-composante à chaque frame.

    Composantes:
    - Stocks (primaire)
    - Dégâts infligés / reçus
    - Contrôle du stage (neutral game)
    - Techniques avancées (L-cancel, edgeguard, tech-chase)
    - Pénalités anti-reward-hacking (stalling, répétition, camping)
    """

    def __init__(self, agent_port: int = AGENT_PORT,
                 opp_port: int = HUMAN_PORT,
                 weights: dict = None):
        self.agent_port = agent_port
        self.opp_port = opp_port
        self.W = weights or REWARD_WEIGHTS

        # Historiques pour détection de patterns négatifs
        self.action_history = deque(maxlen=30)
        self.pos_history = deque(maxlen=300)  # 5 secondes @ 60fps

        # État précédent pour détection d'événements
        self._prev_agent_pct = 0.0
        self._prev_opp_pct = 0.0
        self._prev_agent_stock = 4
        self._prev_opp_stock = 4
        self._combo_count = 0
        self._consecutive_dmg_frames = 0
        self._opp_aerial_frames = 0
        self._opp_just_landed = False

    def compute(self, prev_gs, curr_gs, action: int) -> float:
        """
        Calcule la récompense pour la transition (prev_gs → curr_gs, action).
        Returns: float (reward)
        """
        reward = 0.0

        ap = self.agent_port
        op = self.opp_port

        # Récupérer les joueurs des deux états
        if not (hasattr(prev_gs, 'players') and hasattr(curr_gs, 'players')):
            return 0.0

        prev_agent = prev_gs.players.get(ap)
        curr_agent = curr_gs.players.get(ap)
        prev_opp = prev_gs.players.get(op)
        curr_opp = curr_gs.players.get(op)

        if not all([prev_agent, curr_agent, prev_opp, curr_opp]):
            return 0.0

        # ================================================================
        # 1. STOCKS
        # ================================================================
        opp_stock_lost = prev_opp.stock - curr_opp.stock
        agent_stock_lost = prev_agent.stock - curr_agent.stock

        if opp_stock_lost > 0:
            reward += self.W["stock_diff"] * opp_stock_lost
            logger.debug(f"[R] Stock pris: +{self.W['stock_diff'] * opp_stock_lost:.2f}")
            self._combo_count = 0

        if agent_stock_lost > 0:
            reward += self.W["stock_lost"] * agent_stock_lost
            self._combo_count = 0

        # ================================================================
        # 2. DÉGÂTS
        # ================================================================
        dmg_dealt = max(0.0, curr_opp.percent - prev_opp.percent)
        dmg_taken = max(0.0, curr_agent.percent - prev_agent.percent)

        # Ignorer les resets de stock (% → 0)
        if curr_opp.percent < prev_opp.percent:
            dmg_dealt = 0.0
        if curr_agent.percent < prev_agent.percent:
            dmg_taken = 0.0

        reward += dmg_dealt * self.W["damage_dealt"]
        reward += dmg_taken * self.W["damage_taken"]

        # Bonus combo
        if dmg_dealt > 0:
            self._consecutive_dmg_frames += 1
            if self._consecutive_dmg_frames > 5:
                self._combo_count += 1
                reward += self.W["combo_extension"] * min(self._combo_count, 10)
        else:
            self._consecutive_dmg_frames = 0
            self._combo_count = 0

        # ================================================================
        # 3. CONTRÔLE DU STAGE (neutral game)
        # ================================================================
        stage_center = 0.0
        agent_x = curr_agent.position.x
        dist_center = abs(agent_x - stage_center)
        # Bonus si on occupe le centre (< 30 unités)
        if dist_center < 30.0:
            reward += self.W["stage_control"] * (1.0 - dist_center / 30.0)

        # Pénalité camping (trop souvent au bord)
        self.pos_history.append(agent_x)
        if len(self.pos_history) >= 300:
            avg_x = np.mean(list(self.pos_history))
            if abs(avg_x) > 80.0:  # toujours à > 80 unités du centre
                reward += self.W["camping_penalty"]

        # ================================================================
        # 4. L-CANCEL DETECTION
        # ================================================================
        lc_reward = self._detect_l_cancel(prev_agent, curr_agent, action)
        reward += lc_reward

        # ================================================================
        # 5. EDGEGUARD
        # ================================================================
        eg_reward = self._detect_edgeguard(prev_opp, curr_opp, curr_agent)
        reward += eg_reward

        # ================================================================
        # 6. TECH CHASE
        # ================================================================
        tc_reward = self._detect_tech_chase(prev_opp, curr_opp, dmg_dealt)
        reward += tc_reward

        # ================================================================
        # 7. WHIFF PUNISH
        # ================================================================
        wp_reward = self._detect_whiff_punish(prev_opp, curr_opp, dmg_dealt)
        reward += wp_reward

        # ================================================================
        # 8. SURVIE (bonus si survie à % élevé)
        # ================================================================
        if curr_agent.percent > 100 and agent_stock_lost == 0:
            reward += self.W["survival_bonus"]

        # ================================================================
        # 9. ANTI-STALLING
        # ================================================================
        # Pénalité si même position > 5 secondes
        if len(self.pos_history) == 300:
            pos_std = np.std(list(self.pos_history))
            if pos_std < 5.0:
                reward += self.W["stalling_penalty"]

        # ================================================================
        # 10. ANTI-RÉPÉTITION
        # ================================================================
        self.action_history.append(action)
        if len(self.action_history) >= 8:
            last_8 = list(self.action_history)[-8:]
            if len(set(last_8)) == 1:
                reward += self.W["repetition_penalty"]

        # ================================================================
        # 11. DANGER OFFSTAGE
        # ================================================================
        agent_off = self._is_offstage(curr_agent)
        opp_off = self._is_offstage(curr_opp)
        if agent_off and not opp_off:
            reward += self.W["offstage_danger"]

        # Mise à jour état précédent
        self._prev_agent_pct = curr_agent.percent
        self._prev_opp_pct = curr_opp.percent
        self._prev_agent_stock = curr_agent.stock
        self._prev_opp_stock = curr_opp.stock

        return float(np.clip(reward, -50.0, 50.0))

    def _detect_l_cancel(self, prev_p, curr_p, action: int) -> float:
        """
        Détecte si un L-cancel a été tenté et s'il a réussi.
        Un L-cancel réduit le landing lag d'une aerial de 50%.
        """
        # Détecter atterrissage depuis une aerial
        was_aerial = self._is_in_aerial(prev_p)
        just_landed = prev_p.on_ground == False and curr_p.on_ground == True

        if not (was_aerial and just_landed):
            return 0.0

        # Vérifier si le landing lag est réduit (action state de landing)
        prev_action = getattr(prev_p.action, 'value', 0)
        curr_action = getattr(curr_p.action, 'value', 0)

        # L-cancel réussi: landing lag court (states 291, 292...)
        # L-cancel manqué: landing lag normal
        if curr_action in {291, 292, 293}:  # LANDING_SPECIAL states
            return self.W["l_cancel_missed"]
        if was_aerial and action in {42, 43, 44}:  # boutons L/R pressés
            return self.W["l_cancel_success"]

        return 0.0

    def _detect_edgeguard(self, prev_opp, curr_opp, curr_agent) -> float:
        """Détecte un edgeguard converti (adversaire éliminé offstage)."""
        opp_just_died = prev_opp.stock > curr_opp.stock
        opp_was_off = self._is_offstage(prev_opp)
        agent_near_edge = abs(curr_agent.position.x) > 60.0

        if opp_just_died and opp_was_off and agent_near_edge:
            return self.W["edgeguard_success"]
        return 0.0

    def _detect_tech_chase(self, prev_opp, curr_opp, dmg_dealt: float) -> float:
        """Détecte un tech chase réussi (toucher l'adversaire après un tech)."""
        # L'adversaire était en tech animation
        opp_action = getattr(prev_opp.action, 'value', 0)
        was_teching = opp_action in {199, 200, 201}  # PASSIVE, PASSIVE_STAND_B, etc.

        if was_teching and dmg_dealt > 0:
            return self.W["tech_chase_hit"]
        return 0.0

    def _detect_whiff_punish(self, prev_opp, curr_opp, dmg_dealt: float) -> float:
        """
        Détecte un punish d'attaque manquée (whiff).
        L'adversaire était en animation d'attaque puis en lag.
        """
        opp_action = getattr(prev_opp.action, 'value', 0)
        was_attacking = opp_action in range(44, 80)  # ATTACK states
        opp_curr_action = getattr(curr_opp.action, 'value', 0)
        now_in_lag = opp_curr_action in range(50, 60)  # cooldown frames

        if was_attacking and now_in_lag and dmg_dealt > 3.0:
            return self.W["whiff_punish"]
        return 0.0

    def _is_offstage(self, player) -> bool:
        """Retourne True si le joueur est en dehors des bords du stage."""
        if not hasattr(player, 'position'):
            return False
        x = player.position.x
        y = player.position.y
        return abs(x) > 75.0 or y < -5.0

    def _is_in_aerial(self, player) -> bool:
        """Retourne True si le joueur est dans une aerial."""
        if not hasattr(player, 'action'):
            return False
        action = getattr(player.action, 'value', 0)
        return action in range(64, 80)  # ATTACK_AIR_* states

    def reset(self):
        """Réinitialise l'état interne entre les épisodes."""
        self.action_history.clear()
        self.pos_history.clear()
        self._combo_count = 0
        self._consecutive_dmg_frames = 0
