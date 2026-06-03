"""
RL 决策辅助系统 · 旗舰版
=========================
基于 Q-Learning 的可视化网格世界，目标是让玩家从起点抵达终点，
同时由 AI 提供策略建议与安全拦截。

核心特性
----
* 随机地图生成（BFS 可达性校验，三档难度）
* 平滑插值移动 + 玩家拖影 + 粒子特效
* 策略箭头 + 价值热图（V(s) = max_a Q(s,a)）双视角
* BFS 最短路径对照（评估 AI 收敛质量）
* AI 自动巡航 / 安全拦截两种辅助模式
* 训练奖励曲线、成功率、ε 探索率实时面板
* 鼠标悬停查看任意格子的 Q 值
* F1 帮助叠层
"""

import math
import random
import sys
from collections import deque

import numpy as np
import pygame

# ============================================================================
# 配置
# ============================================================================
GRID_SIZE = 10
CELL_SIZE = 56
MAP_W = GRID_SIZE * CELL_SIZE
PANEL_W = 420
WIDTH = MAP_W + PANEL_W
HEIGHT = MAP_W
FPS = 60

# 动作: 0=上, 1=下, 2=左, 3=右   (dx, dy) —— x 列，y 行
ACTIONS = [(0, -1), (0, 1), (-1, 0), (1, 0)]
ACTION_NAMES = ["上", "下", "左", "右"]
DIFFICULTIES = ["easy", "medium", "hard"]
DIFFICULTY_CN = {"easy": "简单", "medium": "中等", "hard": "困难"}

COLORS = {
    "bg":         (16, 20, 30),
    "panel":      (26, 32, 46),
    "panel_2":    (20, 26, 38),
    "panel_edge": (60, 70, 95),
    "grid_line":  (48, 56, 78),
    "player":     (88, 196, 255),
    "player_2":   (180, 230, 255),
    "trap":       (235, 78, 105),
    "trap_2":     (255, 130, 150),
    "goal":       (76, 217, 140),
    "goal_2":     (140, 240, 180),
    "text":       (228, 232, 244),
    "text_dim":   (160, 170, 195),
    "text_faint": (100, 110, 135),
    "accent":     (255, 188, 70),
    "accent2":    (180, 130, 255),
    "good":       (76, 217, 140),
    "bad":        (235, 78, 105),
    "warn":       (255, 110, 90),
}

# 热图渐变：低值 -> 高值（冷 -> 暖 -> 绿）
HEAT_STOPS = [
    (0.00, (40,  60, 110)),
    (0.35, (70, 140, 180)),
    (0.65, (240, 200,  80)),
    (1.00, (90, 220, 130)),
]


# ============================================================================
# 工具函数
# ============================================================================
def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_color(c1, c2, t):
    return (int(lerp(c1[0], c2[0], t)),
            int(lerp(c1[1], c2[1], t)),
            int(lerp(c1[2], c2[2], t)))


def ease_out_cubic(t):
    return 1 - (1 - t) ** 3


def heatmap_color(t):
    t = clamp(t, 0.0, 1.0)
    for i in range(len(HEAT_STOPS) - 1):
        a_t, a_c = HEAT_STOPS[i]
        b_t, b_c = HEAT_STOPS[i + 1]
        if a_t <= t <= b_t:
            local = (t - a_t) / max(1e-9, (b_t - a_t))
            return lerp_color(a_c, b_c, local)
    return HEAT_STOPS[-1][1]


def grid_to_pixel(x, y):
    return x * CELL_SIZE + CELL_SIZE // 2, y * CELL_SIZE + CELL_SIZE // 2


# ============================================================================
# 地图生成与路径
# ============================================================================
def bfs_reachable(start, goal, traps):
    seen = {start}
    q = deque([start])
    while q:
        x, y = q.popleft()
        if (x, y) == goal:
            return True
        for dx, dy in ACTIONS:
            nx, ny = x + dx, y + dy
            if (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE
                    and (nx, ny) not in traps and (nx, ny) not in seen):
                seen.add((nx, ny))
                q.append((nx, ny))
    return False


def shortest_path(start, goal, traps):
    parents = {start: None}
    q = deque([start])
    while q:
        cur = q.popleft()
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = parents[cur]
            return list(reversed(path))
        x, y = cur
        for dx, dy in ACTIONS:
            nx, ny = x + dx, y + dy
            if (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE
                    and (nx, ny) not in traps and (nx, ny) not in parents):
                parents[(nx, ny)] = cur
                q.append((nx, ny))
    return None


def generate_map(seed, difficulty):
    rng = random.Random(seed)
    start = (0, 0)
    goal = (GRID_SIZE - 1, GRID_SIZE - 1)
    density = {"easy": 0.12, "medium": 0.20, "hard": 0.28}[difficulty]
    trap_count = max(4, int(GRID_SIZE * GRID_SIZE * density))

    for _ in range(500):
        candidates = [(x, y) for x in range(GRID_SIZE) for y in range(GRID_SIZE)
                      if (x, y) not in (start, goal)]
        n = min(trap_count, len(candidates))
        traps = set(rng.sample(candidates, n))
        # 保证起点至少一个出口
        if (1, 0) in traps and (0, 1) in traps:
            continue
        if bfs_reachable(start, goal, traps):
            return start, goal, traps
    return start, goal, set()


# ============================================================================
# Q-Learning 智能体
# ============================================================================
class QAgent:
    def __init__(self):
        self.q = np.zeros((GRID_SIZE * GRID_SIZE, 4))
        self.alpha = 0.15
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.min_epsilon = 0.05
        self.episodes = 0
        self.reward_hist = deque(maxlen=200)
        self.success_hist = deque(maxlen=200)

    def reset(self):
        self.q[:] = 0
        self.epsilon = 1.0
        self.episodes = 0
        self.reward_hist.clear()
        self.success_hist.clear()

    def _s(self, x, y):
        return x * GRID_SIZE + y

    def best_action(self, x, y):
        return int(np.argmax(self.q[self._s(x, y)]))

    def value(self, x, y):
        return float(np.max(self.q[self._s(x, y)]))

    def is_trained_cell(self, x, y):
        return bool(np.any(self.q[self._s(x, y)] != 0))

    def train(self, n_episodes, start, goal, traps):
        max_steps = GRID_SIZE * GRID_SIZE * 4
        for _ in range(n_episodes):
            x, y = start
            ep_reward = 0
            success = False
            for _ in range(max_steps):
                s = self._s(x, y)
                if np.random.rand() < self.epsilon:
                    a = np.random.randint(4)
                else:
                    a = int(np.argmax(self.q[s]))
                dx, dy = ACTIONS[a]
                nx = clamp(x + dx, 0, GRID_SIZE - 1)
                ny = clamp(y + dy, 0, GRID_SIZE - 1)
                ns = self._s(nx, ny)

                reward = -1
                done = False
                if (nx, ny) == goal:
                    reward = 100
                    done = True
                    success = True
                elif (nx, ny) in traps:
                    reward = -100
                    done = True

                td_target = reward + self.gamma * float(np.max(self.q[ns]))
                self.q[s, a] += self.alpha * (td_target - self.q[s, a])

                x, y = nx, ny
                ep_reward += reward
                if done:
                    break

            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
            self.episodes += 1
            self.reward_hist.append(ep_reward)
            self.success_hist.append(1 if success else 0)


# ============================================================================
# 粒子系统
# ============================================================================
class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life", "color", "size")

    def __init__(self, x, y, vx, vy, life, color, size):
        self.x, self.y = x, y
        self.vx, self.vy = vx, vy
        self.life = life
        self.max_life = life
        self.color = color
        self.size = size

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        drag = 1 - clamp(1.4 * dt, 0, 1)
        self.vx *= drag
        self.vy *= drag
        self.life -= dt


class ParticleSystem:
    def __init__(self):
        self.parts = []

    def update(self, dt):
        for p in self.parts:
            p.update(dt)
        self.parts = [p for p in self.parts if p.life > 0]

    def draw(self, screen):
        for p in self.parts:
            a = p.life / p.max_life
            r = max(1, int(p.size * (0.4 + 0.6 * a)))
            surf = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
            pygame.draw.circle(surf, (*p.color, int(255 * a)), (r, r), r)
            screen.blit(surf, (p.x - r, p.y - r))

    def burst(self, x, y, color, count=24, spd=240, size=4):
        for _ in range(count):
            a = random.random() * math.tau
            s = spd * (0.3 + random.random() * 0.9)
            self.parts.append(Particle(
                x, y, math.cos(a) * s, math.sin(a) * s,
                0.6 + random.random() * 0.5, color, size + random.random() * 2
            ))

    def ring(self, x, y, color, count=28, spd=180, size=3):
        for i in range(count):
            a = i / count * math.tau
            self.parts.append(Particle(
                x, y, math.cos(a) * spd, math.sin(a) * spd,
                0.45 + random.random() * 0.2, color, size
            ))

    def trail(self, x, y, color, count=2):
        for _ in range(count):
            a = random.random() * math.tau
            s = 25 * random.random()
            self.parts.append(Particle(
                x, y, math.cos(a) * s, math.sin(a) * s,
                0.25 + random.random() * 0.25, color, 2 + random.random() * 2
            ))


# ============================================================================
# 主应用
# ============================================================================
class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("RL 决策辅助系统 · 旗舰版")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()

        font_name = "microsoftyahei,simhei,stsong,arial"
        self.f_xl = pygame.font.SysFont(font_name, 26, bold=True)
        self.f_l = pygame.font.SysFont(font_name, 20, bold=True)
        self.f_m = pygame.font.SysFont(font_name, 15)
        self.f_s = pygame.font.SysFont(font_name, 13)
        self.f_xs = pygame.font.SysFont(font_name, 11)

        self.agent = QAgent()
        self.particles = ParticleSystem()
        self.difficulty = "medium"
        self.seed = random.randint(0, 10 ** 9)
        self.start, self.goal, self.traps = generate_map(self.seed, self.difficulty)
        self.opt_path = shortest_path(self.start, self.goal, self.traps)

        # 显示开关
        self.show_arrows = False
        self.show_heatmap = False
        self.show_path = False
        self.assist_on = True
        self.auto_play = False
        self.show_help = False

        # 玩家状态
        self.px = self.py = 0
        self.render_px = self.render_py = 0.0
        self.anim_start_x = self.anim_start_y = 0.0
        self.target_px = self.target_py = 0.0
        self.move_anim_t = 1.0
        self.move_anim_dur = 0.12
        self.steps = 0
        self.game_over = False
        self.success = False
        self.trail = deque(maxlen=6)

        # 计数
        self.intercepts = 0
        self.deaths = 0
        self.wins = 0

        # 特效遮罩
        self.warning_alpha = 0
        self.success_alpha = 0
        self.fail_alpha = 0

        # 自动巡航定时
        self.auto_timer = 0.0
        self.AUTO_INTERVAL = 0.18

        # 时间
        self.time_t = 0.0
        self.event_log = deque(maxlen=4)

        self.reset_player()
        self.log("欢迎！按 T 训练 AI，按 F1 查看完整帮助。")

    # ------------------------------------------------------------------
    # 状态管理
    # ------------------------------------------------------------------
    def reset_player(self):
        self.px, self.py = self.start
        self.render_px = self.px * CELL_SIZE + CELL_SIZE / 2
        self.render_py = self.py * CELL_SIZE + CELL_SIZE / 2
        self.anim_start_x = self.render_px
        self.anim_start_y = self.render_py
        self.target_px = self.render_px
        self.target_py = self.render_py
        self.move_anim_t = 1.0
        self.steps = 0
        self.game_over = False
        self.success = False
        self.trail.clear()

    def new_map(self, seed=None):
        self.seed = seed if seed is not None else random.randint(0, 10 ** 9)
        self.start, self.goal, self.traps = generate_map(self.seed, self.difficulty)
        self.opt_path = shortest_path(self.start, self.goal, self.traps)
        self.agent.reset()
        self.reset_player()
        self.intercepts = self.deaths = self.wins = 0
        self.log(f"新地图：难度 {DIFFICULTY_CN[self.difficulty]}，种子 #{self.seed % 100000:05d}")

    def set_difficulty(self, d):
        if d == self.difficulty:
            return
        self.difficulty = d
        self.new_map()

    def log(self, msg):
        self.event_log.append(msg)

    # ------------------------------------------------------------------
    # 移动逻辑
    # ------------------------------------------------------------------
    def try_move(self, action):
        if self.game_over or self.move_anim_t < 1.0:
            return
        dx, dy = ACTIONS[action]
        nx = clamp(self.px + dx, 0, GRID_SIZE - 1)
        ny = clamp(self.py + dy, 0, GRID_SIZE - 1)
        if (nx, ny) == (self.px, self.py):
            return

        # 安全拦截
        if (nx, ny) in self.traps and self.assist_on and self.agent.episodes > 0:
            self.intercepts += 1
            self.warning_alpha = 220
            cx, cy = grid_to_pixel(nx, ny)
            self.particles.ring(cx, cy, COLORS["warn"], count=22, spd=140)
            self.log(f"AI 拦截：向{ACTION_NAMES[action]}会踩陷阱")
            return

        # 执行移动
        self.trail.append((self.render_px, self.render_py))
        self.px, self.py = nx, ny
        self.anim_start_x = self.render_px
        self.anim_start_y = self.render_py
        self.target_px = nx * CELL_SIZE + CELL_SIZE / 2
        self.target_py = ny * CELL_SIZE + CELL_SIZE / 2
        self.move_anim_t = 0.0
        self.steps += 1

        if (nx, ny) in self.traps:
            self.game_over = True
            self.success = False
            self.deaths += 1
            self.fail_alpha = 200
            cx, cy = grid_to_pixel(nx, ny)
            self.particles.burst(cx, cy, COLORS["trap"], count=36, spd=300, size=5)
            self.log(f"失败：在第 {self.steps} 步踩入陷阱")
        elif (nx, ny) == self.goal:
            self.game_over = True
            self.success = True
            self.wins += 1
            self.success_alpha = 200
            cx, cy = grid_to_pixel(nx, ny)
            self.particles.ring(cx, cy, COLORS["goal"], count=36, spd=240)
            self.particles.burst(cx, cy, COLORS["goal_2"], count=22, spd=200)
            opt = len(self.opt_path) - 1 if self.opt_path else self.steps
            self.log(f"成功！{self.steps} 步抵达 (最优 {opt} 步)")

    # ------------------------------------------------------------------
    # 帧更新
    # ------------------------------------------------------------------
    def update(self, dt):
        self.time_t += dt
        self.particles.update(dt)

        if self.move_anim_t < 1.0:
            self.move_anim_t = min(1.0, self.move_anim_t + dt / self.move_anim_dur)
            t = ease_out_cubic(self.move_anim_t)
            self.render_px = lerp(self.anim_start_x, self.target_px, t)
            self.render_py = lerp(self.anim_start_y, self.target_py, t)
            self.particles.trail(self.render_px, self.render_py, COLORS["player"], count=1)

        self.warning_alpha = max(0, self.warning_alpha - 600 * dt)
        self.success_alpha = max(0, self.success_alpha - 300 * dt)
        self.fail_alpha = max(0, self.fail_alpha - 300 * dt)

        # AI 自动巡航
        if self.auto_play and not self.game_over and self.agent.episodes > 0:
            if self.move_anim_t >= 1.0:
                self.auto_timer += dt
                if self.auto_timer >= self.AUTO_INTERVAL:
                    self.auto_timer = 0
                    self.try_move(self.agent.best_action(self.px, self.py))
        else:
            self.auto_timer = 0

    # ------------------------------------------------------------------
    # 渲染：地图层
    # ------------------------------------------------------------------
    def draw_heatmap(self):
        if not self.show_heatmap or self.agent.episodes == 0:
            return
        vals = []
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                if (x, y) in self.traps or (x, y) == self.goal:
                    continue
                if self.agent.is_trained_cell(x, y):
                    vals.append(self.agent.value(x, y))
        if not vals:
            return
        lo, hi = min(vals), max(vals)
        rng = max(1e-9, hi - lo)
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                if (x, y) in self.traps or (x, y) == self.goal:
                    continue
                if not self.agent.is_trained_cell(x, y):
                    continue
                t = (self.agent.value(x, y) - lo) / rng
                c = heatmap_color(t)
                rect = pygame.Rect(x * CELL_SIZE + 2, y * CELL_SIZE + 2,
                                   CELL_SIZE - 4, CELL_SIZE - 4)
                surf = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
                pygame.draw.rect(surf, (*c, 120), surf.get_rect(), border_radius=6)
                self.screen.blit(surf, rect.topleft)

    def draw_grid_lines(self):
        for i in range(GRID_SIZE + 1):
            pygame.draw.line(self.screen, COLORS["grid_line"],
                             (i * CELL_SIZE, 0), (i * CELL_SIZE, MAP_W), 1)
            pygame.draw.line(self.screen, COLORS["grid_line"],
                             (0, i * CELL_SIZE), (MAP_W, i * CELL_SIZE), 1)

    def draw_start_marker(self):
        sx, sy = self.start
        rect = pygame.Rect(sx * CELL_SIZE + 4, sy * CELL_SIZE + 4,
                           CELL_SIZE - 8, CELL_SIZE - 8)
        pygame.draw.rect(self.screen, (60, 80, 110), rect, 2, border_radius=6)
        label = self.f_xs.render("起", True, COLORS["text_dim"])
        self.screen.blit(label, (sx * CELL_SIZE + 6, sy * CELL_SIZE + 4))

    def draw_goal_and_traps(self):
        # 终点：脉冲光晕
        gx, gy = self.goal
        cx, cy = grid_to_pixel(gx, gy)
        pulse = 0.5 + 0.5 * math.sin(self.time_t * 2.5)
        for radius, alpha in [(CELL_SIZE // 2 + 8 + pulse * 6, 28),
                              (CELL_SIZE // 2 + 2 + pulse * 4, 48)]:
            s = pygame.Surface((CELL_SIZE * 2, CELL_SIZE * 2), pygame.SRCALPHA)
            pygame.draw.circle(s, (*COLORS["goal"], alpha),
                               (CELL_SIZE, CELL_SIZE), int(radius))
            self.screen.blit(s, (cx - CELL_SIZE, cy - CELL_SIZE))
        rect = pygame.Rect(gx * CELL_SIZE + 8, gy * CELL_SIZE + 8,
                           CELL_SIZE - 16, CELL_SIZE - 16)
        pygame.draw.rect(self.screen, COLORS["goal"], rect, border_radius=8)
        pygame.draw.rect(self.screen, COLORS["goal_2"], rect.inflate(-12, -12),
                         border_radius=6)
        flag = self.f_l.render("终", True, (20, 50, 35))
        self.screen.blit(flag, flag.get_rect(center=(cx, cy)))

        # 陷阱
        for tx, ty in self.traps:
            rect = pygame.Rect(tx * CELL_SIZE + 8, ty * CELL_SIZE + 8,
                               CELL_SIZE - 16, CELL_SIZE - 16)
            pygame.draw.rect(self.screen, COLORS["trap"], rect, border_radius=6)
            inner = rect.inflate(-10, -10)
            pygame.draw.rect(self.screen, COLORS["trap_2"], inner, border_radius=4)
            m = 6
            pygame.draw.line(self.screen, COLORS["bg"],
                             (rect.left + m, rect.top + m),
                             (rect.right - m, rect.bottom - m), 3)
            pygame.draw.line(self.screen, COLORS["bg"],
                             (rect.right - m, rect.top + m),
                             (rect.left + m, rect.bottom - m), 3)

    def draw_path_overlay(self):
        if not self.show_path or not self.opt_path:
            return
        pts = [grid_to_pixel(x, y) for (x, y) in self.opt_path]
        for i in range(len(pts) - 1):
            pygame.draw.line(self.screen, COLORS["accent2"], pts[i], pts[i + 1], 3)
        for p in pts:
            pygame.draw.circle(self.screen, COLORS["accent2"], p, 4)

    def draw_arrow(self, cx, cy, action, color, length=18, head=8, thick=3):
        dx, dy = ACTIONS[action]
        tail = (cx - dx * length * 0.5, cy - dy * length * 0.5)
        tip = (cx + dx * length, cy + dy * length)
        pygame.draw.line(self.screen, color, tail, tip, thick)
        perp = (-dy, dx)
        base_x = tip[0] - dx * head
        base_y = tip[1] - dy * head
        p1 = (base_x + perp[0] * head * 0.6, base_y + perp[1] * head * 0.6)
        p2 = (base_x - perp[0] * head * 0.6, base_y - perp[1] * head * 0.6)
        pygame.draw.polygon(self.screen, color, [tip, p1, p2])

    def draw_arrows(self):
        if not self.show_arrows or self.agent.episodes == 0:
            return
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                if (x, y) == self.goal or (x, y) in self.traps:
                    continue
                if not self.agent.is_trained_cell(x, y):
                    continue
                a = self.agent.best_action(x, y)
                cx, cy = grid_to_pixel(x, y)
                self.draw_arrow(cx, cy, a, COLORS["accent"])

    def draw_player(self):
        # 拖影
        if self.trail:
            n = len(self.trail)
            for i, (tx, ty) in enumerate(self.trail):
                alpha = int(150 * (i + 1) / n)
                r = CELL_SIZE // 5
                s = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
                pygame.draw.circle(s, (*COLORS["player"], alpha), (r, r), r)
                self.screen.blit(s, (tx - r, ty - r))

        cx, cy = int(self.render_px), int(self.render_py)
        # 呼吸光晕
        pulse = 0.6 + 0.4 * math.sin(self.time_t * 4)
        glow_r = int(CELL_SIZE // 2 * pulse)
        glow = pygame.Surface((CELL_SIZE * 2, CELL_SIZE * 2), pygame.SRCALPHA)
        pygame.draw.circle(glow, (*COLORS["player"], 55),
                           (CELL_SIZE, CELL_SIZE), glow_r)
        self.screen.blit(glow, (cx - CELL_SIZE, cy - CELL_SIZE))
        # 主体
        r = CELL_SIZE // 3
        pygame.draw.circle(self.screen, COLORS["player"], (cx, cy), r)
        pygame.draw.circle(self.screen, COLORS["player_2"], (cx, cy), r - 4)
        pygame.draw.circle(self.screen, COLORS["text"], (cx, cy), r, 2)

    def draw_screen_overlays(self):
        # 拦截红框
        if self.warning_alpha > 0:
            s = pygame.Surface((MAP_W, HEIGHT), pygame.SRCALPHA)
            pygame.draw.rect(s, (*COLORS["warn"], int(self.warning_alpha)),
                             s.get_rect(), 8)
            self.screen.blit(s, (0, 0))
        # 胜利淡绿
        if self.success_alpha > 0:
            s = pygame.Surface((MAP_W, HEIGHT), pygame.SRCALPHA)
            pygame.draw.rect(s, (*COLORS["goal"], int(self.success_alpha) // 4),
                             s.get_rect())
            self.screen.blit(s, (0, 0))
        # 失败淡红
        if self.fail_alpha > 0:
            s = pygame.Surface((MAP_W, HEIGHT), pygame.SRCALPHA)
            pygame.draw.rect(s, (*COLORS["trap"], int(self.fail_alpha) // 4),
                             s.get_rect())
            self.screen.blit(s, (0, 0))

    def draw_game_over(self):
        if not self.game_over:
            return
        msg = "任务完成 !" if self.success else "踩入陷阱"
        color = COLORS["goal"] if self.success else COLORS["trap"]
        txt = self.f_xl.render(msg, True, color)
        rect = txt.get_rect(center=(MAP_W // 2, MAP_W // 2 - 10))
        bg = rect.inflate(60, 40)
        s = pygame.Surface(bg.size, pygame.SRCALPHA)
        pygame.draw.rect(s, (0, 0, 0, 210), s.get_rect(), border_radius=10)
        pygame.draw.rect(s, color, s.get_rect(), 2, border_radius=10)
        self.screen.blit(s, bg.topleft)
        self.screen.blit(txt, rect)
        hint = self.f_s.render("[R] 重置玩家     [N] 新地图", True, COLORS["text_dim"])
        self.screen.blit(hint, hint.get_rect(center=(MAP_W // 2, MAP_W // 2 + 22)))

    # ------------------------------------------------------------------
    # 渲染：右侧控制面板
    # ------------------------------------------------------------------
    def draw_panel(self):
        pygame.draw.rect(self.screen, COLORS["panel"], (MAP_W, 0, PANEL_W, HEIGHT))
        pygame.draw.line(self.screen, COLORS["panel_edge"],
                         (MAP_W, 0), (MAP_W, HEIGHT), 2)

        x0 = MAP_W + 20
        y = 14

        title = self.f_xl.render("RL 决策辅助系统", True, COLORS["text"])
        self.screen.blit(title, (x0, y))
        y += 30

        mode = "AI 自动" if self.auto_play else "人类操作"
        sub = self.f_s.render(
            f"模式: {mode}   ·   难度: {DIFFICULTY_CN[self.difficulty]}   ·   种子 #{self.seed % 100000:05d}",
            True, COLORS["text_dim"])
        self.screen.blit(sub, (x0, y))
        y += 22

        pygame.draw.line(self.screen, COLORS["panel_edge"],
                         (x0, y), (x0 + PANEL_W - 40, y), 1)
        y += 10

        # 数据卡片
        self._stat_card(x0, y, 120, "训练轮次", str(self.agent.episodes), COLORS["accent"])
        self._stat_card(x0 + 128, y, 120, "玩家步数", str(self.steps), COLORS["player"])
        self._stat_card(x0 + 256, y, 120, "AI 拦截",
                        str(self.intercepts),
                        COLORS["bad"] if self.intercepts > 0 else COLORS["text_dim"])
        y += 60

        # 奖励曲线
        self._reward_chart(x0, y, PANEL_W - 40, 78)
        y += 86

        # ε 探索率
        self._epsilon_bar(x0, y, PANEL_W - 40)
        y += 26

        # 胜负统计
        wd = self.f_s.render(
            f"胜场 {self.wins}    失败 {self.deaths}    "
            f"最优 {(len(self.opt_path) - 1) if self.opt_path else '--'} 步",
            True, COLORS["text_dim"])
        self.screen.blit(wd, (x0, y))
        y += 22

        # 切换开关
        self._toggle(x0, y, "V", "策略箭头", self.show_arrows); y += 24
        self._toggle(x0, y, "H", "价值热图", self.show_heatmap); y += 24
        self._toggle(x0, y, "F", "最短路径", self.show_path); y += 24
        self._toggle(x0, y, "A", "安全拦截", self.assist_on); y += 24
        self._toggle(x0, y, "P", "AI 自动", self.auto_play); y += 26

        # 快捷键提示
        hints = [
            "[T] 训练 100 轮      [Shift+T] 训练 1000",
            "[R] 重置位置  [N] 新地图  [C] 清空 Q",
            "[1/2/3] 难度: 简单 / 中等 / 困难",
            "[↑↓←→] 移动   [F1] 帮助   [ESC] 退出",
        ]
        for h in hints:
            t = self.f_s.render(h, True, COLORS["text_faint"])
            self.screen.blit(t, (x0, y))
            y += 17

        y += 4
        pygame.draw.line(self.screen, COLORS["panel_edge"],
                         (x0, y), (x0 + PANEL_W - 40, y), 1)
        y += 6
        lab = self.f_s.render("事件日志", True, COLORS["text_dim"])
        self.screen.blit(lab, (x0, y))
        y += 16
        for msg in list(self.event_log):
            t = self.f_xs.render("· " + msg, True, COLORS["text_dim"])
            self.screen.blit(t, (x0, y))
            y += 15

    def _stat_card(self, x, y, w, label, value, color):
        rect = pygame.Rect(x, y, w, 52)
        pygame.draw.rect(self.screen, COLORS["panel_2"], rect, border_radius=8)
        v = self.f_l.render(value, True, color)
        self.screen.blit(v, (x + 12, y + 6))
        lab = self.f_xs.render(label, True, COLORS["text_dim"])
        self.screen.blit(lab, (x + 12, y + 34))

    def _toggle(self, x, y, key, label, on):
        chip = pygame.Rect(x, y, 22, 20)
        pygame.draw.rect(self.screen, COLORS["panel_2"], chip, border_radius=4)
        pygame.draw.rect(self.screen, COLORS["panel_edge"], chip, 1, border_radius=4)
        k = self.f_xs.render(key, True, COLORS["text"])
        self.screen.blit(k, k.get_rect(center=chip.center))
        txt = self.f_m.render(label, True, COLORS["text"])
        self.screen.blit(txt, (x + 30, y + 2))
        sw_x = x + 220
        sw = pygame.Rect(sw_x, y + 3, 36, 16)
        pygame.draw.rect(self.screen, COLORS["good"] if on else (60, 65, 85),
                         sw, border_radius=8)
        knob_x = sw_x + sw.w - 14 if on else sw_x + 2
        pygame.draw.circle(self.screen, COLORS["text"],
                           (knob_x + 6, y + 11), 7)

    def _reward_chart(self, x, y, w, h):
        rect = pygame.Rect(x, y, w, h)
        pygame.draw.rect(self.screen, COLORS["panel_2"], rect, border_radius=6)
        title = self.f_xs.render("最近 200 轮奖励", True, COLORS["text_dim"])
        self.screen.blit(title, (x + 8, y + 6))

        if len(self.agent.reward_hist) < 2:
            msg = self.f_xs.render("无数据 — 按 T 开始训练", True, COLORS["text_faint"])
            self.screen.blit(msg, (x + 8, y + h // 2 - 4))
            return

        data = list(self.agent.reward_hist)
        lo, hi = min(data), max(data)
        if hi == lo:
            hi = lo + 1
        cx, cy = x + 8, y + 22
        cw, ch = w - 16, h - 30

        if lo <= 0 <= hi:
            zy = cy + ch - int((0 - lo) / (hi - lo) * ch)
            pygame.draw.line(self.screen, COLORS["grid_line"],
                             (cx, zy), (cx + cw, zy), 1)

        pts = []
        for i, v in enumerate(data):
            px = cx + int(i / max(1, len(data) - 1) * cw)
            py = cy + ch - int((v - lo) / (hi - lo) * ch)
            pts.append((px, py))
        if len(pts) >= 2:
            pygame.draw.lines(self.screen, COLORS["player"], False, pts, 2)
        # 末点高亮
        pygame.draw.circle(self.screen, COLORS["player_2"], pts[-1], 3)

        sr = sum(self.agent.success_hist) / max(1, len(self.agent.success_hist)) * 100
        sr_color = COLORS["good"] if sr >= 50 else COLORS["accent"]
        sr_txt = self.f_xs.render(f"成功率 {sr:.0f}%", True, sr_color)
        self.screen.blit(sr_txt, (x + w - 80, y + 6))

    def _epsilon_bar(self, x, y, w):
        label = self.f_xs.render(f"ε = {self.agent.epsilon:.2f}", True, COLORS["text_dim"])
        self.screen.blit(label, (x, y + 2))
        bar = pygame.Rect(x + 80, y + 6, w - 80, 8)
        pygame.draw.rect(self.screen, COLORS["panel_2"], bar, border_radius=4)
        fill_w = int(bar.w * self.agent.epsilon)
        if fill_w > 0:
            pygame.draw.rect(self.screen, COLORS["accent2"],
                             (bar.x, bar.y, fill_w, bar.h), border_radius=4)

    # ------------------------------------------------------------------
    # 鼠标悬停 Q 值
    # ------------------------------------------------------------------
    def draw_hover(self):
        mx, my = pygame.mouse.get_pos()
        if mx >= MAP_W or my >= MAP_W:
            return
        gx, gy = mx // CELL_SIZE, my // CELL_SIZE
        if (gx, gy) in self.traps or (gx, gy) == self.goal:
            return
        if not self.agent.is_trained_cell(gx, gy):
            return

        q = self.agent.q[self.agent._s(gx, gy)]
        v = float(np.max(q))
        best_a = int(np.argmax(q))

        lines = [f"格子 ({gx},{gy})  V={v:+.2f}"]
        for i in range(4):
            mark = "★" if i == best_a else "  "
            lines.append(f"  {mark} {ACTION_NAMES[i]}: {q[i]:+7.2f}")

        w = 170
        h = len(lines) * 16 + 12
        tx = mx + 16
        ty = my + 16
        if tx + w > MAP_W:
            tx = mx - w - 8
        if ty + h > HEIGHT:
            ty = my - h - 8

        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(surf, (15, 18, 28, 235), surf.get_rect(), border_radius=6)
        pygame.draw.rect(surf, COLORS["panel_edge"], surf.get_rect(), 1, border_radius=6)
        self.screen.blit(surf, (tx, ty))
        for i, ln in enumerate(lines):
            col = COLORS["accent"] if i == 0 else COLORS["text_dim"]
            t = self.f_xs.render(ln, True, col)
            self.screen.blit(t, (tx + 8, ty + 6 + i * 16))

    # ------------------------------------------------------------------
    # 帮助叠层
    # ------------------------------------------------------------------
    def draw_help(self):
        s = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pygame.draw.rect(s, (0, 0, 0, 200), s.get_rect())
        self.screen.blit(s, (0, 0))

        box_w, box_h = 680, 480
        box = pygame.Rect((WIDTH - box_w) // 2, (HEIGHT - box_h) // 2, box_w, box_h)
        pygame.draw.rect(self.screen, COLORS["panel"], box, border_radius=12)
        pygame.draw.rect(self.screen, COLORS["panel_edge"], box, 2, border_radius=12)

        title = self.f_xl.render("操作帮助 · F1 关闭", True, COLORS["text"])
        self.screen.blit(title, (box.x + 24, box.y + 18))

        sections = [
            ("▎核心玩法", COLORS["accent"]),
            ("    用方向键控制蓝色小球，从左上角抵达右下角终点。", None),
            ("    红色方块是陷阱，踩到即失败。", None),
            ("", None),
            ("▎强化学习", COLORS["accent"]),
            ("    [T]            训练 AI 100 轮", None),
            ("    [Shift+T]      训练 AI 1000 轮", None),
            ("    [V]            显示/隐藏策略箭头 (橙色)", None),
            ("    [H]            显示/隐藏价值热图 V(s)", None),
            ("    [F]            显示/隐藏 BFS 最短路径 (紫色)", None),
            ("    鼠标悬停        查看该格子四个动作的 Q 值", None),
            ("", None),
            ("▎AI 辅助", COLORS["accent"]),
            ("    [A]            开关 “安全拦截” — 阻止踩陷阱", None),
            ("    [P]            开关 “AI 自动” — 沿策略自动行动", None),
            ("", None),
            ("▎地图与回合", COLORS["accent"]),
            ("    [N]            生成新随机地图", None),
            ("    [R]            重置玩家到起点", None),
            ("    [C]            清空 Q 表 (地图保留)", None),
            ("    [1] [2] [3]    切换难度: 简单 / 中等 / 困难", None),
            ("", None),
            ("    [ESC]          退出程序", None),
        ]
        ty = box.y + 60
        for text, color in sections:
            col = color if color else (COLORS["text"] if text.startswith("▎") else COLORS["text_dim"])
            t = self.f_s.render(text, True, col)
            self.screen.blit(t, (box.x + 28, ty))
            ty += 18

    # ------------------------------------------------------------------
    # 主绘制流程
    # ------------------------------------------------------------------
    def draw(self):
        self.screen.fill(COLORS["bg"])
        self.draw_heatmap()
        self.draw_grid_lines()
        self.draw_start_marker()
        self.draw_goal_and_traps()
        self.draw_path_overlay()
        self.draw_arrows()
        self.draw_player()
        self.particles.draw(self.screen)
        self.draw_screen_overlays()
        self.draw_game_over()
        self.draw_panel()
        self.draw_hover()
        if self.show_help:
            self.draw_help()
        pygame.display.flip()

    # ------------------------------------------------------------------
    # 键盘事件
    # ------------------------------------------------------------------
    def handle_keydown(self, event):
        if event.key == pygame.K_ESCAPE:
            pygame.quit()
            sys.exit()
        if event.key == pygame.K_F1:
            self.show_help = not self.show_help
            return
        if self.show_help:
            return

        mods = pygame.key.get_mods()
        shift = mods & pygame.KMOD_SHIFT

        if event.key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
            if self.auto_play:
                return
            mapping = {pygame.K_UP: 0, pygame.K_DOWN: 1,
                       pygame.K_LEFT: 2, pygame.K_RIGHT: 3}
            self.try_move(mapping[event.key])
        elif event.key == pygame.K_t:
            n = 1000 if shift else 100
            self.agent.train(n, self.start, self.goal, self.traps)
            self.log(f"训练 {n} 轮 → 累计 {self.agent.episodes} 轮")
        elif event.key == pygame.K_v:
            self.show_arrows = not self.show_arrows
        elif event.key == pygame.K_h:
            self.show_heatmap = not self.show_heatmap
        elif event.key == pygame.K_f:
            self.show_path = not self.show_path
        elif event.key == pygame.K_a:
            self.assist_on = not self.assist_on
            self.log(f"安全拦截: {'开启' if self.assist_on else '关闭'}")
        elif event.key == pygame.K_p:
            if self.agent.episodes == 0 and not self.auto_play:
                self.log("尚未训练，请先按 T 进行训练")
            self.auto_play = not self.auto_play
            self.log(f"AI 自动: {'开启' if self.auto_play else '关闭'}")
        elif event.key == pygame.K_r:
            self.reset_player()
            self.log("玩家位置已重置")
        elif event.key == pygame.K_n:
            self.new_map()
        elif event.key == pygame.K_c:
            self.agent.reset()
            self.log("Q 表已清空")
        elif event.key == pygame.K_1:
            self.set_difficulty("easy")
        elif event.key == pygame.K_2:
            self.set_difficulty("medium")
        elif event.key == pygame.K_3:
            self.set_difficulty("hard")

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def run(self):
        while True:
            dt = self.clock.tick(FPS) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                elif event.type == pygame.KEYDOWN:
                    self.handle_keydown(event)
            self.update(dt)
            self.draw()


if __name__ == "__main__":
    App().run()
