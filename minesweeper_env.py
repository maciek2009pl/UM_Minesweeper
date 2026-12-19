import random
import time
import tkinter as tk
from typing import Any, Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from minesweeper import (
    generateRandomBoard,
    makeGameboard,
    makeVisited,
    numberMineBoard,
    playerClicks,
)

DIFFICULTIES: dict[str, tuple[int, int, int]] = {
    "easy": (9, 9, 10),
    "medium": (14, 14, 30),
    "hard": (18, 18, 60),
}

#render
class MinesweeperTkRenderer:
    def __init__(
        self,
        rows: int,
        cols: int,
        title: str = "Minesweeper",
        reset_callback: Optional[Any] = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.reset_callback = reset_callback
        self.closed = False

        self.root = tk.Tk()
        self.root.title(title)
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.hud_var = tk.StringVar(value="Rozpoczecie treningu")
        self.hud_label = tk.Label(
            self.root,
            textvariable=self.hud_var,
            font=("Consolas", 10, "bold"),
            pady=6,
            padx=8,
        )
        self.hud_label.grid(row=0, column=0, columnspan=cols, sticky="ew")

        self.cells: list[list[tk.Button]] = []
        self._base_colors: list[list[str]] = []
        board_frame = tk.Frame(
            self.root,
            borderwidth=0,
            highlightthickness=0,
        )
        board_frame.grid(row=1, column=0, columnspan=cols)
        board_frame.grid_anchor("center")

        colors = ["#F0FFFF", "#C1CDCD"]
        start = 0
        for r in range(rows):
            row_cells: list[tk.Button] = []
            row_base: list[str] = []
            row_frame = tk.Frame(self.root, borderwidth=0, highlightthickness=0)
            row_frame.pack(in_=board_frame)
            for c in range(cols):
                cbg = colors[int(start)]
                button = tk.Button(
                    self.root,
                    text=" ",
                    width=4,
                    height=2,
                    font=("Consolas", 10),
                    borderwidth=1,
                    highlightthickness=0,
                    relief="raised",
                    bg=cbg,
                )
                button.pack(in_=row_frame, side="left", padx=0, pady=0)
                row_cells.append(button)
                row_base.append(cbg)
                start = not start
            self.cells.append(row_cells)
            self._base_colors.append(row_base)
            if cols % 2 == 0:
                colors = colors[::-1]

        if self.reset_callback is not None:
            new_board = tk.Button(self.root, text="New Board", command=self.reset_callback)
            new_board.grid(row=rows + 1, columnspan=cols, padx=10, pady=10)
        main_menu = tk.Button(self.root, text="Main Menu", command=self.close)
        main_menu.grid(row=rows + 3, columnspan=cols, padx=10, pady=5)

        self.update_idletasks_and_draw()

    def update_idletasks_and_draw(self) -> None:
        if self.closed:
            return
        try:
            self.root.update_idletasks()
            self.root.update()
        except tk.TclError:
            self.closed = True

    def render(
        self,
        board: list[list[str]],
        actual_board: list[list[str]],
        outcome: Optional[str],
        last_pos: Optional[tuple[int, int]],
        hud_text: str,
    ) -> None:
        if self.closed:
            return

        try:
            self.hud_var.set(hud_text)
            for r in range(self.rows):
                for c in range(self.cols):
                    cell = board[r][c]
                    actual = actual_board[r][c]
                    is_last = last_pos == (r, c)

                    if outcome == "Lost" and actual == "M":
                        text = "M"
                        bg = "red"
                        state = tk.DISABLED
                        relief = "sunken"
                    elif outcome == "Win" and actual == "M":
                        text = ""
                        bg = "#76EEC6"
                        state = tk.DISABLED
                        relief = "raised"
                    elif cell == "E":
                        text = " "
                        bg = self._base_colors[r][c]
                        state = tk.NORMAL
                        relief = "raised"
                    elif cell == "B":
                        text = " "
                        bg = "#FFE4B5" if is_last else "lightblue"
                        state = tk.DISABLED
                        relief = "sunken"
                    else:
                        text = cell
                        bg = "#FFE4B5" if is_last else "lightblue"
                        state = tk.DISABLED
                        relief = "sunken"

                    self.cells[r][c].config(
                        text=text,
                        bg=bg,
                        fg="red" if text == "F" else "black",
                        relief=relief,
                        state=state,
                        borderwidth=1,
                    )

            self.update_idletasks_and_draw()
        except tk.TclError:
            self.closed = True

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.root.destroy()
        except tk.TclError:
            pass

#board and clicking mechanics
class MinesweeperEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 20}

    def __init__(
        self,
        rows: int = 9,
        cols: int = 9,
        num_mines: Optional[int] = None,
        render_mode: Optional[str] = None,
        render_delay: float = 0.05,
        end_delay: float = 0.25,
        max_steps: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.rows = rows
        self.cols = cols
        if num_mines is None:
            matched = next(
                (mines for r, c, mines in DIFFICULTIES.values() if r == rows and c == cols),
                None,
            )
            self.num_mines: Optional[int] = matched
        else:
            self.num_mines = int(num_mines)
        self.render_mode = render_mode
        self.render_delay = max(0.0, float(render_delay))
        self.end_delay = max(0.0, float(end_delay))
        self.max_steps = max_steps if max_steps is not None else rows * cols * 2

        # 12 channels: [nieujawnione, blank/0, 1..8, na planszy, zakryte i sasiadujace z polem]
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(12, rows, cols),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(rows * cols)

        self.board: list[list[str]] = []
        self.actual_board: list[list[str]] = []
        self.vis: list[list[int]] = []
        self.mine_count: int = 0
        self.buttons_clear: set[int] = set()
        self.disabled_buttons: list[int] = []

        self.steps: int = 0
        self.consecutive_invalid: int = 0
        self.episode_reward: float = 0.0
        self.outcome: Optional[str] = None
        self.last_pos: Optional[tuple[int, int]] = None

        self._renderer: Optional[MinesweeperTkRenderer] = None
        self._hud_prefix: str = ""

    def set_hud_prefix(self, prefix: str) -> None:
        self._hud_prefix = prefix

    def _count_unrevealed(self) -> int:
        return sum(1 for row in self.board for cell in row if cell == "E")

    def _has_revealed_neighbor(self, row: int, col: int) -> bool:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    if self.board[nr][nc] != "E":
                        return True
        return False

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros((12, self.rows, self.cols), dtype=np.float32)
        for r in range(self.rows):
            for c in range(self.cols):
                cell = self.board[r][c]
                if cell == "E":
                    obs[0, r, c] = 1.0
                elif cell in ("B", "0"):
                    obs[1, r, c] = 1.0
                else:
                    idx = int(cell) + 1
                    if 2 <= idx <= 9:
                        obs[idx, r, c] = 1.0
        obs[10, :, :] = 1.0
        revealed = 1.0 - obs[0]
        padded = np.pad(revealed, 1, mode="constant", constant_values=0.0)
        neighbor_revealed = (
            padded[:-2, :-2]
            + padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            + padded[2:, :-2]
            + padded[2:, 1:-1]
            + padded[2:, 2:]
        )
        obs[11] = ((obs[0] > 0.5) & (neighbor_revealed > 0.0)).astype(np.float32)
        return obs

    def _get_info(self) -> dict[str, Any]:
        unrevealed = self._count_unrevealed()
        return {
            "outcome": self.outcome,
            "win": self.outcome == "Win",
            "steps": self.steps,
            "mines": self.mine_count,
            "revealed": self.rows * self.cols - unrevealed,
            "episode_reward": self.episode_reward,
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)

        raw_board = []
        mine_count = 0
        if self.num_mines is not None:
            raw_board, mine_count = generateRandomBoard(self.rows, self.cols, self.num_mines)
        else:
            for _ in range(100):
                raw_board, mine_count = generateRandomBoard(self.rows, self.cols)
                if 0 < mine_count < self.rows * self.cols:
                    break

        self.mine_count = mine_count
        self.actual_board = numberMineBoard(raw_board)
        self.board = makeGameboard(raw_board)
        self.vis = makeVisited(raw_board)
        self.buttons_clear = set()
        self.disabled_buttons = []

        self.steps = 0
        self.consecutive_invalid = 0
        self.episode_reward = 0.0
        self.outcome = None
        self.last_pos = None

        if self.render_mode == "human":
            self.render(terminal=False)

        return self._get_obs(), self._get_info()
    
#calculating rewards
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_int = int(action)
        row, col = divmod(action_int, self.cols)
        self.last_pos = (row, col)
        self.steps += 1

        terminated = False
        truncated = False

        if self.board[row][col] != "E":
            self.consecutive_invalid += 1
            reward = -0.5
            if self.consecutive_invalid >= 5 or self.steps >= self.max_steps:
                truncated = True
                reward -= 1.0
                self.outcome = "Truncated"
        else:
            self.consecutive_invalid = 0
            unrevealed_before = self._count_unrevealed()
            any_revealed_yet = unrevealed_before < self.rows * self.cols
            had_neighbor = self._has_revealed_neighbor(row, col)

            self.buttons_clear.clear()
            result = playerClicks(
                row,
                col,
                self.board,
                self.actual_board,
                self.vis,
                self.mine_count,
                None,
                self.buttons_clear,
                self.disabled_buttons,
            )
            self.buttons_clear.clear()

            if result == "Lost":
                #reward = -5.0
                reward = -2.0
                terminated = True
                self.outcome = "Lost"
            elif result == "Win":
                #reward = 10.0
                reward = 2.0
                terminated = True
                self.outcome = "Win"
            else:
                newly_revealed = max(0, unrevealed_before - self._count_unrevealed())
                total_safe = max(1, self.rows * self.cols - self.mine_count)
                base_reward = 0.05 if (not any_revealed_yet or had_neighbor) else -0.05
                reward = base_reward + 0.5 * (newly_revealed / total_safe)
                if self.steps >= self.max_steps:
                    truncated = True
                    reward = -1.0
                    self.outcome = "Truncated"

        self.episode_reward += reward

        if self.render_mode == "human":
            self.render(terminal=(terminated or truncated))

        return self._get_obs(), float(reward), terminated, truncated, self._get_info()

    def render(self, terminal: bool = False) -> None:
        if self.render_mode != "human":
            return

        if self._renderer is None:
            self._renderer = MinesweeperTkRenderer(
                self.rows,
                self.cols,
                reset_callback=self.reset,
            )

        if self._renderer.closed:
            return

        status = self.outcome if self.outcome is not None else "Playing"
        prefix = f"{self._hud_prefix} | " if self._hud_prefix else ""
        hud_text = (
            f"{prefix}Krok: {self.steps} | Miny: {self.mine_count} | "
            f"Nagroda: {self.episode_reward:+.2f} | Status: {status}"
        )
        self._renderer.render(
            board=self.board,
            actual_board=self.actual_board,
            outcome=self.outcome,
            last_pos=self.last_pos,
            hud_text=hud_text,
        )

        delay = self.end_delay if terminal else self.render_delay
        if delay > 0 and not self._renderer.closed:
            time.sleep(delay)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
