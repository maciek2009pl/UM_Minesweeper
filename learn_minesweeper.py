import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch as th
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv

from minesweeper_env import DIFFICULTIES, MinesweeperEnv

DEFAULT_MODEL_DIR = Path("models")


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x: th.Tensor) -> th.Tensor:
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return self.relu(x + out)


class AvgMaxPoolCritic(nn.Module):
    def __init__(self, channels: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: th.Tensor) -> th.Tensor:
        avg_feat = self.avg_pool(features).flatten(start_dim=1)
        max_feat = self.max_pool(features).flatten(start_dim=1)
        return self.mlp(th.cat([avg_feat, max_feat], dim=1))


class MaskedMinesweeperPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        in_channels = self.observation_space.shape[0]
        self.spatial_net = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=5, padding=2),
            nn.ReLU(),
            ResidualConvBlock(128),
            ResidualConvBlock(128),
            ResidualConvBlock(128),
        )
        self.spatial_actor = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(128, 1, kernel_size=1),
        )
        self.spatial_critic = AvgMaxPoolCritic(128, hidden_dim=128)
        if self.ortho_init:
            self.spatial_net.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
            self.init_weights(self.spatial_actor[0], gain=np.sqrt(2))
            self.init_weights(self.spatial_actor[2], gain=0.01)
            self.spatial_critic.apply(lambda m: self.init_weights(m, gain=1.0))

        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _masked_distribution(self, spatial_features: th.Tensor, obs: th.Tensor):
        logits = self.spatial_actor(spatial_features).flatten(start_dim=1)
        valid_mask = obs[:, 0].reshape(obs.shape[0], -1) > 0.5
        has_any_valid = valid_mask.any(dim=1, keepdim=True)
        safe_mask = th.where(has_any_valid, valid_mask, th.ones_like(valid_mask))
        masked_logits = logits.masked_fill(~safe_mask, -1e8)
        return self.action_dist.proba_distribution(action_logits=masked_logits)

    def _features_and_values(self, obs: th.Tensor):
        obs = obs.float()
        features = self.spatial_net(obs)
        return obs, features, self.spatial_critic(features)

    def forward(self, obs: th.Tensor, deterministic: bool = False):
        obs_float, features, values = self._features_and_values(obs)
        distribution = self._masked_distribution(features, obs_float)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, values, log_prob

    def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor):
        obs_float, features, values = self._features_and_values(obs)
        distribution = self._masked_distribution(features, obs_float)
        log_prob = distribution.log_prob(actions)
        entropy = distribution.entropy()
        return values, log_prob, entropy

    def get_distribution(self, obs: th.Tensor):
        obs_float, features, _ = self._features_and_values(obs)
        return self._masked_distribution(features, obs_float)

    def predict_values(self, obs: th.Tensor) -> th.Tensor:
        spatial_features = self.spatial_net(obs.float())
        return self.spatial_critic(spatial_features)


class EpisodeLimitCallback(BaseCallback):
    def __init__(
        self,
        max_episodes: int,
        base_env: MinesweeperEnv,
        run_index: int = 1,
        total_runs: int = 1,
        log_interval_episodes: Optional[int] = None,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.max_episodes = max(1, int(max_episodes))
        self.base_env = base_env
        self.run_index = run_index
        self.total_runs = total_runs
        self.log_interval_episodes = (
            log_interval_episodes
            if log_interval_episodes is not None
            else max(1, self.max_episodes // 10)
        )

        self.episodes_done = 0
        self.wins = 0
        self.losses = 0
        self.truncated = 0
        self.episode_rewards: list[float] = []
        self.episode_steps: list[int] = []
        self._stop_at_updates: Optional[int] = None
        self._update_hud()

    def _update_hud(self) -> None:
        if self.base_env is None or self.base_env.render_mode != "human":
            return
        win_rate = (100.0 * self.wins / self.episodes_done) if self.episodes_done else 0.0
        self.base_env.set_hud_prefix(
            f"Gra {self.run_index}/{self.total_runs} | "
            f"Zestaw {min(self.episodes_done + 1, self.max_episodes)}/{self.max_episodes} | "
            f"Wygrane: {self.wins} ({win_rate:.1f}%)"
        )

    def _on_step(self) -> bool:
        if self._stop_at_updates is not None:
            if self.model._n_updates >= self._stop_at_updates:
                return False
            # Finish the current rollout so PPO runs self.train() before stopping.
            return True

        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])

        for done, info in zip(dones, infos):
            if not done:
                continue

            self.episodes_done += 1
            outcome = info.get("outcome")
            if outcome == "Win":
                self.wins += 1
            elif outcome == "Lost":
                self.losses += 1
            else:
                self.truncated += 1

            self.episode_rewards.append(float(info.get("episode_reward", 0.0)))
            self.episode_steps.append(int(info.get("steps", 0)))

            if self.verbose > 0 and (
                self.episodes_done % self.log_interval_episodes == 0
                or self.episodes_done == self.max_episodes
            ):
                recent_r = self.episode_rewards[-self.log_interval_episodes :]
                recent_s = self.episode_steps[-self.log_interval_episodes :]
                win_rate = 100.0 * self.wins / self.episodes_done
                print(
                    f"Zestaw: {self.run_index}/{self.total_runs} "
                    f"Gra: {self.episodes_done}/{self.max_episodes} | "
                    f"Wygrane: {self.wins} ({win_rate:.1f}%) | "
                    f"Avg Reward (1/10): {np.mean(recent_r):+.2f} | "
                    f"Steps: {np.mean(recent_s):.1f}"
                )

            if self.episodes_done >= self.max_episodes:
                self._stop_at_updates = self.model._n_updates + 1
                if self.base_env is not None:
                    self.base_env.render_mode = None
                break

            self._update_hud()

        return True

    def summary(self) -> dict[str, float]:
        total = max(1, self.episodes_done)
        return {
            "episodes": float(self.episodes_done),
            "wins": float(self.wins),
            "losses": float(self.losses),
            "truncated": float(self.truncated),
            "win_rate": 100.0 * self.wins / total,
            "avg_reward": float(np.mean(self.episode_rewards)) if self.episode_rewards else 0.0,
            "avg_steps": float(np.mean(self.episode_steps)) if self.episode_steps else 0.0,
        }


def resolve_game_params(
    difficulty: str = "easy",
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    mines: Optional[int] = None,
) -> tuple[int, int, Optional[int]]:
    if rows is not None and cols is not None:
        return int(rows), int(cols), int(mines) if mines is not None else None
    key = difficulty.strip().lower()
    if key not in DIFFICULTIES:
        valid = ", ".join(DIFFICULTIES.keys())
        raise ValueError(f"Unknown difficulty '{difficulty}'. Choose from: {valid}")
    board_rows, board_cols, default_mines = DIFFICULTIES[key]
    return board_rows, board_cols, int(mines) if mines is not None else default_mines


def resolve_dimensions(
    difficulty: str = "easy",
    rows: Optional[int] = None,
    cols: Optional[int] = None,
) -> tuple[int, int]:
    board_rows, board_cols, _ = resolve_game_params(difficulty, rows, cols)
    return board_rows, board_cols


def default_model_path(rows: int, cols: int) -> Path:
    DEFAULT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return DEFAULT_MODEL_DIR / f"minesweeper_ppo_{rows}x{cols}.zip"


def best_model_path_for(save_path: Path) -> Path:
    return save_path.with_name(f"{save_path.stem}_best{save_path.suffix}")


def _load_best_score(best_path: Path, meta_path: Path) -> tuple[float, float]:
    if best_path.exists() and meta_path.exists():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            return float(data["win_rate"]), float(data["avg_reward"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return -1.0, float("-inf")


def _save_best_score(meta_path: Path, run_idx: int, stats: dict[str, float]) -> None:
    payload = {
        "run": run_idx,
        "episodes": int(stats["episodes"]),
        "wins": int(stats["wins"]),
        "win_rate": float(stats["win_rate"]),
        "avg_reward": float(stats["avg_reward"]),
        "avg_steps": float(stats["avg_steps"]),
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _effective_ppo_batch(
    episodes: int,
    n_steps: int,
    batch_size: int,
    num_envs: int = 1,
) -> tuple[int, int]:
    eff_steps = min(n_steps, 64 if episodes <= 20 else 128 if episodes <= 60 else n_steps)
    total_rollout = eff_steps * max(1, num_envs)
    eff_batch = min(
        batch_size,
        32 if episodes <= 20 else 64 if episodes <= 60 else batch_size,
        total_rollout,
    )
    if total_rollout % eff_batch != 0:
        eff_batch = eff_steps
    return eff_steps, eff_batch

#add notes to a log
def _append_run_log(log_file: Path, run_idx: int, stats: dict[str, float]) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    line = (
        f"Zestaw: {run_idx} | "
        f"Liczba gier: {int(stats['episodes'])} | "
        f"Wygrane: {int(stats['wins'])} | "
        f"Avg Reward: {stats['avg_reward']:+.2f} | "
        f"Steps: {stats['avg_steps']:.1f}\n"
    )
    with log_file.open("a", encoding="utf-8") as f:
        f.write(line)


def train(
    episodes: int = 500,
    runs: int = 1,
    render: bool = False,
    difficulty: str = "easy",
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    mines: Optional[int] = None,
    render_delay: float = 0.05,
    end_delay: float = 0.25,
    fresh: bool = False,
    model_path: Optional[str] = None,
    log_path: Optional[str] = None,
    learning_rate: float = 1e-4,
    #learning_rate: float = 3e-5,
    n_steps: int = 128,
    batch_size: int = 128,
    num_envs: int = 4,
    gamma: float = 0.99,
    target_kl: Optional[float] = 0.02,
) -> tuple[PPO, list[dict[str, float]]]:
    board_rows, board_cols, board_mines = resolve_game_params(difficulty, rows, cols, mines)
    save_path = Path(model_path) if model_path else default_model_path(board_rows, board_cols)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_path = best_model_path_for(save_path)
    best_meta_path = best_path.with_suffix(".json")
    run_log_path = Path(log_path) if log_path else save_path.with_suffix(".txt")
    run_log_path.parent.mkdir(parents=True, exist_ok=True)

    episodes = max(1, int(episodes))
    runs = max(1, int(runs))
    eff_num_envs = 1 if render else max(1, int(num_envs))
    eff_n_steps, eff_batch_size = _effective_ppo_batch(episodes, n_steps, batch_size, eff_num_envs)

    run_summaries: list[dict[str, float]] = []
    model: Optional[PPO] = None
    best_score = (-1.0, float("-inf")) if fresh else _load_best_score(best_path, best_meta_path)

    mines_desc = f" ({board_mines} mines)" if board_mines is not None else ""
    print(
        f"Trening PPO na {board_rows}x{board_cols}{mines_desc} Minesweeper | "
        f"Gra: {runs} | Zestaw: {episodes} | Envs: {eff_num_envs} | Render: {render}"
    )
    print(f"Model : {save_path}")
    print(f"Najlepszy model : {best_path}")
    print(f"Log: {run_log_path}")

    for run_idx in range(1, runs + 1):
        print(f"\nPoczatek zestawu {run_idx}/{runs}")
        render_mode = "human" if render else None
        raw_envs: list[MinesweeperEnv] = []

        def _make_env():
            env = MinesweeperEnv(
                rows=board_rows,
                cols=board_cols,
                num_mines=board_mines,
                render_mode=render_mode,
                render_delay=render_delay,
                end_delay=end_delay,
            )
            raw_envs.append(env)
            return Monitor(env)

        vec_env = DummyVecEnv([_make_env for _ in range(eff_num_envs)])
        hud_env = raw_envs[0] if raw_envs else None

        try:
            load_existing = save_path.exists() and not (fresh and run_idx == 1)
            if model is None:
                if load_existing:
                    print(f"Ladowanie modelu z: {save_path}.")
                    model = PPO.load(
                        str(save_path),
                        env=vec_env,
                        learning_rate=learning_rate,
                        gamma=gamma,
                        target_kl=target_kl,
                    )
                else:
                    model = PPO(
                        MaskedMinesweeperPolicy,
                        vec_env,
                        learning_rate=learning_rate,
                        n_steps=eff_n_steps,
                        batch_size=eff_batch_size,
                        gamma=gamma,
                        #ent_coef=0.002,
                        ent_coef=0.005,
                        target_kl=target_kl,
                        verbose=0,
                    )
            else:
                model.set_env(vec_env)

            callback = EpisodeLimitCallback(
                max_episodes=episodes,
                base_env=hud_env,
                run_index=run_idx,
                total_runs=runs,
                verbose=1,
            )

            upper_timesteps = max(episodes * board_rows * board_cols * 2, eff_n_steps * eff_num_envs * 10)
            model.learn(
                total_timesteps=upper_timesteps,
                callback=callback,
                reset_num_timesteps=(run_idx == 1 and not load_existing),
            )

            model.save(str(save_path))
            stats = callback.summary()
            run_summaries.append(stats)
            _append_run_log(run_log_path, run_idx, stats)
            current_score = (stats["win_rate"], stats["avg_reward"])
            if current_score > best_score:
                best_score = current_score
                model.save(str(best_path))
                _save_best_score(best_meta_path, run_idx, stats)
                print(
                    f"Nowy najlepszy model! Win rate: {stats['win_rate']:.1f}% | "
                    f"Avg Reward: {stats['avg_reward']:+.2f} -> {best_path}"
                )
            print(
                f"Ukonczono zestaw {run_idx}/{runs} | "
                f"Gry: {int(stats['episodes'])} | "
                f"Wygtane: {int(stats['wins'])} ({stats['win_rate']:.1f}%) | "
                f"Avg Reward: {stats['avg_reward']:+.2f} | "
                f"Zapisano do {save_path} ---"
            )
        finally:
            vec_env.close()

    return model, run_summaries


def evaluate(
    episodes: int = 10,
    render: bool = True,
    difficulty: str = "easy",
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    mines: Optional[int] = None,
    render_delay: float = 0.25,
    end_delay: float = 0.8,
    model_path: Optional[str] = None,
    use_best: bool = False,
    deterministic: bool = True,
) -> dict[str, float]:
    board_rows, board_cols, board_mines = resolve_game_params(difficulty, rows, cols, mines)
    load_path = Path(model_path) if model_path else default_model_path(board_rows, board_cols)
    if use_best:
        load_path = best_model_path_for(load_path)
    if not load_path.exists():
        raise FileNotFoundError(
            f"nie znalezniono modelu w '{load_path}'. Tworzy nowy model"
        )

    env = MinesweeperEnv(
        rows=board_rows,
        cols=board_cols,
        num_mines=board_mines,
        render_mode="human" if render else None,
        render_delay=render_delay,
        end_delay=end_delay,
    )
    model = PPO.load(str(load_path), env=env)

    wins = 0
    rewards: list[float] = []
    steps_list: list[int] = []

    try:
        for ep in range(1, episodes + 1):
            win_rate = (100.0 * wins / (ep - 1)) if ep > 1 else 0.0
            env.set_hud_prefix(f"Eval | Ep {ep}/{episodes} | Wins: {wins} ({win_rate:.1f}%)")
            obs, info = env.reset()
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, _, terminated, truncated, info = env.step(int(action))
                done = terminated or truncated

            if info.get("win"):
                wins += 1
            rewards.append(float(info.get("episode_reward", 0.0)))
            steps_list.append(int(info.get("steps", 0)))
            print(
                f"Gra {ep}/{episodes} Wynik {info.get('outcome')} "
                f"Liczba krokow: {info.get('steps')} Laczna nagroda: {info.get('episode_reward', 0.0):+.2f}"
            )
    finally:
        env.close()

    summary = {
        "episodes": float(episodes),
        "wins": float(wins),
        "win_rate": 100.0 * wins / max(1, episodes),
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "avg_steps": float(np.mean(steps_list)) if steps_list else 0.0,
    }
    print(
        f"\nPodsumowanie: {wins}/{episodes} winrate ({summary['win_rate']:.1f}%) | "
        f"Srednia nagroda: {summary['avg_reward']:+.2f} | Srednie kroki: {summary['avg_steps']:.1f}"
    )
    return summary


def _prompt_int(prompt: str, default: int, minimum: int = 1) -> int:
    while True:
        raw = input(f"{prompt} (default: {default}): ").strip()
        if not raw:
            return default
        try:
            val = int(raw)
            if val >= minimum:
                return val
            print(f"Podaj liczbe >= {minimum}.")
        except ValueError:
            print("Podaj poprawna liczbe.")


def _prompt_bool(prompt: str, default: bool = False) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        raw = input(f"{prompt} [{hint}]: ").strip().lower()
        if not raw:
            return default
        if raw in ("y", "yes", "true", "1"):
            return True
        if raw in ("n", "no", "false", "0"):
            return False
        print("'y' or 'n'.")


def _interactive_main() -> None:
    print("Minesweeper Trainer PPO")
    diff_raw = input(
        "Poziom trudnosci [easy (9x9, 10 min) / medium (14x14, 30 min) / hard (18x18, 60 min)] (default: easy):"
    ).strip().lower()
    difficulty = diff_raw if diff_raw in DIFFICULTIES else "easy"

    runs = _prompt_int("Ile zestawow chcesz uruchomic?", default=1, minimum=1)
    episodes = _prompt_int("Ile gier ma byc w jednym zestawie?", default=500, minimum=1)
    render = _prompt_bool("Render grafiki w trakcie gry?", default=False)
    render_delay = 0.05
    if render:
        delay_raw = input("Delay renderu (default: 0.05): ").strip()
        if delay_raw:
            try:
                render_delay = max(0.0, float(delay_raw))
            except ValueError:
                render_delay = 0.05

    fresh = _prompt_bool("Czy zaczac model na nowo (nadpisz stary model)?", default=False)

    train(
        episodes=episodes,
        runs=runs,
        render=render,
        difficulty=difficulty,
        render_delay=render_delay,
        fresh=fresh,
    )

    if _prompt_bool("Wlaczyc 10 gier po treningu?", default=False):
        evaluate(episodes=10, render=True, difficulty=difficulty, use_best=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Trening i ewaluacja treningu."
    )
    parser.add_argument(
        "--difficulty",
        choices=list(DIFFICULTIES.keys()),
        default="easy",
    )
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--cols", type=int, default=None)
    parser.add_argument("--mines", type=int, default=None)
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=500,
    )
    render_group = parser.add_mutually_exclusive_group()
    render_group.add_argument("--render", action="store_true")
    render_group.add_argument("--no-render", action="store_true")
    parser.add_argument(
        "--render-delay",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--end-delay",
        type=float,
        default=0.25,
    )
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--log-path", type=str, default=None)
    parser.add_argument("--best", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    return parser


if __name__ == "__main__":
    if len(sys.argv) == 1:
        _interactive_main()
    else:
        args = build_arg_parser().parse_args()
        if args.interactive:
            _interactive_main()
        elif args.eval:
            evaluate(
                episodes=args.episodes,
                render=not args.no_render,
                difficulty=args.difficulty,
                rows=args.rows,
                cols=args.cols,
                mines=args.mines,
                render_delay=args.render_delay if args.render_delay != 0.05 else 0.25,
                end_delay=max(args.end_delay, 0.5),
                model_path=args.model_path,
                use_best=args.best,
            )
        else:
            train(
                episodes=args.episodes,
                runs=args.runs,
                render=args.render and not args.no_render,
                difficulty=args.difficulty,
                rows=args.rows,
                cols=args.cols,
                mines=args.mines,
                render_delay=args.render_delay,
                end_delay=args.end_delay,
                fresh=args.fresh,
                model_path=args.model_path,
                log_path=args.log_path,
                num_envs=args.envs,
            )
