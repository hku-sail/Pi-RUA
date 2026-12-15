"""Thin CLI wrapper delegating to the typed EpisodeRunSpec runner."""

from __future__ import annotations

from pi_rua.interfaces.episode_entry import build_parser, load_episode_spec, main

__all__ = ["build_parser", "load_episode_spec", "main"]


if __name__ == "__main__":
    main()
