"""Minimal subprocess episode entrypoint: `python -m pi_rua.run --episode-spec <path|->`."""

from pi_rua.interfaces.episode_entry import main

__all__ = ["main"]

if __name__ == "__main__":
    main()
