from .base_env import BaseEnv
from .local_repl import LocalREPL


def get_environment(env_type: str = "local", **kwargs) -> BaseEnv:
    """Factory function to get the appropriate environment."""
    if env_type == "local":
        return LocalREPL(**kwargs)
    else:
        raise ValueError(f"Unknown environment type: {env_type}. Supported: 'local'")
