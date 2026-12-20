"""Configuration: schema + command-line binding."""
from .cli_args import add_config_args, config_from_args
from .schema import DATA_SOURCES, SCORE_METHODS, Config

__all__ = ["Config", "SCORE_METHODS", "DATA_SOURCES", "add_config_args", "config_from_args"]
