"""Compatibility entry point for walkedit.commands."""

from walkedit.commands import parse_command
from walkedit.edits import Command, CommandError, EditPlan

__all__ = ["Command", "CommandError", "EditPlan", "parse_command"]
