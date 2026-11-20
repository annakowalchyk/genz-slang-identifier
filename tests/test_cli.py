"""CLI parser smoke tests."""

from genz_slang.cli import build_parser


def test_status_command_parses() -> None:
    """Recognize the starter status subcommand."""
    assert build_parser().parse_args(["status"]).command == "status"
