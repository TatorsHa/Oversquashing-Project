"""Tests for the main module."""

from oversquashing_project.main import main


def test_main(capsys) -> None:
    """Test main function."""
    main()
    captured = capsys.readouterr()
    assert "Welcome" in captured.out
