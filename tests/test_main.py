"""Tests for the main module."""

from main import main


def test_main(monkeypatch, capsys) -> None:
    """Test main function without downloading the dataset."""
    monkeypatch.setattr(
        "main.load_dataset",
        lambda: ([object(), object()], [object()], [object(), object(), object()]),
    )

    main()
    captured = capsys.readouterr()
    assert "Welcome to the Oversquashing Project!" in captured.out
    assert "ENZYMES dataset loaded successfully." in captured.out
    assert "Training graphs: 2" in captured.out
    assert "Validation graphs: 1" in captured.out
    assert "Test graphs: 3" in captured.out


