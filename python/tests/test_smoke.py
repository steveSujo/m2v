import pytest

from m2v_distill.__main__ import main


@pytest.mark.skip(reason="TDD: TASK-M0-002")
def test_distill_smoke() -> None:
    main()
