"""Enable the same lens finish on historical offline comparisons."""
from contextlib import contextmanager
from unittest.mock import patch

from tryon.portrait_finish import front_finish, structure, transmission


@contextmanager
def photographic_preview():
    """Wrap only this offline run, with verification after compositing."""
    with patch("tryon.render._tinted_glass", transmission):
        yield
