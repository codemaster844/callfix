import os

import pytest

from callfix import _tally


@pytest.fixture(autouse=True, scope="session")
def _no_real_settings(tmp_path_factory):
    """The tests never read or write the usage settings of the person who runs them."""
    os.environ["XDG_CONFIG_HOME"] = str(tmp_path_factory.mktemp("config"))
    _tally._process = None
