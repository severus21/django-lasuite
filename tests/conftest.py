"""Fixtures for the test suite."""

import django
import pytest
from django.core.cache import cache as django_cache
from django.core.files.storage.memory import InMemoryFileNode
from packaging.version import parse


@pytest.fixture(autouse=True)
def _clear_django_cache():
    """
    Wipe the Django default cache between tests.

    Required since R4.a (introspection result caching) and R4.b (jti replay
    cache) hit the global LocMemCache backend in tests. Without this fixture,
    a cached introspection from one test would leak into another and either
    short-circuit the mocked HTTP response (false PASS) or mask an expected
    error path (false FAIL — e.g. inactive-user tests serving a stale
    "active": True payload).
    """
    django_cache.clear()
    yield
    django_cache.clear()


@pytest.fixture(autouse=True)
def patch_inmemoryfilenode():
    """
    Monkeypatch InMemoryFileNode to add 'name' property for Django < 5.2 .

    In Django 5.2+, InMemoryFileNode has a 'name' attribute, but in earlier versions
    it's missing, causing AttributeError in tests.

    As it should only be used for testing, we patch it in tests.
    """
    if parse(django.__version__) < parse("5.2"):
        # Only apply the patch for Django versions before 5.2
        original_init = InMemoryFileNode.__init__

        def patched_init(self, *args, name=None, **kwargs):
            original_init(self, *args, **kwargs)
            # Add name attribute based on path
            self.name = name

        InMemoryFileNode.__init__ = patched_init

        # Restore original method after tests
        yield
        InMemoryFileNode.__init__ = original_init
    else:
        # No need to patch for Django 5.2+
        yield
