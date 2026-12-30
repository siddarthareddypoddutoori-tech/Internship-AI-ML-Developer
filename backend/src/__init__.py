"""Doubt Router package."""

__all__ = ["route", "route_with_details"]


def __getattr__(name: str):
    if name in __all__:
        from . import router

        return getattr(router, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

