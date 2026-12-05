"""Errors shared by the engine and the server, kept in their own module.

``protocol.py`` and ``async_engine.py`` both raise ``InvalidRequestError``; a module of its
own means neither imports the other. It is re-exported by ``nanoserve.engine``.
"""

from __future__ import annotations


class InvalidRequestError(ValueError):
    """A request the client got wrong (HTTP 400), as opposed to a bug in the server (HTTP 500).

    It subclasses ``ValueError`` so code that already catches ``ValueError`` from
    ``SamplingParams`` and ``add_request`` keeps working, while the server maps only this type
    (and a Pydantic validation error) to a 400.
    """
