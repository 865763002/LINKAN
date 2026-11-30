from src.models.linkan import LINKAN


def build_model(cfg):
    from .factory import build_model as _build_model

    return _build_model(cfg)


__all__ = ["LINKAN", "build_model"]
