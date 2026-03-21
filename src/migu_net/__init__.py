"""Public MIGU-Net package for ECG denoising."""

__version__ = "0.1.0"
__all__ = ["InceptionMambaUNet", "__version__"]


def __getattr__(name: str):
    if name == "InceptionMambaUNet":
        from .model import InceptionMambaUNet

        return InceptionMambaUNet
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
