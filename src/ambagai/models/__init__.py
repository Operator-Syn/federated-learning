"""The demand-level models and their parameters (M3, plan chapter 08).

``build.build_model`` builds the configured model (``mlp.py`` or ``lstm.py``) and ``params.py``
reads, writes, combines and counts its parameters. Nothing is imported here, because the config
layer uses ``params.py`` and must stay free of torch.
"""
