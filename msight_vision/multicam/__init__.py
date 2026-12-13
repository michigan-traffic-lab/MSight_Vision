"""The multi-camera fuser of the fisheye pipeline.

  multicam_fuser.py  MultiCamFuser: keeps one set of objects for all cameras of a site; every upright view of every
                     camera is a sensor ("<camera>__<view>"); birth rules, a source sensor per object that switches
                     by resolution, covariance-weighted fusion of all sensors, learnt sensor-pair offsets
  local_frame.py     east / north metres on the tangent plane at a site origin

Both files are unmodified copies of the fusion release (``release/fusion``), whose README explains the algorithm and
every parameter; keep them in sync with the release instead of editing them here. The MSight wrapper is
``msight_vision.fuser_multicam.MultiCamFootprintFuser``.
"""
