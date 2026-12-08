"""Z-sight agent for SIMPLE's ``*MP-v0`` tasks (``eval <task> z_sight``): ``simple.baselines.psi0``
plus the trained video history, sent as a clip. See ``z_sight_decoupled_wbc.py`` for the design;
this file only pairs the same clip machinery with the motion-planning psi0 agent.

Install: copy both files of this directory to ``<SIMPLE>/src/simple/baselines/`` (the SIMPLE
package is installed editable); they import ``simple.*`` and are not importable from here.
Keep the two copies identical (``diff``) after editing either side."""

from simple.baselines.z_sight_decoupled_wbc import ZSightClipMixin
from simple.baselines.psi0 import Psi0Agent


class ZSightAgent(ZSightClipMixin, Psi0Agent):
    def __init__(self, robot, host: str, port: int, **kwargs):
        super().__init__(robot, host, port, **kwargs)
        self._init_clip(host, port)

    def get_action(self, observation, instruction=None, info=None, conditions=None, **kwargs):
        self._push_clip_frame(observation)
        return super().get_action(observation, instruction=instruction, info=info,
                                  conditions=conditions, **kwargs)

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self._reset_clip()
