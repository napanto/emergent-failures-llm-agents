"""Record-and-replay of model calls.

Every backend implements :class:`ChatModel`. :class:`CachedModel` wraps one
and stores each answer under a content hash of model, prompt and parameters:
a first run populates the cache, later runs replay it, which makes
experiments deterministic and repeatable without new model requests. The
:class:`ScriptedModel` backend answers from a policy function and needs no
model at all; :class:`OpenAICompatibleModel` talks to any endpoint that
speaks the chat-completions protocol. :class:`Scheduler` records the
interleaving of concurrent agents at the seams and replays it, so that a
run is deterministic given its seed, the cache and its own trace.
"""

from emersight.replay.cache import Cache, CachedModel, CacheMissError, Entry
from emersight.replay.http import ModelCallError, OpenAICompatibleModel
from emersight.replay.messages import Completion, Message, Params, Request, Usage
from emersight.replay.model import ChatModel, ScriptedModel
from emersight.replay.schedule import Admission, ScheduleDivergenceError, Scheduler, schedule_of

__all__ = [
    "Admission",
    "Cache",
    "CacheMissError",
    "CachedModel",
    "ChatModel",
    "Completion",
    "Entry",
    "Message",
    "ModelCallError",
    "OpenAICompatibleModel",
    "Params",
    "Request",
    "ScheduleDivergenceError",
    "Scheduler",
    "ScriptedModel",
    "Usage",
    "schedule_of",
]
