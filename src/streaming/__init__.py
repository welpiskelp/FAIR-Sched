"""R11 streaming pipeline (P7): the P6 observation channel carried over Kafka.

See ``schema.py`` (records and topics), ``stage.py`` (fault stage),
``link.py`` (transports) and ``session.py`` (``StreamSession``).
Simulation, synthetic.
"""

from .link import KafkaLink, LinkError, LocalLink, ReplayLink, ensure_topics, ping_stage, read_run, stop_stage
from .schema import (BOOTSTRAP, LINE_TOPIC, OBSERVED_TOPIC, SCHEMA, SCHEMA_VERSION, SchemaError, decode, encode,
                     record, strip_wall, validate)
from .session import StreamSession
from .stage import StageCore

__all__ = ["BOOTSTRAP", "LINE_TOPIC", "OBSERVED_TOPIC", "SCHEMA", "SCHEMA_VERSION", "KafkaLink", "LinkError",
           "LocalLink", "ReplayLink", "SchemaError", "StageCore", "StreamSession", "decode", "encode",
           "ensure_topics", "ping_stage", "read_run", "record", "stop_stage", "strip_wall", "validate"]
