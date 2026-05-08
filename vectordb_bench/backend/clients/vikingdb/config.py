import json
from typing import Any

from pydantic import BaseModel, SecretStr, field_validator

from ..api import DBCaseConfig, DBConfig, MetricType


class VikingDBConfig(DBConfig):
    host: SecretStr
    project: str = "default"
    collection_name: str = "VDBBench"
    index_name: str = ""
    api_style: str = "auto"
    headers: str = ""
    request_timeout: float = 30.0
    ready_timeout: float = 3600.0
    optimize_wait_seconds: float = 0.0

    _extra_empty_skip = frozenset({"headers"})

    @field_validator("headers")
    @classmethod
    def validate_headers(cls, value: str) -> str:
        if value:
            json.loads(value)
        return value

    def to_dict(self) -> dict:
        return {
            "host": self.host.get_secret_value(),
            "project": self.project,
            "collection_name": self.collection_name,
            "index_name": self.index_name,
            "api_style": self.api_style,
            "headers": json.loads(self.headers) if self.headers else {},
            "request_timeout": self.request_timeout,
            "ready_timeout": self.ready_timeout,
            "optimize_wait_seconds": self.optimize_wait_seconds,
        }


class VikingDBIndexConfig(BaseModel, DBCaseConfig):
    metric_type: MetricType | None = None
    index_type: str = "flat"
    quant: str = "int8"
    scalar_index: list[str] | None = None

    def _distance(self) -> str:
        if self.metric_type == MetricType.L2:
            return "l2"
        if self.metric_type == MetricType.IP:
            return "ip"
        return "cosine"

    def index_param(self) -> dict[str, Any]:
        scalar_index = self.scalar_index or ["scalar_id", "label"]
        return {
            "IndexType": self.index_type,
            "Distance": self._distance(),
            "Quant": self.quant,
            "ScalarIndex": scalar_index,
        }

    def search_param(self) -> dict:
        return {}
