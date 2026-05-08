import logging
import time
from collections.abc import Iterable
from contextlib import contextmanager
from typing import Any

import requests

from vectordb_bench.backend.filter import Filter, FilterOp

from ..api import VectorDB
from .config import VikingDBIndexConfig

log = logging.getLogger(__name__)


class VikingDB(VectorDB):
    supported_filter_types: list[FilterOp] = [
        FilterOp.NonFilter,
        FilterOp.NumGE,
        FilterOp.StrEqual,
    ]

    def __init__(
        self,
        dim: int,
        db_config: dict,
        db_case_config: VikingDBIndexConfig,
        collection_name: str = "VDBBench",
        drop_old: bool = False,
        name: str = "VikingDB",
        with_scalar_labels: bool = False,
        **kwargs,
    ):
        self.name = name
        self.dim = dim
        self.db_config = db_config
        self.case_config = db_case_config
        self.collection_name = collection_name or db_config.get("collection_name", "VDBBench")
        self.project = db_config.get("project", "default")
        self.index_name = db_config.get("index_name") or f"{self.collection_name}_idx"
        self.host = db_config["host"].rstrip("/")
        self.headers = db_config.get("headers") or {}
        self.request_timeout = db_config.get("request_timeout", 30.0)
        self.ready_timeout = db_config.get("ready_timeout", 3600.0)
        self.optimize_wait_seconds = db_config.get("optimize_wait_seconds", 0.0)
        self.api_style = db_config.get("api_style", "auto")
        self.with_scalar_labels = with_scalar_labels
        self.client: requests.Session | None = None

        self._primary_field = "id"
        self._scalar_id_field = "scalar_id"
        self._scalar_label_field = "label"
        self._vector_field = "vector"
        self._filter: dict[str, Any] | None = None

        with self.init():
            if drop_old and self._collection_exists():
                log.info(f"{self.name} drop_old collection: {self.collection_name}")
                self._delete_collection()
                self._wait_collection_deleted()

            if not self._collection_exists():
                log.info(f"{self.name} create collection: {self.collection_name}")
                self._create_collection()

            if not self._index_exists():
                log.info(f"{self.name} create index: {self.index_name}")
                self._create_index()

    @contextmanager
    def init(self):
        self.client = requests.Session()
        self.client.headers.update(
            {
                "Accept": "application/json",
                "Content-Type": "application/json",
            }
        )
        self.client.headers.update(self.headers)
        try:
            yield
        finally:
            self.client.close()
            self.client = None

    def _style_order(self) -> list[str]:
        if self.api_style in ("private", "openviking"):
            return [self.api_style]
        return ["private", "openviking"]

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert self.client is not None
        response = self.client.request(
            method,
            f"{self.host}{path}",
            json=body,
            params=params,
            timeout=self.request_timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(f"VikingDB request failed: {path}, status={response.status_code}, body={response.text}")
        try:
            payload = response.json()
        except ValueError as e:
            raise RuntimeError(f"VikingDB returned non-JSON response for {path}: {response.text}") from e

        code = payload.get("code")
        if code not in (None, 0):
            raise RuntimeError(f"VikingDB API error: {path}, code={code}, body={payload}")
        return payload

    def _call_first(self, variants: list[tuple[str, str, str, dict[str, Any] | None, dict[str, Any] | None]]) -> Any:
        last_error: Exception | None = None
        for style in self._style_order():
            for variant_style, method, path, body, params in variants:
                if variant_style != style:
                    continue
                try:
                    payload = self._request_json(method, path, body=body, params=params)
                    if "Result" in payload:
                        return payload["Result"]
                    if "result" in payload:
                        return payload["result"]
                    return payload.get("data", {})
                except RuntimeError as e:
                    last_error = e
                    continue
        if last_error:
            raise last_error
        raise RuntimeError("No VikingDB API variant configured")

    def _base_console_payload(self) -> dict[str, Any]:
        return {
            "ProjectName": self.project,
            "CollectionName": self.collection_name,
        }

    def _base_data_payload(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "collection_name": self.collection_name,
        }

    @staticmethod
    def _vector_to_list(vector: Any) -> list[float]:
        values = vector.tolist() if hasattr(vector, "tolist") else vector
        return [float(v) for v in values]

    def _collection_exists(self) -> bool:
        payload = self._base_console_payload()
        try:
            result = self._call_first(
                [
                    ("private", "POST", "/api/vikingdb/GetCollection", payload, None),
                    ("openviking", "GET", "/GetVikingdbCollection", None, payload),
                ]
            )
        except RuntimeError:
            return False
        return bool(result)

    def _index_exists(self) -> bool:
        payload = self._base_console_payload()
        payload["IndexName"] = self.index_name
        try:
            result = self._call_first(
                [
                    ("private", "POST", "/api/vikingdb/GetIndex", payload, None),
                    ("openviking", "GET", "/GetVikingdbIndex", None, payload),
                ]
            )
        except RuntimeError:
            return False
        return bool(result)

    def _create_collection(self) -> None:
        fields = [
            {"FieldName": self._primary_field, "FieldType": "string", "IsPrimaryKey": True},
            {"FieldName": self._scalar_id_field, "FieldType": "int64"},
            {"FieldName": self._vector_field, "FieldType": "vector", "Dim": self.dim},
            {"FieldName": self._scalar_label_field, "FieldType": "string"},
        ]
        payload = self._base_console_payload()
        payload.update(
            {
                "Description": "VectorDBBench collection",
                "Fields": fields,
            }
        )
        self._call_first(
            [
                ("private", "POST", "/api/vikingdb/CreateCollection", payload, None),
                ("openviking", "POST", "/CreateVikingdbCollection", payload, None),
            ]
        )

    def _delete_collection(self) -> None:
        payload = self._base_console_payload()
        self._call_first(
            [
                ("private", "POST", "/api/vikingdb/DeleteCollection", payload, None),
                ("openviking", "POST", "/DeleteVikingdbCollection", payload, None),
            ]
        )

    def _wait_collection_deleted(self) -> None:
        deadline = time.time() + self.ready_timeout
        while time.time() < deadline:
            if not self._collection_exists():
                return
            time.sleep(1)
        raise TimeoutError(f"Timed out waiting for collection deletion: {self.collection_name}")

    def _create_index(self) -> None:
        index_param = self.case_config.index_param()
        scalar_index = index_param.pop("ScalarIndex", [])
        payload = self._base_console_payload()
        payload.update(
            {
                "IndexName": self.index_name,
                "VectorIndex": index_param,
                "ScalarIndex": scalar_index,
            }
        )
        self._call_first(
            [
                ("private", "POST", "/api/vikingdb/CreateIndex", payload, None),
                ("openviking", "POST", "/CreateVikingdbIndex", payload, None),
            ]
        )

    def _count(self) -> int:
        payload = self._base_data_payload()
        payload.update(
            {
                "index_name": self.index_name,
                "op": "count",
            }
        )
        result = self._call_first(
            [
                ("private", "POST", "/api/vikingdb/data/agg", payload, None),
                ("openviking", "POST", "/api/vikingdb/data/agg", payload, None),
            ]
        )
        agg = result.get("agg", result) if isinstance(result, dict) else {}
        total = agg.get("_total") if isinstance(agg, dict) else None
        return int(total or 0)

    def optimize(self, data_size: int | None = None):
        assert self.client is not None, "Please call self.init() before"
        if data_size:
            deadline = time.time() + self.ready_timeout
            while time.time() < deadline:
                try:
                    count = self._count()
                except RuntimeError as e:
                    if self.api_style == "openviking" or "status=404" in str(e):
                        log.info(f"{self.name} count endpoint unavailable, skip visibility wait: {e}")
                        break
                    raise
                if count >= data_size:
                    break
                log.info(f"{self.name} waiting data visible: {count}/{data_size}")
                time.sleep(5)
            else:
                raise TimeoutError(f"Timed out waiting for VikingDB data visibility: expected={data_size}")

        if self.optimize_wait_seconds > 0:
            time.sleep(self.optimize_wait_seconds)

    def insert_embeddings(
        self,
        embeddings: Iterable[list[float]],
        metadata: list[int],
        labels_data: list[str] | None = None,
        **kwargs,
    ) -> tuple[int, Exception | None]:
        assert self.client is not None, "Please call self.init() before"
        assert len(embeddings) == len(metadata)
        if self.with_scalar_labels:
            assert labels_data is not None, "labels_data required when with_scalar_labels=True"

        rows = []
        for i, vector in enumerate(embeddings):
            scalar_id = int(metadata[i])
            row = {
                self._primary_field: str(scalar_id),
                self._scalar_id_field: scalar_id,
                self._vector_field: self._vector_to_list(vector),
            }
            if self.with_scalar_labels and labels_data is not None:
                row[self._scalar_label_field] = labels_data[i]
            rows.append(row)

        private_payload = self._base_data_payload()
        private_payload.update({"data": rows, "ttl": 0})
        openviking_payload = self._base_data_payload()
        openviking_payload.update({"fields": rows, "ttl": 0})
        try:
            self._call_first(
                [
                    ("private", "POST", "/api/vikingdb/data/upsert", private_payload, None),
                    ("openviking", "POST", "/api/vikingdb/data/upsert", openviking_payload, None),
                ]
            )
        except Exception as e:
            log.info(f"Failed to insert data into VikingDB: {e}")
            return 0, e
        return len(rows), None

    def prepare_filter(self, filters: Filter):
        if filters.type == FilterOp.NonFilter:
            self._filter = None
        elif filters.type == FilterOp.NumGE:
            self._filter = {
                "op": "range",
                "field": self._scalar_id_field,
                "gte": filters.int_value,
            }
        elif filters.type == FilterOp.StrEqual:
            self._filter = {
                "op": "must",
                "field": self._scalar_label_field,
                "conds": [filters.label_value],
            }
        else:
            raise ValueError(f"Unsupported VikingDB filter: {filters}")

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        timeout: int | None = None,
    ) -> list[int]:
        assert self.client is not None, "Please call self.init() before"
        payload = self._base_data_payload()
        payload.update(
            {
                "index_name": self.index_name,
                "dense_vector": self._vector_to_list(query),
                "filter": self._filter,
                "output_fields": [self._scalar_id_field],
                "limit": k,
                "offset": 0,
            }
        )
        result = self._call_first(
            [
                ("private", "POST", "/api/vikingdb/data/search/vector", payload, None),
                ("openviking", "POST", "/api/vikingdb/data/search/vector", payload, None),
            ]
        )
        data = result.get("data", []) if isinstance(result, dict) else []
        ids: list[int] = []
        for item in data:
            fields = item.get("fields") or {}
            value = fields.get(self._scalar_id_field, item.get("id"))
            ids.append(int(value))
        return ids
