from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, Literal, LiteralString, TypedDict

from pydantic import BaseModel, Field, SecretStr

from ..api import DBCaseConfig, DBConfig, IndexType, MetricType

POSTGRE_URL_PLACEHOLDER = "postgresql://%s:%s@%s/%s"


class openGaussConfigDict(TypedDict):
    """These keys will be directly used as kwargs in psycopg connection string,
    so the names must match exactly psycopg API"""

    user: str
    password: str
    host: str
    port: int
    dbname: str


class openGaussConfig(DBConfig):
    user_name: SecretStr = SecretStr("postgres")
    password: SecretStr
    host: str = "localhost"
    port: int = 5432
    db_name: str

    def to_dict(self) -> openGaussConfigDict:
        user_str = self.user_name.get_secret_value()
        pwd_str = self.password.get_secret_value()
        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.db_name,
            "user": user_str,
            "password": pwd_str,
        }


class openGaussIndexParam(TypedDict):
    metric: str
    index_type: str
    index_creation_with_options: Sequence[dict[str, Any]]
    maintenance_work_mem: str | None
    max_parallel_workers: int | None


class openGaussSearchParam(TypedDict):
    metric_fun_op: LiteralString


class openGaussSessionCommands(TypedDict):
    session_options: Sequence[dict[str, Any]]


class openGaussIndexConfig(BaseModel, DBCaseConfig):
    metric_type: MetricType | None = None
    create_index_before_load: bool = False
    create_index_after_load: bool = True
    distributed: bool = False
    shard_count: int = 4
    distribution_column: str = "id"
    dn_nodes: str = ""

    def parse_metric(self) -> str:
        if self.metric_type == MetricType.L2:
            return "vector_l2_ops"
        if self.metric_type == MetricType.IP:
            return "vector_ip_ops"
        return "vector_cosine_ops"

    def parse_metric_fun_op(self) -> LiteralString:
        if self.metric_type == MetricType.L2:
            return "<->"
        if self.metric_type == MetricType.IP:
            return "<#>"
        return "<=>"

    def parse_metric_fun_str(self) -> str:
        if self.metric_type == MetricType.L2:
            return "l2_distance"
        if self.metric_type == MetricType.IP:
            return "max_inner_product"
        return "cosine_distance"

    @abstractmethod
    def index_param(self) -> openGaussIndexParam: ...

    @abstractmethod
    def search_param(self) -> openGaussSearchParam: ...

    @abstractmethod
    def session_param(self) -> openGaussSessionCommands: ...

    @staticmethod
    def _optionally_build_with_options(with_options: Mapping[str, Any]) -> Sequence[dict[str, Any]]:
        """Walk through mappings, creating a List of {key1 = value} pairs. That will be used to build a where clause"""
        options = []
        for option_name, value in with_options.items():
            if value is not None:
                options.append(
                    {
                        "option_name": option_name,
                        "val": str(value),
                    }
                )
        return options

    @staticmethod
    def _optionally_build_set_options(set_mapping: Mapping[str, Any]) -> Sequence[dict[str, Any]]:
        """Walk through options, creating 'SET 'key1 = "value1";' list"""
        session_options = []
        for setting_name, value in set_mapping.items():
            if value:
                session_options.append(
                    {
                        "parameter": {
                            "setting_name": setting_name,
                            "val": str(value),
                        },
                    }
                )
        return session_options


class openGaussIVFFlatConfig(openGaussIndexConfig):
    """
    An IVFFlat index divides vectors into lists, and then searches a subset of those lists that are
    closest to the query vector. It has faster build times and uses less memory than HNSW,
    but has lower query performance (in terms of speed-recall tradeoff).

    Three keys to achieving good recall are:

    Create the index after the table has some data
    Choose an appropriate number of lists - a good place to start is rows / 1000 for up to 1M rows and sqrt(rows) for
    over 1M rows.
    When querying, specify an appropriate number of probes (higher is better for recall, lower is better for speed) -
    a good place to start is sqrt(lists)
    """

    lists: int | None
    probes: int | None
    enable_npu: str | None = None
    index: IndexType = IndexType.ES_IVFFlat
    maintenance_work_mem: str | None = None
    max_parallel_workers: int | None = None

    def index_param(self) -> openGaussIndexParam:
        index_parameters = {"lists": self.lists}
        return {
            "metric": self.parse_metric(),
            "index_type": self.index.value,
            "index_creation_with_options": self._optionally_build_with_options(index_parameters),
            "maintenance_work_mem": self.maintenance_work_mem,
            "max_parallel_workers": self.max_parallel_workers,
        }

    def search_param(self) -> openGaussSearchParam:
        return {
            "metric_fun_op": self.parse_metric_fun_op(),
        }

    def session_param(self) -> openGaussSessionCommands:
        session_parameters = {"ivfflat_probes": self.probes, "enable_npu": self.enable_npu}
        return {"session_options": self._optionally_build_set_options(session_parameters)}


class openGaussIVFPQConfig(openGaussIndexConfig):
    """IVFFlat with product quantization (`enable_pq=on`).

    `pq_m` must divide the vector dimension, otherwise the server rejects the index
    with "dimensions must be divisible by pq_m".
    """

    lists: int | None = 1000
    probes: int | None = 100
    pq_m: int | None = 8
    pq_ksub: int | None = 256
    by_residual: str | None = "off"
    ivfpq_kreorder: int | None = None
    enable_npu: str | None = None
    index: IndexType = IndexType.IVFPQ_OG
    maintenance_work_mem: str | None = None
    max_parallel_workers: int | None = None

    def index_param(self) -> openGaussIndexParam:
        index_parameters = {
            "lists": self.lists,
            "enable_pq": "on",
            "pq_m": self.pq_m,
            "pq_ksub": self.pq_ksub,
            "by_residual": self.by_residual,
        }
        return {
            "metric": self.parse_metric(),
            "index_type": self.index.value,
            "index_creation_with_options": self._optionally_build_with_options(index_parameters),
            "maintenance_work_mem": self.maintenance_work_mem,
            "max_parallel_workers": self.max_parallel_workers,
        }

    def search_param(self) -> openGaussSearchParam:
        return {
            "metric_fun_op": self.parse_metric_fun_op(),
        }

    def session_param(self) -> openGaussSessionCommands:
        session_parameters = {
            "ivfflat_probes": self.probes,
            "ivfpq_kreorder": self.ivfpq_kreorder,
            "enable_npu": self.enable_npu,
        }
        return {"session_options": self._optionally_build_set_options(session_parameters)}


class openGaussIVFRBQConfig(openGaussIndexConfig):
    """IVFFlat with RaBitQ quantization (`enable_rabitq=on`)."""

    lists: int | None = 1000
    probes: int | None = 100
    rabitq_refine_type: str | None = "sq8"
    rabitq_fht: str | None = "off"
    rbq_query_bits: int | None = None
    rbq_refinek: float | None = None
    rbq_sample_rows: int | None = None
    index: IndexType = IndexType.IVFRBQ
    maintenance_work_mem: str | None = None
    max_parallel_workers: int | None = None

    def index_param(self) -> openGaussIndexParam:
        index_parameters = {
            "lists": self.lists,
            "enable_rabitq": "on",
            "rabitq_refine_type": self.rabitq_refine_type,
            "rabitq_fht": self.rabitq_fht,
        }
        return {
            "metric": self.parse_metric(),
            "index_type": self.index.value,
            "index_creation_with_options": self._optionally_build_with_options(index_parameters),
            "maintenance_work_mem": self.maintenance_work_mem,
            "max_parallel_workers": self.max_parallel_workers,
        }

    def search_param(self) -> openGaussSearchParam:
        return {
            "metric_fun_op": self.parse_metric_fun_op(),
        }

    def session_param(self) -> openGaussSessionCommands:
        session_parameters = {
            "ivfflat_probes": self.probes,
            "rbq_query_bits": self.rbq_query_bits,
            "rbq_refinek": self.rbq_refinek,
            "rbq_sample_rows": self.rbq_sample_rows,
        }
        return {"session_options": self._optionally_build_set_options(session_parameters)}


class openGaussHNSWConfig(openGaussIndexConfig):
    """
    An HNSW index creates a multilayer graph. It has better query performance than IVFFlat (in terms of
    speed-recall tradeoff), but has slower build times and uses more memory. Also, an index can be
    created without any data in the table since there isn't a training step like IVFFlat.
    """

    m: int | None  # DETAIL:  Valid values are between "2" and "100".
    ef_construction: int | None  # ef_construction must be greater than or equal to 2 * m
    ef_search: int | None
    hnsw_earlystop_threshold: int | None = None
    hnsw_iterative_scan: str | None = None
    hnsw_max_scan_tuples: int | None = None
    hnsw_use_mmap: str | None = None
    index: IndexType = IndexType.ES_HNSW
    maintenance_work_mem: str | None = None
    max_parallel_workers: int | None = None

    def index_param(self) -> openGaussIndexParam:
        index_parameters = {"m": self.m, "ef_construction": self.ef_construction}
        return {
            "metric": self.parse_metric(),
            "index_type": self.index.value,
            "index_creation_with_options": self._optionally_build_with_options(index_parameters),
            "maintenance_work_mem": self.maintenance_work_mem,
            "max_parallel_workers": self.max_parallel_workers,
        }

    def search_param(self) -> openGaussSearchParam:
        return {
            "metric_fun_op": self.parse_metric_fun_op(),
        }

    def session_param(self) -> openGaussSessionCommands:
        session_parameters = {
            "hnsw_ef_search": self.ef_search,
            "hnsw_earlystop_threshold": self.hnsw_earlystop_threshold,
            "hnsw_iterative_scan": self.hnsw_iterative_scan,
            "hnsw_max_scan_tuples": self.hnsw_max_scan_tuples,
            "hnsw_use_mmap": self.hnsw_use_mmap,
        }
        return {"session_options": self._optionally_build_set_options(session_parameters)}


class openGaussHNSWPQConfig(openGaussIndexConfig):
    """
    An HNSW index creates a multilayer graph. It has better query performance than IVFFlat (in terms of
    speed-recall tradeoff), but has slower build times and uses more memory. Also, an index can be
    created without any data in the table since there isn't a training step like IVFFlat.
    """

    m: int | None  # DETAIL:  Valid values are between "2" and "100".
    ef_construction: int | None  # ef_construction must be greater than or equal to 2 * m
    pq_m: int | None = 8
    pq_ksub: int | None = 256
    ef_search: int | None = 200
    hnsw_earlystop_threshold: int | None = None
    index: IndexType = IndexType.HNSWPQ
    maintenance_work_mem: str | None = None
    max_parallel_workers: int | None = None

    def index_param(self) -> openGaussIndexParam:
        index_parameters = {
            "m": self.m,
            "ef_construction": self.ef_construction,
            "pq_m": self.pq_m,
            "pq_ksub": self.pq_ksub,
        }
        return {
            "metric": self.parse_metric(),
            "index_type": self.index.value,
            "index_creation_with_options": self._optionally_build_with_options(index_parameters),
            "maintenance_work_mem": self.maintenance_work_mem,
            "max_parallel_workers": self.max_parallel_workers,
        }

    def search_param(self) -> openGaussSearchParam:
        return {
            "metric_fun_op": self.parse_metric_fun_op(),
        }

    def session_param(self) -> openGaussSessionCommands:
        session_parameters = {
            "hnsw_ef_search": self.ef_search,
            "hnsw_earlystop_threshold": self.hnsw_earlystop_threshold,
        }
        return {"session_options": self._optionally_build_set_options(session_parameters)}


class openGaussHNSWRBQConfig(openGaussIndexConfig):
    """HNSW with RaBitQ quantization (`enable_rabitq=on`).

    Vectors are stored as compact bit codes and re-ranked; `rabitq_refine_type` selects
    the refinement precision and `rbq_*` GUCs control query-time refinement.
    """

    m: int | None = 16
    ef_construction: int | None = 200
    ef_search: int | None = 200
    rabitq_refine_type: str | None = "sq8"
    rabitq_fht: str | None = "off"
    rbq_query_bits: int | None = None
    rbq_refinek: float | None = None
    rbq_sample_rows: int | None = None
    hnsw_earlystop_threshold: int | None = None
    index: IndexType = IndexType.HNSWRBQ
    maintenance_work_mem: str | None = None
    max_parallel_workers: int | None = None

    def index_param(self) -> openGaussIndexParam:
        index_parameters = {
            "m": self.m,
            "ef_construction": self.ef_construction,
            "enable_rabitq": "on",
            "rabitq_refine_type": self.rabitq_refine_type,
            "rabitq_fht": self.rabitq_fht,
        }
        return {
            "metric": self.parse_metric(),
            "index_type": self.index.value,
            "index_creation_with_options": self._optionally_build_with_options(index_parameters),
            "maintenance_work_mem": self.maintenance_work_mem,
            "max_parallel_workers": self.max_parallel_workers,
        }

    def search_param(self) -> openGaussSearchParam:
        return {
            "metric_fun_op": self.parse_metric_fun_op(),
        }

    def session_param(self) -> openGaussSessionCommands:
        session_parameters = {
            "hnsw_ef_search": self.ef_search,
            "hnsw_earlystop_threshold": self.hnsw_earlystop_threshold,
            "rbq_query_bits": self.rbq_query_bits,
            "rbq_refinek": self.rbq_refinek,
            "rbq_sample_rows": self.rbq_sample_rows,
        }
        return {"session_options": self._optionally_build_set_options(session_parameters)}


class openGaussGVGraphConfig(openGaussIndexConfig):
    """
    GV-Graph is openGauss's native graph vector index provided by the `gv_index` extension.

    Constraints differ between openGauss builds, so the storage engine and the prune
    algorithm are configurable:
    - `storage_type`: `ustore` on the 0707/0728 builds, `astore` on the GV/NPU build.
      The table is created with the same storage engine as the index.
    - `prune_alg`: `vamana` is the CPU graph builder; `npu_knn` offloads graph building
      to an Ascend NPU and hangs on CPU-only hosts. Leave it unset to use the server
      default. When using `npu_knn`, set `npu_device_mask` to the container-visible
      device bitmask: passing through a single device makes it ACL device 0, so the
      mask is 1 (`1 << 0`) regardless of the host device number.
    - Only L2 and COSINE metrics are supported.
    - The ORDER BY operator bound to the cosine opclass also differs between builds
      (`<+>` on older builds, `<=>` on newer ones). `parse_metric_fun_op` returns the
      semantic default; the client reads the real binding from `pg_amop` at runtime.
    - Search width is controlled by the `gv_graph_nprobes` GUC; the planner needs
      `enable_indexscan_optimization=on` to pick the graph index.
    """

    graph_degree: int | None = 48
    subgraph_count: int | None = 2
    num_parallels: int | None = 32
    quantization_type: str | None = "lvq"
    build_with_quantized_vector: bool = False
    enable_neighbor_embedded: bool = False
    enable_vector_copy: bool = False
    storage_type: str = "astore"
    prune_alg: str | None = "vamana"
    gv_graph_nprobes: int | None = 128
    npu_device_mask: int | None = None
    npu_device_max_mem: int | None = None
    index: IndexType = IndexType.GV_GRAPH
    maintenance_work_mem: str | None = None
    max_parallel_workers: int | None = None

    def _unsupported_metric(self) -> ValueError:
        msg = f"gv_graph supports only L2 and COSINE metrics, got {self.metric_type}"
        return ValueError(msg)

    def parse_metric(self) -> str:
        if self.metric_type == MetricType.L2:
            return "vector_l2_ops"
        if self.metric_type in (MetricType.COSINE, None):
            return "vector_cosine_ops"
        raise self._unsupported_metric()

    def parse_metric_fun_op(self) -> LiteralString:
        if self.metric_type == MetricType.L2:
            return "<->"
        if self.metric_type in (MetricType.COSINE, None):
            return "<=>"
        raise self._unsupported_metric()

    def index_param(self) -> openGaussIndexParam:
        index_parameters = {
            "storage_type": self.storage_type,
            "prune_alg": self.prune_alg,
            "quantization_type": self.quantization_type,
            "subgraph_count": self.subgraph_count,
            "num_parallels": self.num_parallels,
            "graph_degree": self.graph_degree,
            "enable_neighbor_embedded": "on" if self.enable_neighbor_embedded else "off",
            "enable_vector_copy": "on" if self.enable_vector_copy else "off",
            "build_with_quantized_vector": "on" if self.build_with_quantized_vector else "off",
        }
        return {
            "metric": self.parse_metric(),
            "index_type": self.index.value,
            "index_creation_with_options": self._optionally_build_with_options(index_parameters),
            "maintenance_work_mem": self.maintenance_work_mem,
            "max_parallel_workers": self.max_parallel_workers,
        }

    def search_param(self) -> openGaussSearchParam:
        return {
            "metric_fun_op": self.parse_metric_fun_op(),
        }

    def session_param(self) -> openGaussSessionCommands:
        session_parameters = {
            "gv_graph_nprobes": self.gv_graph_nprobes,
            "enable_indexscan_optimization": "on",
            "npu_device_mask": self.npu_device_mask,
            "npu_device_max_mem": self.npu_device_max_mem,
        }
        return {"session_options": self._optionally_build_set_options(session_parameters)}


class openGaussDiskANNConfig(openGaussIndexConfig):
    index: Literal[IndexType.DISKANN] = IndexType.DISKANN
    distributed: Literal[False] = False
    create_index_before_load: Literal[False] = False
    create_index_after_load: Literal[True] = True
    index_size: int = Field(default=100, ge=16, le=1000, strict=True)
    diskann_probes: int = Field(default=128, ge=1, le=32768, strict=True)
    maintenance_work_mem: str | None = None
    max_parallel_workers: int | None = None

    def _quantization_options(self) -> Mapping[str, Any]:
        return {"enable_pq": "off"}

    def validate_dimensions(self, dim: int) -> None:
        if dim < 2 and self.metric_type in (None, MetricType.COSINE):
            raise ValueError("DiskANN cosine indexes require at least two dimensions")

    def index_param(self) -> openGaussIndexParam:
        options = {"index_size": self.index_size, **self._quantization_options()}
        return {
            "metric": self.parse_metric(),
            "index_type": self.index.value,
            "index_creation_with_options": self._optionally_build_with_options(options),
            "maintenance_work_mem": self.maintenance_work_mem,
            "max_parallel_workers": self.max_parallel_workers,
        }

    def search_param(self) -> openGaussSearchParam:
        return {"metric_fun_op": self.parse_metric_fun_op()}

    def session_param(self) -> openGaussSessionCommands:
        return {"session_options": self._optionally_build_set_options({"diskann_probes": self.diskann_probes})}


class openGaussDiskANNPQConfig(openGaussDiskANNConfig):
    index: Literal[IndexType.DISKANNPQ] = IndexType.DISKANNPQ
    pq_m: int = Field(default=8, ge=1, le=192, strict=True)

    def _quantization_options(self) -> Mapping[str, Any]:
        return {"enable_pq": "on", "pq_m": self.pq_m}

    def validate_dimensions(self, dim: int) -> None:
        super().validate_dimensions(dim)
        if dim % self.pq_m:
            raise ValueError(f"DiskANNPQ requires dimensions ({dim}) divisible by pq_m ({self.pq_m})")


_opengauss_case_config = {
    IndexType.HNSW: openGaussHNSWConfig,
    IndexType.HNSWPQ: openGaussHNSWPQConfig,
    IndexType.HNSWRBQ: openGaussHNSWRBQConfig,
    IndexType.ES_HNSW: openGaussHNSWConfig,
    IndexType.IVFFlat: openGaussIVFFlatConfig,
    IndexType.IVFPQ_OG: openGaussIVFPQConfig,
    IndexType.IVFRBQ: openGaussIVFRBQConfig,
    IndexType.DISKANN: openGaussDiskANNConfig,
    IndexType.DISKANNPQ: openGaussDiskANNPQConfig,
    IndexType.GV_GRAPH: openGaussGVGraphConfig,
}
