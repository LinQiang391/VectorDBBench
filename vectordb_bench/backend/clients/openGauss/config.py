from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, LiteralString, TypedDict

from pydantic import BaseModel, SecretStr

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
        session_parameters = {"ivfflat_probes": self.probes}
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
        session_parameters = {"hnsw_ef_search": self.ef_search}
        return {"session_options": self._optionally_build_set_options(session_parameters)}


class openGaussHNSWPQConfig(openGaussIndexConfig):
    """
    An HNSW index creates a multilayer graph. It has better query performance than IVFFlat (in terms of
    speed-recall tradeoff), but has slower build times and uses more memory. Also, an index can be
    created without any data in the table since there isn't a training step like IVFFlat.
    """

    m: int | None  # DETAIL:  Valid values are between "2" and "100".
    ef_construction: int | None  # ef_construction must be greater than or equal to 2 * m
    pq_m: int | None
    pq_ksub: int | None
    ef_search: int | None
    hnsw_earlystop_threshold: int | None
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


class openGaussGVGraphConfig(openGaussIndexConfig):
    """
    GV-Graph is openGauss's native graph vector index provided by the `gv_index` extension.

    Constraints of the current openGauss implementation:
    - The table and the index must use `storage_type=ustore`.
    - Only L2 and COSINE metrics are supported.
    - The ORDER BY operator bound to the cosine opclass differs between builds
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
    gv_graph_nprobes: int | None = 128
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
            "storage_type": "ustore",
            "quantization_type": self.quantization_type,
            "subgraph_count": self.subgraph_count,
            "num_parallels": self.num_parallels,
            "graph_degree": self.graph_degree,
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
        }
        return {"session_options": self._optionally_build_set_options(session_parameters)}


_opengauss_case_config = {
    IndexType.HNSW: openGaussHNSWConfig,
    IndexType.HNSWPQ: openGaussHNSWPQConfig,
    IndexType.ES_HNSW: openGaussHNSWConfig,
    IndexType.IVFFlat: openGaussIVFFlatConfig,
    IndexType.GV_GRAPH: openGaussGVGraphConfig,
}
