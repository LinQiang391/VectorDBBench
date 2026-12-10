"""Wrapper around the opengauss vector database over VectorDB"""

import logging
import pprint
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import Connection, Cursor, sql

from ..api import IndexType, VectorDB
from .config import openGaussConfigDict, openGaussDiskANNConfig, openGaussIndexConfig

log = logging.getLogger(__name__)


class openGauss(VectorDB):
    """Use psycopg instructions"""

    conn: psycopg.Connection[Any] | None = None
    cursor: psycopg.Cursor[Any] | None = None

    _unfiltered_search: sql.Composed

    def __init__(
        self,
        dim: int,
        db_config: openGaussConfigDict,
        db_case_config: openGaussIndexConfig,
        collection_name: str = "openGauss_datavec_collection",
        drop_old: bool = False,
        **kwargs,
    ):
        self.name = "openGauss"
        self.db_config = db_config
        self.case_config = db_case_config
        self.table_name = collection_name
        self.dim = dim
        if isinstance(db_case_config, openGaussDiskANNConfig):
            db_case_config.validate_dimensions(dim)

        self._index_name = "opengauss_index"
        self._primary_field = "id"
        self._vector_field = "embedding"

        # construct basic units
        self.conn, self.cursor = self._create_connection(**self.db_config)

        self.conn.commit()

        log.info(f"{self.name} config values: {self.db_config}\n{self.case_config}")
        if not any(
            (
                self.case_config.create_index_before_load,
                self.case_config.create_index_after_load,
            )
        ):
            err = f"{self.name} config must create an index using create_index_before_load or create_index_after_load"
            log.error(err)
            msg = f"{err}\n{pprint.pformat(self.db_config)}\n{pprint.pformat(self.case_config)}"
            raise RuntimeError(msg)

        log.info(f"drop_old: {drop_old}")
        if drop_old:
            self._drop_index()
            self._drop_table()
            self._create_table(dim)
            self._create_distributed_table()
            if self.case_config.create_index_before_load:
                self._apply_session_options()
                self._create_index()
        elif self.case_config.create_index_after_load and not self._index_is_ready():
            self._apply_session_options()
            self._create_index()

        self.cursor.close()
        self.conn.close()
        self.cursor = None
        self.conn = None

    def _index_is_ready(self) -> bool:
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"
        self.cursor.execute(
            """
            SELECT i.indisvalid AND i.indisready
            FROM pg_index i
            JOIN pg_class c ON c.oid = i.indexrelid
            JOIN pg_class t ON t.oid = i.indrelid
            JOIN pg_namespace n ON n.oid = t.relnamespace
            WHERE c.relname = %s
              AND t.relname = %s
              AND n.nspname = 'public'
            LIMIT 1
            """,
            (self._index_name, self.table_name),
        )
        row = self.cursor.fetchone()
        try:
            if row and row[0] and isinstance(self.case_config, openGaussDiskANNConfig):
                self._verify_diskann_reuse()
        finally:
            self.conn.rollback()
        return bool(row and row[0])

    def _verify_diskann_reuse(self) -> None:
        assert self.cursor is not None
        self.cursor.execute(
            """
            SELECT a.amname, oc.opcname, c.reloptions
            FROM pg_index i
            JOIN pg_class c ON c.oid = i.indexrelid
            JOIN pg_class t ON t.oid = i.indrelid
            JOIN pg_namespace n ON n.oid = t.relnamespace
            JOIN pg_am a ON a.oid = c.relam
            JOIN pg_opclass oc ON oc.oid = i.indclass[0]
            WHERE n.nspname = 'public' AND t.relname = %s AND c.relname = %s
            """,
            (self.table_name, self._index_name),
        )
        row = self.cursor.fetchone()
        spec = self.case_config.index_param()
        expected = {option["option_name"]: option["val"] for option in spec["index_creation_with_options"]}
        actual = dict(option.split("=", 1) for option in (row[2] or [])) if row else {}
        if (
            not row
            or row[:2] != ("diskann", spec["metric"])
            or actual.get("enable_rabitq", "off") != "off"
            or actual.get("enable_vector_payload_storage", "off") != "off"
            or any(actual.get(key) != value for key, value in expected.items())
        ):
            raise ValueError("Existing openGauss index does not match the requested DiskANN build options; reload data")

    def _apply_session_options(self) -> None:
        """Apply the case's session GUCs to the current connection.

        Called for every session that builds an index or runs searches, so settings such
        as `npu_device_mask` (needed by a `prune_alg=npu_knn` build) are in effect for
        both the build and the search path.
        """
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"

        # openGauss's cost model prefers a sequential scan for ivfflat-based indexes on
        # ORDER BY ... LIMIT queries, which would silently benchmark a brute-force scan
        # instead of the index. Disable it so the configured index is actually measured.
        self.cursor.execute(sql.SQL("SET enable_seqscan = off;"))
        if self.case_config.distributed:
            self.cursor.execute(sql.SQL("SET spq.propagate_set_commands = local;"))

        session_options: Sequence[dict[str, Any]] = self.case_config.session_param()["session_options"]
        for setting in session_options:
            command = sql.SQL("SET {setting_name} = {val};").format(
                setting_name=sql.Identifier(setting["parameter"]["setting_name"]),
                val=sql.Identifier(str(setting["parameter"]["val"])),
            )
            log.debug(command.as_string(self.cursor))
            self.cursor.execute(command)
        self.conn.commit()

    @staticmethod
    def _create_connection(**kwargs) -> tuple[Connection, Cursor]:
        conn = psycopg.connect(**kwargs)
        register_vector(conn)
        conn.autocommit = False
        cursor = conn.cursor()

        assert conn is not None, "Connection is not initialized"
        assert cursor is not None, "Cursor is not initialized"

        return conn, cursor

    @contextmanager
    def init(self) -> Generator[None, None, None]:
        """
        Examples:
            >>> with self.init():
            >>>     self.insert_embeddings()
            >>>     self.search_embedding()
        """

        self.conn, self.cursor = self._create_connection(**self.db_config)
        self._apply_session_options()

        self._unfiltered_search = sql.Composed(
            [
                sql.SQL("SELECT id FROM public.{} ORDER BY embedding").format(sql.Identifier(self.table_name)),
                sql.SQL(self._resolve_order_by_operator()),
                sql.SQL(" %s::vector LIMIT %s::int"),
            ]
        )

        try:
            yield
        finally:
            self.cursor.close()
            self.conn.close()
            self.cursor = None
            self.conn = None

    def _resolve_order_by_operator(self) -> str:
        """Return the ORDER BY operator that lets the planner use the configured index.

        For gv_graph the operator bound to the opclass differs between openGauss builds
        (older builds bind cosine to `<+>`, newer ones to `<=>`), so it is read from the
        catalog; every other index type uses the operator from the case config.
        """
        assert self.cursor is not None, "Cursor is not initialized"
        configured_op = self.case_config.search_param()["metric_fun_op"]
        index_param = self.case_config.index_param()
        if index_param["index_type"] != IndexType.GV_GRAPH.value:
            return configured_op

        self.cursor.execute(
            """
            SELECT o.oprname
            FROM pg_opclass oc
            JOIN pg_am am ON am.oid = oc.opcmethod
            JOIN pg_amop ao ON ao.amopfamily = oc.opcfamily
            JOIN pg_operator o ON o.oid = ao.amopopr
            WHERE am.amname = 'gv_graph' AND oc.opcname = %s AND ao.amoppurpose = 'o'
            ORDER BY ao.amopstrategy
            LIMIT 1
            """,
            (index_param["metric"],),
        )
        row = self.cursor.fetchone()
        self.conn.rollback()
        if row is None:
            log.warning(
                f"{self.name} gv_graph opclass {index_param['metric']} not found in pg_amop, "
                f"falling back to configured operator {configured_op}"
            )
            return configured_op
        catalog_op = row[0]
        if catalog_op != configured_op:
            log.info(
                f"{self.name} gv_graph {index_param['metric']} is bound to {catalog_op} on this server "
                f"(config says {configured_op}); using {catalog_op} so the index is used"
            )
        return catalog_op

    def _drop_table(self):
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"
        log.info(f"{self.name} client drop table : {self.table_name}")

        self.cursor.execute(
            sql.SQL("DROP TABLE IF EXISTS public.{table_name}").format(table_name=sql.Identifier(self.table_name))
        )
        self.conn.commit()

    def _create_distributed_table(self) -> None:
        if not self.case_config.distributed:
            return
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"
        self.cursor.execute(
            "SELECT create_distributed_table(%s, %s, shard_count := %s)",
            (
                f"public.{self.table_name}",
                self.case_config.distribution_column,
                self.case_config.shard_count,
            ),
        )
        self.conn.commit()
        log.info(
            f"{self.name} distributed table ready: {self.table_name}, "
            f"shards={self.case_config.shard_count}"
        )

    def ready_to_load(self):
        pass

    def optimize(self, data_size: int | None = None):
        self._post_insert()

    def _post_insert(self):
        log.info(f"{self.name} post insert before optimize")
        if self.case_config.create_index_after_load:
            self._drop_index()
            self._create_index()

    def _drop_index(self):
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"
        log.info(f"{self.name} client drop index : {self._index_name}")

        drop_index_sql = sql.SQL("DROP INDEX IF EXISTS {index_name}").format(
            index_name=sql.Identifier(self._index_name)
        )
        log.debug(drop_index_sql.as_string(self.cursor))
        self.cursor.execute(drop_index_sql)
        self.conn.commit()

    def _set_parallel_index_build_param(self):
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"

        index_param = self.case_config.index_param()

        if index_param["maintenance_work_mem"] is not None:
            self.cursor.execute(sql.SQL("SET maintenance_work_mem TO {};").format(index_param["maintenance_work_mem"]))
            self.cursor.execute(
                sql.SQL("ALTER USER {} SET maintenance_work_mem TO {};").format(
                    sql.Identifier(self.db_config["user"]),
                    index_param["maintenance_work_mem"],
                )
            )
            self.conn.commit()

        # openGauss has no max_parallel_maintenance_workers GUC; index build
        # parallelism is taken from the table's parallel_workers reloption set in _create_table.
        results = self.cursor.execute(sql.SQL("SHOW maintenance_work_mem;")).fetchall()
        log.info(f"{self.name} parallel index creation parameters: {results}")

    @staticmethod
    def _access_method(index_type: str) -> str:
        """Map a logical index type to the openGauss access method that implements it.

        PQ and RaBitQ variants are the base access method plus an `enable_*` option.
        """
        return {
            IndexType.HNSWPQ.value: "hnsw",
            IndexType.HNSWRBQ.value: "hnsw",
            IndexType.IVFPQ_OG.value: "ivfflat",
            IndexType.IVFRBQ.value: "ivfflat",
            IndexType.DISKANN.value: "diskann",
            IndexType.DISKANNPQ.value: "diskann",
            IndexType.GV_GRAPH.value: "gv_graph",
        }.get(index_type, index_type)

    def _create_index(self):
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"
        log.info(f"{self.name} client create index : {self._index_name}")

        index_param = self.case_config.index_param()
        self._set_parallel_index_build_param()
        options = []
        for option in index_param["index_creation_with_options"]:
            if option["val"] is not None:
                options.append(
                    sql.SQL("{option_name} = {val}").format(
                        option_name=sql.Identifier(option["option_name"]),
                        val=sql.Identifier(str(option["val"])),
                    )
                )
        index_type = self._access_method(index_param["index_type"])
        if index_param["index_type"] == IndexType.HNSWPQ.value:
            options.append(
                sql.SQL("{option_name} = {val}").format(
                    option_name=sql.Identifier("enable_pq"),
                    val=sql.Identifier("on"),
                )
            )
        if index_param["index_type"] == IndexType.GV_GRAPH.value:
            # gv_graph lives in the gv_index extension; creating it is idempotent.
            self.cursor.execute(sql.SQL("CREATE EXTENSION IF NOT EXISTS gv_index;"))
            self.conn.commit()
        with_clause = sql.SQL("WITH ({});").format(sql.SQL(", ").join(options)) if any(options) else sql.Composed(())

        index_create_sql = sql.SQL("""
            CREATE INDEX IF NOT EXISTS {index_name} ON public.{table_name}
            USING {index_type} (embedding {embedding_metric})
            """).format(
            index_name=sql.Identifier(self._index_name),
            table_name=sql.Identifier(self.table_name),
            index_type=sql.Identifier(index_type),
            embedding_metric=sql.Identifier(index_param["metric"]),
        )

        index_create_sql_with_with_clause = (index_create_sql + with_clause).join(" ")
        log.info(index_create_sql_with_with_clause.as_string(self.cursor))
        self.cursor.execute(index_create_sql_with_with_clause)
        self.conn.commit()

    def _create_table(self, dim: int):
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"

        try:
            log.info(f"{self.name} client create table : {self.table_name}")

            # gv_graph requires the table to use the same storage engine as the index
            index_param = self.case_config.index_param()
            if index_param["index_type"] == IndexType.GV_GRAPH.value:
                storage_type = next(
                    (
                        option["val"]
                        for option in index_param["index_creation_with_options"]
                        if option["option_name"] == "storage_type"
                    ),
                    "astore",
                )
                table_storage = sql.SQL(" WITH (storage_type={})").format(sql.SQL(storage_type))
            else:
                table_storage = sql.SQL("")
            self.cursor.execute(
                sql.SQL(
                    "CREATE TABLE IF NOT EXISTS public.{table_name} "
                    "(id BIGINT PRIMARY KEY, embedding vector({dim})){table_storage};"
                ).format(
                    table_name=sql.Identifier(self.table_name),
                    dim=dim,
                    table_storage=table_storage,
                )
            )
            self.cursor.execute(
                sql.SQL("ALTER TABLE public.{table_name} ALTER COLUMN embedding SET STORAGE PLAIN;").format(
                    table_name=sql.Identifier(self.table_name)
                )
            )
            self.cursor.execute(
                sql.SQL("ALTER TABLE public.{table_name} SET (parallel_workers = 32);").format(
                    table_name=sql.Identifier(self.table_name)
                )
            )
            self.conn.commit()
        except Exception as e:
            log.warning(f"Failed to create opengauss table: {self.table_name} error: {e}")
            raise e from None

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        **kwargs: Any,
    ) -> tuple[int, Exception | None]:
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"

        try:
            metadata_arr = np.array(metadata)
            embeddings_arr = np.array(embeddings)

            with self.cursor.copy(
                sql.SQL("COPY public.{table_name} FROM STDIN (FORMAT BINARY)").format(
                    table_name=sql.Identifier(self.table_name)
                )
            ) as copy:
                copy.set_types(["bigint", "vector"])
                for i, row in enumerate(metadata_arr):
                    copy.write_row((row, embeddings_arr[i]))
            self.conn.commit()

            if kwargs.get("last_batch"):
                self._post_insert()

            return len(metadata), None
        except Exception as e:
            log.warning(f"Failed to insert data into opengauss table ({self.table_name}), error: {e}")
            return 0, e

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        filters: dict | None = None,
        timeout: int | None = None,
    ) -> list[int]:
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"
        q = np.asarray(query)
        result = self.cursor.execute(self._unfiltered_search, (q, k), prepare=True, binary=True)

        return [int(i[0]) for i in result.fetchall()]
