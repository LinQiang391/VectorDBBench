import unittest
from unittest.mock import MagicMock, patch

from click.testing import CliRunner
from pydantic import ValidationError

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import IndexType, MetricType
from vectordb_bench.backend.clients.openGauss.config import openGaussDiskANNConfig, openGaussDiskANNPQConfig
from vectordb_bench.backend.clients.openGauss.openGauss import openGauss
from vectordb_bench.cli.vectordbbench import cli


class OpenGaussDiskANNTests(unittest.TestCase):
    def make_client(self, config):
        client = object.__new__(openGauss)
        client.name = "openGauss"
        client.case_config = config
        client.table_name = "diskann_test"
        client._index_name = "opengauss_index"
        client.conn = MagicMock()
        client.cursor = MagicMock()
        client.cursor.connection = None
        return client

    def test_ddl_and_session_settings_are_separate(self):
        cases = (
            (IndexType.DISKANN, openGaussDiskANNConfig, {"enable_pq": "off"}),
            (IndexType.DISKANNPQ, openGaussDiskANNPQConfig, {"enable_pq": "on", "pq_m": "8"}),
        )
        for index, config_type, quantization in cases:
            with self.subTest(index=index):
                config = config_type(index_size=200, diskann_probes=256, metric_type=MetricType.COSINE)
                self.assertEqual(config.index, index)
                self.assertEqual(config.search_param()["metric_fun_op"], "<=>")
                self.assertIs(DB.openGauss.case_config_cls(index), config_type)
                client = self.make_client(config)
                client._set_parallel_index_build_param = MagicMock()
                client._create_index()
                ddl = client.cursor.execute.call_args.args[0].as_string()
                self.assertRegex(ddl, r'USING\s+"diskann"\s+\(embedding\s+"vector_cosine_ops"\s*\)')
                for option, value in {"index_size": "200", **quantization}.items():
                    self.assertIn(f'"{option}" = "{value}"', ddl)
                self.assertNotIn("diskann_probes", ddl)
                client.cursor.reset_mock()
                client._apply_session_options()
                statements = [call.args[0].as_string() for call in client.cursor.execute.call_args_list]
                self.assertIn('SET "diskann_probes" = "256";', statements)
                self.assertTrue(all("index_size" not in statement and "pq_m" not in statement for statement in statements))

    def test_invalid_options(self):
        for field, bad_values in (
            ("index_size", (15, 1001)),
            ("diskann_probes", (0, 32769, True)),
            ("distributed", (True,)),
            ("create_index_before_load", (True,)),
            ("pq_m", (0, 193)),
        ):
            for value in bad_values:
                with self.subTest(field=field, value=value), self.assertRaises(ValidationError):
                    openGaussDiskANNPQConfig(**{field: value})
        openGaussDiskANNPQConfig(pq_m=96).validate_dimensions(768)
        with self.assertRaisesRegex(ValueError, "divisible by pq_m"):
            openGauss(dim=768, db_config={}, db_case_config=openGaussDiskANNPQConfig(pq_m=5))

    def test_cli_registration_and_config(self):
        runner = CliRunner()
        for name, pq in (("opengaussdiskann", False), ("opengaussdiskannpq", True)):
            with self.subTest(name=name):
                result = runner.invoke(cli, [name, "--help"])
                self.assertEqual(result.exit_code, 0)
                self.assertEqual("--pq-m" in result.output, pq)
                args = [
                    name, "--user-name", "bench", "--password", "test", "--host", "localhost", "--port", "5432",
                    "--db-name", "bench", "--case-type", "Performance768D1M", "--index-size", "200",
                    "--diskann-probes", "256",
                ]
                with patch("vectordb_bench.backend.clients.openGauss.cli.run") as callback:
                    result = runner.invoke(cli, args + (["--pq-m", "96"] if pq else []))
                    self.assertEqual(result.exit_code, 0, (result.output, result.exception))
                    config = callback.call_args.kwargs["db_case_config"]
                self.assertEqual(config.index, IndexType.DISKANNPQ if pq else IndexType.DISKANN)
                self.assertEqual((config.index_size, config.diskann_probes), (200, 256))
                if pq:
                    self.assertEqual(config.pq_m, 96)
                self.assertEqual(runner.invoke(cli, [*args, "--diskann-probes", "0"]).exit_code, 2)

    def test_legacy_open_gauss_indexes(self):
        runner = CliRunner()
        cases = (
            ("hnsw", IndexType.HNSW, "hnsw"),
            ("hnswpq", IndexType.HNSWPQ, "hnsw"),
            ("hnswrbq", IndexType.HNSWRBQ, "hnsw"),
            ("ivfflat", IndexType.ES_IVFFlat, "ivfflat"),
            ("ivfpq", IndexType.IVFPQ_OG, "ivfflat"),
            ("ivfrbq", IndexType.IVFRBQ, "ivfflat"),
        )
        for command, index, access_method in cases:
            with self.subTest(command=command):
                self.assertEqual(runner.invoke(cli, ["opengauss" + command, "--help"]).exit_code, 0)
                self.assertEqual(openGauss._access_method(index.value.lower() if command == "hnsw" else index.value),
                                 access_method)

    def test_reuse_rejects_wrong_variant(self):
        for mode in ("off", "on"):
            with self.subTest(mode=mode):
                client = self.make_client(openGaussDiskANNConfig())
                client.cursor.fetchone.side_effect = [
                    (True,), ("diskann", "vector_cosine_ops", ["index_size=100", f"enable_pq={mode}"])
                ]
                if mode == "off":
                    self.assertTrue(client._index_is_ready())
                else:
                    with self.assertRaisesRegex(ValueError, "does not match"):
                        client._index_is_ready()
                client.conn.rollback.assert_called_once()
