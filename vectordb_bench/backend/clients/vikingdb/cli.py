from typing import Annotated, Unpack

import click
from pydantic import SecretStr

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import MetricType
from vectordb_bench.cli.cli import (
    CommonTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    run,
)

DBTYPE = DB.VikingDB


class VikingDBTypedDict(CommonTypedDict):
    host: Annotated[str, click.option("--host", type=str, help="VikingDB service host", required=True)]
    project: Annotated[str, click.option("--project", type=str, default="default", show_default=True)]
    collection_name: Annotated[
        str,
        click.option("--collection-name", type=str, default="VDBBench", show_default=True),
    ]
    index_name: Annotated[str, click.option("--index-name", type=str, default="", show_default=True)]
    api_style: Annotated[
        str,
        click.option(
            "--api-style",
            type=click.Choice(["auto", "private", "openviking"]),
            default="auto",
            show_default=True,
            help="VikingDB API style: private deployment or OpenViking's local FastAPI service",
        ),
    ]
    headers: Annotated[
        str,
        click.option("--headers", type=str, default="", help="Extra request headers as a JSON object"),
    ]
    metric_type: Annotated[
        str,
        click.option(
            "--metric-type",
            type=click.Choice([MetricType.L2.name, MetricType.COSINE.name, MetricType.IP.name]),
            default=MetricType.COSINE.name,
            show_default=True,
        ),
    ]
    index_type: Annotated[
        str,
        click.option("--index-type", type=str, default="flat", show_default=True),
    ]
    quant: Annotated[str, click.option("--quant", type=str, default="int8", show_default=True)]
    request_timeout: Annotated[
        float,
        click.option("--request-timeout", type=float, default=30.0, show_default=True),
    ]
    ready_timeout: Annotated[
        float,
        click.option("--ready-timeout", type=float, default=3600.0, show_default=True),
    ]
    optimize_wait_seconds: Annotated[
        float,
        click.option("--optimize-wait-seconds", type=float, default=0.0, show_default=True),
    ]


@cli.command("vikingdb")
@click_parameter_decorators_from_typed_dict(VikingDBTypedDict)
def VikingDBCli(**parameters: Unpack[VikingDBTypedDict]):
    from .config import VikingDBConfig, VikingDBIndexConfig

    run(
        db=DBTYPE,
        db_config=VikingDBConfig(
            host=SecretStr(parameters["host"]),
            project=parameters["project"],
            collection_name=parameters["collection_name"],
            index_name=parameters["index_name"],
            api_style=parameters["api_style"],
            headers=parameters["headers"],
            request_timeout=parameters["request_timeout"],
            ready_timeout=parameters["ready_timeout"],
            optimize_wait_seconds=parameters["optimize_wait_seconds"],
        ),
        db_case_config=VikingDBIndexConfig(
            metric_type=MetricType[parameters["metric_type"]],
            index_type=parameters["index_type"],
            quant=parameters["quant"],
        ),
        **parameters,
    )
