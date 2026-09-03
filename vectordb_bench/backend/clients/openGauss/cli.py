import os
from typing import Annotated, Unpack

import click
from pydantic import SecretStr

from vectordb_bench.backend.clients import DB

from ....cli.cli import (
    CommonTypedDict,
    HNSWFlavor1,
    IVFFlatTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    get_custom_case_config,
    run,
)


class openGaussTypedDict(CommonTypedDict):
    user_name: Annotated[str, click.option("--user-name", type=str, help="Db username", required=True)]
    password: Annotated[
        str,
        click.option(
            "--password",
            type=str,
            help="openGauss database password",
            default=lambda: os.environ.get("POSTGRES_PASSWORD", ""),
            show_default="$POSTGRES_PASSWORD",
        ),
    ]

    host: Annotated[str, click.option("--host", type=str, help="Db host", required=True)]
    port: Annotated[int, click.option("--port", type=int, help="Db port", required=True)]
    db_name: Annotated[str, click.option("--db-name", type=str, help="Db name", required=True)]
    maintenance_work_mem: Annotated[
        str | None,
        click.option(
            "--maintenance-work-mem",
            type=str,
            help="Sets the maximum memory to be used for maintenance operations (index creation). "
            "Can be entered as string with unit like '64GB' or as an integer number of KB."
            "This will set the parameters: max_parallel_maintenance_workers,"
            " max_parallel_workers & table(parallel_workers)",
            required=False,
        ),
    ]
    max_parallel_workers: Annotated[
        int | None,
        click.option(
            "--max-parallel-workers",
            type=int,
            help="Sets the maximum number of parallel processes per maintenance operation (index creation)",
            required=False,
        ),
    ]


class openGaussIVFFlatTypedDict(openGaussTypedDict, IVFFlatTypedDict): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussIVFFlatTypedDict)
def openGaussIVFFlat(
    **parameters: Unpack[openGaussIVFFlatTypedDict],
):
    from .config import openGaussConfig, openGaussIVFFlatConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.openGauss,
        db_config=openGaussConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
        ),
        db_case_config=openGaussIVFFlatConfig(metric_type=None, lists=parameters["lists"], probes=parameters["probes"]),
        **parameters,
    )


class openGaussHNSWTypedDict(openGaussTypedDict, HNSWFlavor1): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussHNSWTypedDict)
def openGaussHNSW(
    **parameters: Unpack[openGaussHNSWTypedDict],
):
    from .config import openGaussConfig, openGaussHNSWConfig

    run(
        db=DB.openGauss,
        db_config=openGaussConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
        ),
        db_case_config=openGaussHNSWConfig(
            m=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
        ),
        **parameters,
    )


class openGaussHNSWPQTypedDict(openGaussTypedDict, HNSWFlavor1):
    pq_m: Annotated[int | None, click.option("--pq_m", type=int, help="hnsw_pq_m")]
    pq_ksub: Annotated[int | None, click.option("--pq_ksub", type=int, help="hnsw_pq_ksub")]
    hnsw_earlystop_threshold: Annotated[
        int | None, click.option("--hnsw_earlystop_threshold", type=int, help="hnsw_earlystop_threshold")
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussHNSWPQTypedDict)
def openGaussHNSWPQ(
    **parameters: Unpack[openGaussHNSWPQTypedDict],
):
    from .config import openGaussConfig, openGaussHNSWPQConfig

    run(
        db=DB.openGauss,
        db_config=openGaussConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
        ),
        db_case_config=openGaussHNSWPQConfig(
            m=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            pq_m=parameters["pq_m"],
            hnsw_earlystop_threshold=parameters["hnsw_earlystop_threshold"],
            pq_ksub=parameters["pq_ksub"],
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
        ),
        **parameters,
    )


class openGaussGVGraphTypedDict(openGaussTypedDict):
    graph_degree: Annotated[
        int | None,
        click.option("--graph-degree", type=int, default=48, show_default=True, help="gv_graph graph_degree"),
    ]
    subgraph_count: Annotated[
        int | None,
        click.option("--subgraph-count", type=int, default=2, show_default=True, help="gv_graph subgraph_count"),
    ]
    num_parallels: Annotated[
        int | None,
        click.option(
            "--num-parallels",
            type=int,
            default=32,
            show_default=True,
            help="gv_graph num_parallels (index build parallelism)",
        ),
    ]
    quantization_type: Annotated[
        str | None,
        click.option(
            "--quantization-type",
            type=str,
            default="lvq",
            show_default=True,
            help="gv_graph quantization_type",
        ),
    ]
    build_with_quantized_vector: Annotated[
        bool,
        click.option(
            "--build-with-quantized-vector/--no-build-with-quantized-vector",
            type=bool,
            default=False,
            show_default=True,
            help="gv_graph build_with_quantized_vector",
        ),
    ]
    gv_graph_nprobes: Annotated[
        int | None,
        click.option(
            "--nprobes",
            "gv_graph_nprobes",
            type=int,
            default=128,
            show_default=True,
            help="gv_graph search width, sets session GUC gv_graph_nprobes",
        ),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(openGaussGVGraphTypedDict)
def openGaussGVGraph(
    **parameters: Unpack[openGaussGVGraphTypedDict],
):
    from .config import openGaussConfig, openGaussGVGraphConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.openGauss,
        db_config=openGaussConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
        ),
        db_case_config=openGaussGVGraphConfig(
            graph_degree=parameters["graph_degree"],
            subgraph_count=parameters["subgraph_count"],
            num_parallels=parameters["num_parallels"],
            quantization_type=parameters["quantization_type"],
            build_with_quantized_vector=parameters["build_with_quantized_vector"],
            gv_graph_nprobes=parameters["gv_graph_nprobes"],
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
        ),
        **parameters,
    )
